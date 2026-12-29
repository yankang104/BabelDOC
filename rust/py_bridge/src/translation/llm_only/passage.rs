use super::{
    AppliedJob, AppliedParagraph, BatchFailure, BodyResponse, ParagraphTranslationOutcome,
    PendingBatch, TermCheck, Tracker, TranslationPath,
    measure::PassageMeasure,
    ordinary,
    ordinary_stage::{self, InputPlaceholder, OutputError, OutputFailure, TranslateInput},
    stage,
};
use babeldoc_ir::{FormulaId, PassthroughReason, RenderScope, StylesAndFormulasCharacter,
    StylesAndFormulasIrDocument, StylesAndFormulasParagraph, StylesAndFormulasParagraphContent};
use babeldoc_pipeline_stages::{
    font_mapper::FontMapper,
    translation::{
        math_request::{MathRequest, ReadOnlyMath},
        pagination::PaginationError,
        passage::{
            AcceptedItem, MARKER_BUDGET, PassageItem, Reassembly, SourceRange, TextScope,
            foreign_marker, passage_text_issue, plan_body_passage,
            reassemble_fragment,
        },
    },
};
use pyo3::PyResult;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    ops::Range,
};

struct RetainedRequest {
    response: BodyResponse,
    repaired: bool,
    tracker_indices: Vec<usize>,
}

impl RetainedRequest {
    fn can_retry(&self, multiple: bool) -> bool {
        !self.repaired && (self.response.raw.is_some() || multiple)
    }
}

type CheckedItem = Result<AcceptedItem, Rejection>;

pub(super) struct PassageBatch {
    portable: HashMap<(usize, usize, usize), FormulaId>,
    items: Vec<PassageItem>,
    requests: Vec<MathRequest>,
    accepted: Vec<Option<AcceptedItem>>,
    whole_jobs: HashMap<usize, AppliedJob>,
    pending: Vec<usize>,
    remaining_repairs: VecDeque<(usize, Rejection)>,
    remaining_singles: VecDeque<usize>,
    independent: bool,
    completed_requests: BTreeMap<usize, RetainedRequest>,
    prepared: Option<Box<CheckedItem>>,
    joined: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use ordinary::tests::reading_job;

    #[test]
    fn reading_independent_page_neighbours_cannot_trade_valid_response_ids() {
        let jobs = [
            reading_job(0, "plain text", "The first team repeats the measurement."),
            reading_job(1, "plain text", "The second station records the temperature."),
        ];
        let edges = [(false, false); 2];
        let plan = PassageBatch::plan(&jobs, &edges, false, 1, true).expect("independent reading items");
        let rows = plan.rows(&jobs);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].input, "The first team repeats the measurement.");
        assert!(PassageBatch::plan(&jobs, &edges, false, 1, false).is_none());
    }

    #[test]
    fn reading_cross_page_sentence_keeps_both_sources_without_other_targets() {
        let jobs = [
            reading_job(0, "plain text", "We collect samples. The result depends on"),
            reading_job(1, "plain text", "the applied pressure. The experiment continues."),
        ];
        let plan = PassageBatch::plan(&jobs, &[(false, false); 2], true, 1, true).unwrap();
        assert_eq!(plan.items[1].input.text, "The result depends on the applied pressure.");
        assert_eq!(plan.items[1].sources.len(), 2);
        assert_eq!(plan.rows(&jobs).len(), 1);
    }

    #[test]
    fn reading_parallel_cross_page_queue_does_not_wait_for_first_reply() {
        let jobs = [
            reading_job(0, "plain text", "We collect samples. The result depends on"),
            reading_job(1, "plain text", "the applied pressure. The experiment continues."),
        ];
        let plan = PassageBatch::plan(&jobs, &[(false, false); 2], true, 1, true).unwrap();
        let ready = std::iter::successors(plan.pending.first().copied(), |&id| plan.next_independent(id))
            .collect::<Vec<_>>();
        assert_eq!(ready, [0, 1, 2]);
        assert_eq!(plan.pending, [0]);
        assert_eq!(plan.items[ready[1]].sources.len(), 2);
        let batched = PassageBatch::plan(&jobs, &[(false, false); 2], true, 1, false).unwrap();
        assert_eq!(batched.next_independent(0), None);
    }

    #[test]
    fn reading_parallel_omits_incomplete_selection_edges_from_dispatch() {
        let jobs = [reading_job(0, "plain text",
            "The omitted page continues here. We collect samples. The pressure is constant. The probe is dry. The results depend on")];
        let plan = PassageBatch::plan(&jobs, &[(true, true)], false, 1, true).unwrap();
        let sent = std::iter::successors(Some(plan.review_index()), |&id| plan.next_independent(id)).collect::<Vec<_>>();
        assert_eq!(sent, [1, 2, 3]);
    }

    #[test]
    fn reading_parallel_caches_only_misses_under_original_prompts() {
        let jobs = [reading_job(0, "plain text", "We collect samples. The pressure is constant. The probe is dry.")];
        let mut plan = PassageBatch::plan(&jobs, &[(false, false)], false, 1, true).unwrap();
        for (id, text) in ["采集样本。", "压力恒定。", "探针干燥。"].into_iter().enumerate() {
            plan.accepted[id] = Some(AcceptedItem { text: text.to_owned(), markers: vec![], pieces: vec![] });
        }
        plan.retain_request(batch_response("already cached", true), vec![]);
        plan.advance_item();
        plan.retain_request(batch_response("pressure", true), vec![]);
        plan.retain_request(batch_response("repair pressure", false), vec![]);
        plan.advance_item();
        plan.retain_request(batch_response("probe", false), vec![]);
        let cached = plan.cache();
        assert_eq!(cached.len(), 2);
        assert_eq!(cached[0].response.request.text, "pressure");
        assert_eq!(cached[0].outputs, [Some("压力恒定。".to_owned())]);
        assert_eq!(cached[1].response.request.text, "probe");
        assert_eq!(cached[1].outputs, [Some("探针干燥。".to_owned())]);
    }

    fn crossing_jobs() -> [ordinary::Job; 2] {
        [
            reading_job(0, "plain text", "We scan from"),
            reading_job(1, "plain text", "the lower limit to the upper limit. The cell is dry."),
        ]
    }

    fn crossing_with_tail() -> PassageBatch {
        PassageBatch::plan(&crossing_jobs(), &[(false, false); 2], true, 1, true).unwrap()
    }

    fn batch_response(prompt: &str, hit: bool) -> BodyResponse {
        BodyResponse {
            request: super::super::BodyRequest { kind: "batch", text: prompt.into() },
            raw: Some(String::new()), hit, can_resend: false,
        }
    }

    fn late_repair_cache(last_hit: bool) -> Vec<(String, Vec<Option<String>>)> {
        let mut plan = crossing_with_tail();
        plan.retain_request(batch_response("crossing", false), vec![]);
        plan.advance_item();
        plan.retain_request(batch_response("tail", last_hit), vec![]);
        plan.pending = vec![0];
        plan.retain_request(batch_response("repair", false), vec![]);
        for (id, text) in ["从下限扫描至上限。", "电池干燥。"].into_iter().enumerate() {
            plan.accepted[id] = Some(AcceptedItem { text: text.into(), markers: vec![], pieces: vec![] });
        }
        plan.cache().into_iter()
            .map(|batch| (batch.response.request.text, batch.outputs)).collect()
    }

    #[test]
    fn reading_late_repair_keeps_each_miss_once() {
        assert_eq!(late_repair_cache(false), [
            ("crossing".into(), vec![Some("从下限扫描至上限。".into())]),
            ("tail".into(), vec![Some("电池干燥。".into())]),
        ]);
    }

    #[test]
    fn reading_late_repair_does_not_rewrite_a_cached_tail() {
        assert_eq!(late_repair_cache(true), [
            ("crossing".into(), vec![Some("从下限扫描至上限。".into())]),
        ]);
    }

    #[test]
    fn reading_late_repair_failure_keeps_source_and_caches_the_successful_tail() {
        let mut plan = crossing_with_tail();
        plan.retain_request(batch_response("crossing", false), vec![]);
        plan.advance_item();
        plan.retain_request(batch_response("tail", false), vec![]);
        plan.pending = vec![0];
        plan.retain_request(batch_response("failed correction", false), vec![]);
        let text = "电池干燥。";
        plan.accepted[1] = Some(AcceptedItem {
            text: text.into(), markers: vec![], pieces: vec![0..text.len()],
        });
        assert!(matches!(reassemble_fragment(0, &plan.items, &plan.accepted, || "We scan from"), Reassembly::Original));
        let second = reassemble_fragment(1, &plan.items, &plan.accepted, || "the lower limit to the upper limit. The cell is dry.");
        assert!(matches!(second, Reassembly::Translated { partial: true, text, .. }
            if text == "the lower limit to the upper limit. 电池干燥。"));
        let cached = plan.cache();
        assert_eq!(cached.len(), 1);
        assert_eq!(cached[0].response.request.text, "tail");
        assert_eq!(cached[0].outputs, [Some(text.into())]);
    }

    #[test]
    fn reading_late_repair_remembers_a_previous_correction_for_the_same_sentence() {
        let mut plan = crossing_with_tail();
        plan.retain_request(batch_response("crossing", false), vec![]);
        plan.retain_request(batch_response("repair", false), vec![]);
        plan.advance_item();
        plan.retain_request(batch_response("tail", false), vec![]);
        assert!(plan.request_for(1).can_retry(false));
        assert!(!plan.request_for(0).can_retry(false));
    }

    #[test]
    fn reading_late_repair_keeps_original_context_and_one_target_per_request() {
        let jobs = crossing_jobs();
        let mut plan = crossing_with_tail();
        let first = super::super::batch_prompt(&plan.rows(&jobs), "first-context", "zh", "", None, None, &[]);
        plan.retain_request(batch_response(&first, true), vec![0, 0]);
        plan.advance_item();
        let tail = super::super::batch_prompt(&plan.rows(&jobs), "tail-context", "zh", "", None, None, &[]);
        plan.retain_request(batch_response(&tail, false), vec![1]);
        for (id, issue) in [OutputError::MissingFormula, OutputError::MissingMember].into_iter().enumerate() {
            plan.remaining_repairs.push_back((id, Rejection::new(&plan.items[id], BatchFailure::Reply(issue))));
        }
        let Some(Decision::Retry(prompt)) = plan.next_repair(&jobs) else { panic!() };
        assert!(prompt.contains("first-context") && !prompt.contains("tail-context"));
        assert!(prompt.contains("protected value") && prompt.contains("cross_page_sentence"));
        assert_eq!(plan.pending, [0]);
        assert_eq!(plan.request_for(0).tracker_indices, [0, 0]);
        assert!(prompt.ends_with(&stage::batch_json(&plan.rows(&jobs))));
        plan.retain_request(batch_response(&prompt, false), vec![1, 2]);
        let Some(Decision::Retry(prompt)) = plan.next_repair(&jobs) else { panic!() };
        assert!(prompt.contains("tail-context") && !prompt.contains("first-context"));
        assert!(prompt.contains("enumeration") && !prompt.contains("cross_page_sentence"));
        assert_eq!(plan.pending, [1]);
        assert_eq!(plan.request_for(1).tracker_indices, [1]);
        assert!(prompt.ends_with(&stage::batch_json(&plan.rows(&jobs))));
        plan.retain_request(batch_response(&prompt, false), vec![3]);
        assert!(plan.next_repair(&jobs).is_none());
        for (id, text) in ["从下限扫描至上限。", "电池干燥。"].into_iter().enumerate() {
            assert!(!plan.request_for(id).can_retry(false));
            plan.accepted[id] = Some(AcceptedItem { text: text.into(), markers: vec![], pieces: vec![] });
        }
        let cached = plan.cache();
        assert_eq!(cached.len(), 2);
        assert_eq!(cached[0].response.request.text, first);
        assert_eq!(cached[1].response.request.text, tail);
    }

    #[test]
    fn reading_ownership_repair_groups_source_objects_and_keeps_the_original_key() {
        let object = |id| ordinary_stage::inline_placeholder("", id, 0, "", "\u{fffc}");
        let [left, from, to] = [1660, 1661, 1662].map(object);
        let mut jobs = [
            reading_job(0, "plain text", &format!("We measure around {} for lengths", left.token)),
            reading_job(0, "plain text", &format!("from {} to {}. The cell is dry.", from.token, to.token)),
        ];
        jobs[0].input.as_mut().unwrap().placeholders = vec![InputPlaceholder::Formula(left)];
        jobs[1].input.as_mut().unwrap().placeholders = vec![InputPlaceholder::Formula(from), InputPlaceholder::Formula(to)];
        let mut plan = PassageBatch::plan(&jobs, &[(false, false); 2], true, 1, true).unwrap();
        let first = super::super::batch_prompt(&plan.rows(&jobs), "original-context", "zh", "", None, None, &[]);
        plan.retain_request(batch_response(&first, false), vec![0, 0]);
        plan.advance_item();
        plan.retain_request(batch_response("cached tail", true), vec![1]);
        let conflict = BatchFailure::Pagination(PaginationError::OwnershipConflict { span: 1 });
        let rejection = Rejection::at_marker(&plan.items[0], 2, conflict);
        assert_eq!((rejection.fragment, rejection.marker_id), (1, Some(1662)));
        let prompt = plan.repair_prompt(&jobs, &[(0, rejection)]);
        assert!(prompt.contains("[f:1660] before [f:1661, f:1662]"), "{prompt}");
        assert!(prompt.contains("within each group"));
        assert!(prompt.contains("original-context") && !prompt.contains("The cell is dry."));
        assert_eq!(prompt.matches('\u{fffc}').count(), 3);
        assert!(prompt.ends_with(&stage::batch_json(&plan.rows(&jobs))));
        plan.retain_request(batch_response(&prompt, false), vec![1, 2]);
        assert!(!plan.request_for(0).can_retry(false));
        assert_eq!(plan.request_for(0).response.request.text, first);
    }

    #[test]
    fn draining_queued_and_dispatched_repairs_preserves_only_reviewed_gaps() {
        use super::super::{BatchQueue, Completed, PassageFlow, dispatch_tests::{request, work}};
        for reviewed in [false, true] {
            for dispatched in [false, true] {
                let mut queue = BatchQueue::new(vec![work(&["The gap is narrow. The pulse is short."])], 2, true);
                let Completed::Batch(first, reply) = request(&mut queue) else { panic!() };
                let tail = request(&mut queue);
                let mut work = queue.active.remove(&first.batch).unwrap();
                let prompt = reply.request.text.clone();
                if reviewed {
                    let PassageFlow::Planned(plan) = &mut work.flow else { panic!() };
                    plan.retain_request(reply, vec![]);
                }
                queue.retry(work, first, prompt.clone());
                if dispatched {
                    let Completed::Batch(retry, sent) = request(&mut queue) else { panic!() };
                    assert_eq!(sent.request.text, prompt);
                    assert_eq!(retry.item, 0);
                    assert!(!retry.allow_resend);
                    assert!(matches!(queue.receive(Completed::Stopped, true), Some(Completed::Stopped)));
                }
                assert!(queue.receive(tail, true).is_none());
                let Some(Completed::Batch(slot, _)) = queue.replies.next(true) else { panic!() };
                let PassageFlow::Planned(plan) = &mut queue.active.get_mut(&slot.batch).unwrap().flow else { panic!() };
                assert_eq!(plan.resume_review(slot.item), reviewed);
                assert_eq!(plan.review_index(), usize::from(reviewed));
            }
        }
    }

    fn independent_sentences() -> PassageBatch {
        let jobs = [reading_job(0, "plain text", "The arc is bright. The lens is clear. The air is still.")];
        PassageBatch::plan(&jobs, &[(false, false)], false, 1, true).unwrap()
    }

    #[test]
    fn stopped_repair_retains_the_failed_position_and_reviews_the_tail_once() {
        let mut plan = independent_sentences();
        plan.retain_request(batch_response("failed first", false), vec![]);
        assert!(!plan.resume_review(2));
        assert_eq!(plan.review_index(), 0);
        assert!(plan.resume_review(1));
        assert_eq!(plan.review_index(), 1);
        assert!(!plan.resume_review(2));
        assert_eq!(plan.request_for(0).response.request.text, "failed first");
        assert!(plan.cache().is_empty());
    }

    #[test]
    fn stopped_unreviewed_input_and_joined_passage_keep_their_own_positions() {
        let mut pending = independent_sentences();
        assert!(!pending.resume_review(1));
        assert!(pending.resume_review(0));
        let mut joined = crossing_with_tail();
        joined.retain_request(batch_response("crossing", false), vec![]);
        assert!(!joined.resume_review(1));
        assert!(joined.resume_review(0));
    }

    #[test]
    fn reading_late_repair_keeps_the_complete_batch_under_one_original_key() {
        let jobs = [
            reading_job(0, "plain text", "We collect samples. The result depends on"),
            reading_job(1, "plain text", "the applied pressure. The experiment continues."),
        ];
        let mut plan = PassageBatch::plan(&jobs, &[(false, false); 2], true, 1, false).unwrap();
        let original = super::super::batch_prompt(&plan.rows(&jobs), "batch-context", "zh", "", None, None, &[]);
        plan.retain_request(batch_response(&original, false), vec![]);
        let rejection = Rejection::new(&plan.items[1], BatchFailure::Reply(OutputError::Unassigned));
        let prompt = plan.repair_prompt(&jobs, &[(1, rejection)]);
        assert_eq!(plan.pending, [1]);
        plan.retain_request(batch_response(&prompt, false), vec![]);
        let expected = ["我们采集样本。", "结果取决于施加的压力。", "实验继续。"];
        for (id, text) in expected.iter().enumerate() {
            plan.accepted[id] = Some(AcceptedItem { text: text.to_string(), markers: vec![], pieces: vec![] });
        }
        let cached = plan.cache();
        assert_eq!(cached.len(), 1);
        assert_eq!(cached[0].response.request.text, original);
        assert_eq!(cached[0].outputs, expected.map(|text| Some(text.to_owned())));
    }
}

fn relocate_marker(input: &mut TranslateInput, marker: InputPlaceholder, incoming: bool) {
    if incoming {
        // An inline value may follow its translated clause onto the next
        // page. It still belongs before that paragraph's final display.
        if let Some(display) = input.placeholders.last().filter(|m| m.is_display())
            && let Some(at) = input.text.rfind(display.opening())
        {
            input.text.insert_str(at, marker.opening());
            input.placeholders.insert(input.placeholders.len() - 1, marker);
        } else {
            input.text.push_str(marker.opening());
            input.placeholders.push(marker);
        }
    } else {
        input.text = input.text.replacen(marker.opening(), "", 1);
        // Formula and style ids are allocated independently. Move only the
        // matching source block, even when a style has the same numeric id.
        input.placeholders.retain(|existing| existing.opening() != marker.opening());
    }
}

fn transfer_formula(
    document: &mut StylesAndFormulasIrDocument,
    from: &ordinary::Job,
    to: &ordinary::Job,
    marker: &InputPlaceholder,
) -> Option<FormulaId> {
    let InputPlaceholder::Formula(marker) = marker else { return None };
    if marker.is_list_marker { return None; }
    let source = &document.pages()[from.page];
    let target = &document.pages()[to.page];
    let paragraph = &source.paragraphs()[from.paragraph];
    let [StylesAndFormulasParagraphContent::Formula { id }] =
        &paragraph.content()[marker.composition_range.clone()] else { return None };
    let formula = source.formulas().get(*id);
    if paragraph.scope() != &RenderScope::PageMainStream
        || target.paragraphs()[to.paragraph].scope() != &RenderScope::PageMainStream
        || formula.characters.iter().any(|character| character.link_anchor_id().is_some())
        || formula.continues_previous
    {
        return None;
    }
    if from.page == to.page && formula.characters.is_empty() { return Some(*id); }
    if marker.is_source_object() || !formula.curves.is_empty() || !formula.forms.is_empty() {
        return None;
    }
    if from.page == to.page { return Some(*id); }
    let mut styles = Vec::new();
    for character in &formula.characters {
        let mut style = source.styles().get(*character.style()).clone();
        let key = style.font_key.as_deref()?;
        let fonts = document.fonts();
        let xref = source.fonts().iter().map(|id| fonts.get(*id))
            .find(|font| font.source_key == key)?.xref_id?;
        let target_font = target.fonts().iter().map(|id| fonts.get(*id))
            .find(|font| font.xref_id == Some(xref))?;
        style.font_key = Some(target_font.source_key.clone());
        styles.push(style);
    }
    let mut formula = formula.clone();
    let target = &mut document.pages_mut()[to.page];
    for (character, style) in formula.characters.iter_mut().zip(styles) {
        *character = StylesAndFormulasCharacter::new(
            *character.link_anchor_id(), *character.horizontal_aspect(),
            target.styles_mut().push(style), *character.bounding_box(),
            character.render_order().clone(), *character.advance(), *character.vertical(),
            *character.scale(), *character.is_debug_overlay(), *character.formula_layout_id(),
            character.payload().clone(),
        );
    }
    Some(target.formulas_mut().push(formula))
}

pub(super) struct PassageContext<'work> {
    pub jobs: &'work [ordinary::Job],
    pub document: &'work StylesAndFormulasIrDocument,
    pub batch: &'work stage::BatchPlan,
    pub tracker_group: usize,
    pub terms: &'work TermCheck<'work>,
    pub write_tracking: bool,
    pub mapper: &'work FontMapper,
    pub lang: &'work str,
    pub page_offset: u64,
    pub retry_unchanged: bool,
}

pub(super) enum Decision {
    Retry(String),
    NextItem,
    Publish {
        results: Vec<AppliedJob>,
        cacheable: bool,
    },
}

struct Rejection {
    cause: BatchFailure,
    fragment: usize,
    marker_id: Option<i64>,
}

impl Rejection {
    fn new(item: &PassageItem, cause: BatchFailure) -> Self {
        Self {
            cause,
            fragment: item.sources[0].fragment,
            marker_id: None,
        }
    }

    fn at_marker(item: &PassageItem, index: usize, cause: BatchFailure) -> Self {
        let marker = &item.input.placeholders[index];
        Self {
            cause,
            fragment: item.sources[item.owner(index)].fragment,
            // <eq/> has no ID in the translated text.
            marker_id: (!marker.is_display()).then(|| marker.marker_id()),
        }
    }
}

impl PassageContext<'_> {
    fn tracker(&self, fragment: usize) -> Tracker {
        let kind = self.batch.kind;
        let index = if kind == stage::GroupKind::Page {
            self.jobs[fragment].paragraph
        } else {
            fragment
        };
        Tracker {
            kind,
            group: self.tracker_group,
            index,
        }
    }

    fn input(&self, fragment: usize) -> &TranslateInput {
        self.jobs[fragment]
            .input
            .as_ref()
            .expect("planned passage input")
    }

    fn log_rejection(&self, id: usize, rejection: &Rejection, retry: bool) {
        let fragment = rejection.fragment;
        let job = &self.jobs[fragment];
        let page_number = |page: usize| {
            self.page_offset + u64::from(self.document.pages()[page].page_number().0) + 1
        };
        let mut location = BatchFailure::location(Some(&rejection.cause), job, page_number);
        if !matches!(rejection.cause, BatchFailure::Measurement { .. }) {
            location.push_str(&format!(" fragment={}", fragment + 1));
        }
        let marker = rejection
            .marker_id
            .map_or_else(|| "-".to_owned(), |id| id.to_string());
        let module = match rejection.cause {
            BatchFailure::Pagination(_) => "pagination",
            BatchFailure::RequestRejected => "transport",
            BatchFailure::MissingGlossaryTerm(_) => "glossary",
            _ => "reply",
        };
        log::warn!(target: "babeldoc.translation",
            "{location} batch={} id={id} stage={:?} reason={} retry={retry} marker_id={marker} module={module}",
            self.batch.id, self.batch.kind, rejection.cause.code());
    }

    fn measurement_error(
        jobs: &[ordinary::Job],
        item: &PassageItem,
        text: &str,
        difference: ordinary_stage::MeasurementDifference,
    ) -> Rejection {
        let fragment = item
            .sources
            .iter()
            .find(|source| {
                let prose = &jobs[source.fragment].input.as_ref().unwrap().text[source.range.clone()];
                match &difference {
                    ordinary_stage::MeasurementDifference::Values { missing, .. } => missing
                        .iter()
                        .any(|value| ordinary_stage::measurement_offset(prose, value).is_some()),
                    _ => false,
                }
            })
            .or_else(|| {
                let ordinary_stage::MeasurementDifference::Values { extra, .. } = &difference
                else {
                    return None;
                };
                let offset = ordinary_stage::measurement_offset(text, extra.first()?)?;
                item.sources.iter().rev().find(|source| {
                    source.markers.clone().any(|index| {
                        text[..offset].contains(item.input.placeholders[index].opening())
                    })
                })
            })
            .unwrap_or(&item.sources[0])
            .fragment;
        let job = &jobs[fragment];
        Rejection {
            cause: BatchFailure::Measurement {
                page: job.page,
                paragraph: job.paragraph,
                fragment: fragment + 1,
                difference,
            },
            fragment,
            marker_id: None,
        }
    }
}

impl PassageBatch {
    fn relocated_paragraph(
        &self,
        context: &PassageContext<'_>,
        fragment: usize,
    ) -> Option<(StylesAndFormulasParagraph, TranslateInput)> {
        let moves = self.moves().filter(|(id, _, _, _)| {
            self.items[*id].sources.iter().any(|source| source.fragment == fragment)
        }).collect::<Vec<_>>();
        if moves.is_empty() { return None; }
        let job = &context.jobs[fragment];
        let mut paragraph = context.document.pages()[job.page].paragraphs()[job.paragraph].clone();
        let mut input = context.input(fragment).clone();
        let mut removed = Vec::new();
        for (id, index, _, target) in moves {
            let item = &self.items[id];
            let incoming = item.sources[target].fragment == fragment;
            let mut marker = item.input.placeholders[index].clone();
            let InputPlaceholder::Formula(formula) = &mut marker else { unreachable!() };
            if incoming {
                let position = paragraph.content().len();
                formula.composition_range = position..position + 1;
                paragraph.content_mut().push(StylesAndFormulasParagraphContent::Formula {
                    id: self.portable[&(id, index, target)],
                });
            } else {
                removed.push(formula.composition_range.start);
            }
            relocate_marker(&mut input, marker, incoming);
        }
        removed.sort_unstable();
        for position in removed.into_iter().rev() {
            paragraph.content_mut().remove(position);
            for marker in &mut input.placeholders {
                match marker {
                    InputPlaceholder::Formula(formula) if formula.composition_range.start > position => {
                        formula.composition_range.start -= 1;
                        formula.composition_range.end -= 1;
                    }
                    InputPlaceholder::Rich(style) if style.composition_index > position => {
                        style.composition_index -= 1;
                    }
                    _ => {}
                }
            }
        }
        Some((paragraph, input))
    }

    pub(super) fn plan(
        jobs: &[ordinary::Job],
        selection_edges: &[(bool, bool)],
        joined: bool,
        min_length: usize,
        check_prose: bool,
    ) -> Option<Self> {
        let separate = |job: &ordinary::Job| check_prose && job.reading_text();
        let independent = jobs.iter().all(separate);
        let over_budget = |job: &ordinary::Job| {
            stage::is_body(job.layout_label.as_deref())
                && !job.algorithm_row
                && !job.is_reference()
                && !job.vertical
                && job.eligible
                && job
                    .input
                    .as_ref()
                    .is_some_and(|input| input.placeholders.len() > MARKER_BUDGET)
        };
        let items = if joined {
            let inputs = jobs
                .iter()
                .map(|job| job.input.as_ref().unwrap())
                .collect::<Vec<_>>();
            plan_body_passage(
                &inputs,
                selection_edges[0].0,
                selection_edges.last().unwrap().1,
                independent,
            )
        } else {
            if !jobs.iter().enumerate().any(|(index, job)| {
                over_budget(job) || selection_edges[index] != (false, false) || separate(job)
            }) {
                return None;
            }
            let mut planned = Vec::new();
            let mut split = false;
            for (fragment, job) in jobs.iter().enumerate() {
                let Some(input) = &job.input else { continue };
                if !job.meets_min_length(&input.text, min_length) {
                    continue;
                }
                let (before, after) = selection_edges[fragment];
                if over_budget(job) || before || after || separate(job) {
                    let mut groups =
                        plan_body_passage(&[input], before, after, separate(job));
                    split |= groups.len() > 1 || groups.iter().any(|group| !group.submitted);
                    for group in &mut groups {
                        group.sources[0].fragment = fragment;
                    }
                    planned.extend(groups);
                } else {
                    planned.push(PassageItem {
                        input: input.clone(),
                        sources: vec![SourceRange {
                            fragment,
                            range: 0..input.text.len(),
                            markers: 0..input.placeholders.len(),
                        }],
                        submitted: true,
                    });
                }
            }
            if !split && !(independent && planned.len() > 1) {
                return None;
            }
            planned
        };
        let requests = items.iter().map(|item| MathRequest::for_passage(item, |fragment| {
            let job = &jobs[fragment];
            (job.input.as_ref().unwrap(), job.math_context.as_ref())
        })).collect();
        let mut submitted = items.iter().enumerate().filter_map(|(id, item)| item.submitted.then_some(id));
        let pending = if independent { submitted.next().into_iter().collect() } else { submitted.by_ref().collect() };
        let remaining_singles = submitted.collect();
        Some(Self {
            portable: HashMap::new(),
            whole_jobs: HashMap::new(),
            accepted: (0..items.len()).map(|_| None).collect(),
            pending,
            items,
            requests,
            remaining_repairs: VecDeque::new(),
            remaining_singles,
            independent,
            completed_requests: BTreeMap::new(),
            prepared: None,
            joined,
        })
    }

    pub(super) fn prepare_formulas(&mut self, document: &mut StylesAndFormulasIrDocument, jobs: &[ordinary::Job]) {
        for (id, item) in self.items.iter().enumerate() {
            if !item.submitted || item.sources.len() != 2 { continue; }
            for (index, marker) in item.input.placeholders.iter().enumerate() {
                let owner = item.owner(index);
                let target = 1 - owner;
                let from = &jobs[item.sources[owner].fragment];
                let to = &jobs[item.sources[target].fragment];
                if let Some(formula) = transfer_formula(document, from, to, marker) {
                    self.portable.insert((id, index, target), formula);
                }
            }
        }
    }

    fn moves(&self) -> impl Iterator<Item = (usize, usize, usize, usize)> + '_ {
        self.accepted.iter().enumerate().filter_map(|(id, reply)| {
            let reply = reply.as_ref()?;
            (reply.pieces.len() == 2).then_some((id, reply))
        }).flat_map(move |(id, reply)| {
            reply.markers.iter().filter_map(move |(range, index)| {
                let owner = self.items[id].owner(*index);
                let target = usize::from(!reply.pieces[0].contains(&range.start));
                (owner != target).then_some((id, *index, owner, target))
            })
        })
    }

    pub(super) fn moved_formulas(&self) -> bool {
        self.moves().next().is_some()
    }

    pub(super) fn next_independent(&self, after: usize) -> Option<usize> {
        if !self.independent { return None; }
        (after + 1..self.items.len()).find(|&id| self.items[id].submitted)
    }

    pub(super) fn review_index(&self) -> usize {
        if self.independent { self.pending[0] } else { 0 }
    }

    pub(super) fn independent_row(&self, index: usize, jobs: &[ordinary::Job]) -> (stage::RequestRow, usize) {
        (self.row(index, jobs), self.requests[index].tokens())
    }

    fn row(&self, index: usize, jobs: &[ordinary::Job]) -> stage::RequestRow {
        let item = &self.items[index];
        let first = &jobs[item.sources[0].fragment];
        let label = if !self.joined {
            first.layout_label.clone()
        } else if item.sources.len() == 1 {
            Some("passage_context".into())
        } else if item.sources.iter().any(|part| jobs[part.fragment].page != first.page) {
            Some("cross_page_sentence".into())
        } else {
            Some("cross_column_sentence".into())
        };
        let request = &self.requests[index];
        stage::RequestRow {
            input: request.text.clone(), layout_label: label, math_context: request.context.clone(),
        }
    }

    pub(super) fn rows(&self, jobs: &[ordinary::Job]) -> Vec<stage::RequestRow> {
        self.pending.iter().map(|&index| self.row(index, jobs)).collect()
    }

    fn request_for(&self, id: usize) -> &RetainedRequest {
        let key = if self.independent { id } else { 0 };
        &self.completed_requests[&key]
    }

    pub(super) fn pending_tokens(&self) -> usize {
        self.pending
            .iter()
            .map(|&id| self.requests[id].tokens())
            .sum()
    }

    fn retain_request(&mut self, mut response: BodyResponse, tracker_indices: Vec<usize>) {
        let key = self.review_index();
        let repaired = if let Some(original) = self.completed_requests.remove(&key) {
            response.request = original.response.request;
            true
        } else {
            false
        };
        self.completed_requests.insert(key, RetainedRequest { response, repaired, tracker_indices });
    }

    pub(super) fn resume_review(&mut self, item: usize) -> bool {
        if self.independent && !self.joined && self.remaining_singles.front() == Some(&item)
            && self.completed_requests.contains_key(&self.pending[0])
        {
            self.advance_item();
        }
        self.review_index() == item
    }

    pub(super) fn advance_item(&mut self) {
        self.pending[0] = self.remaining_singles.pop_front().unwrap();
    }

    pub(super) fn cache(&mut self) -> Vec<PendingBatch> {
        let mut ready = Vec::new();
        for (id, request) in std::mem::take(&mut self.completed_requests) {
            if request.response.hit && !request.repaired {
                continue;
            }
            let outputs = if self.independent {
                let Some(accepted) = self.accepted[id].take() else { continue };
                vec![Some(accepted.text)]
            } else {
                self.accepted.iter_mut().map(|reply| reply.take().map(|accepted| accepted.text)).collect()
            };
            ready.push(PendingBatch { response: request.response, outputs });
        }
        ready
    }

    pub(super) fn prepare_repair(&mut self, jobs: &[ordinary::Job], id: usize, response: &BodyResponse) -> bool {
        if !self.independent || id != self.pending[0] || self.items[id].input.placeholders.is_empty() {
            return false;
        }
        let item = &self.items[id];
        let replies = response.batch_outputs(1);
        let read_only = ReadOnlyMath::from_contexts(self.requests[id].context.as_ref());
        let output = response.checked_reply(&read_only, &item.input, replies[0].as_deref());
        let checked = self.check_item(jobs, id, output);
        let missing = matches!(&checked, Err(Rejection {
            cause: BatchFailure::Reply(OutputError::MissingFormula), marker_id: Some(marker_id), ..
        }) if item.input.placeholders.iter().any(|marker| matches!(marker,
            InputPlaceholder::Formula(formula) if formula.id == *marker_id && formula.inline_value().is_some()
        )));
        self.prepared = Some(Box::new(checked));
        missing
    }

    fn check_item(
        &self,
        jobs: &[ordinary::Job],
        id: usize,
        output: Result<&str, BatchFailure>,
    ) -> CheckedItem {
        let item = &self.items[id];
        let text = output.map_err(|cause| Rejection::new(item, cause))?;
        if let Some((owner, index)) = foreign_marker(&self.items, id, text) {
            return Err(Rejection::at_marker(
                owner,
                index,
                BatchFailure::ForeignMarker,
            ));
        }
        let check_measurements = item
            .sources
            .iter()
            .any(|part| jobs[part.fragment].input.as_ref().unwrap().has_measurements());
        let (reply, markers) =
            ordinary_stage::checked_output(&item.input, text, check_measurements).map_err(
                |failure| match failure {
                    OutputFailure::Measurement(difference) => {
                        PassageContext::measurement_error(jobs, item, text, difference)
                    }
                    OutputFailure::Marker { issue, index } => {
                        Rejection::at_marker(item, index, BatchFailure::Reply(issue))
                    }
                    OutputFailure::Reply(issue) => Rejection::new(item, BatchFailure::Reply(issue)),
                },
            )?;
        if let Some(issue) =
            passage_text_issue(&item.input, &reply, &markers, TextScope::RequestItem)
        {
            return Err(Rejection::new(item, BatchFailure::Reply(issue)));
        }
        let pieces = if item.sources.len() == 1 {
            vec![0..reply.len()]
        } else {
            Vec::new()
        };
        Ok(AcceptedItem {
            text: reply.into_owned(),
            markers,
            pieces,
        })
    }

    fn review_item(&mut self, context: &PassageContext<'_>, id: usize, checked: CheckedItem) -> Option<Rejection> {
        let accepted = match checked {
            Ok(accepted) => accepted,
            Err(rejection) => return Some(rejection),
        };
        let item = &self.items[id];
        if let Some(issue) = context.terms.prose_issue(&context.jobs[item.sources[0].fragment], &item.input, &accepted.text)
        {
            return Some(Rejection::new(item, BatchFailure::Reply(issue)));
        }
        if let Some(entry) = item.sources.iter().find_map(|part| {
            context
                .terms
                .missing(&context.jobs[part.fragment], &item.input, &accepted.text)
        }) {
            return Some(Rejection::new(
                item,
                BatchFailure::MissingGlossaryTerm(entry.clone()),
            ));
        }
        self.accepted[id] = Some(accepted);
        None
    }

    fn parse_whole_job(
        &mut self,
        context: &PassageContext<'_>,
        tracking: &mut stage::DocumentTracking,
        id: usize,
        output: Result<&str, BatchFailure>,
    ) -> PyResult<Option<Rejection>> {
        let item = &self.items[id];
        let fragment = item.sources[0].fragment;
        let reply = output.as_ref().ok().copied();
        let mut result = AppliedJob::parse(
            &context.jobs[fragment],
            &item.input,
            output,
            context.document,
            context.tracker(fragment).slot(tracking),
            Some(context.terms),
        )?;
        let failure = result.error.take().map(|cause| Rejection::new(item, cause));
        if let Some(previous) = self.whole_jobs.remove(&fragment) {
            result.keep_accepted_parts(previous);
        }
        if failure.is_none() {
            self.accepted[id] = Some(AcceptedItem {
                text: result.corrected.take().unwrap_or_else(|| reply.unwrap().to_owned()),
                markers: Vec::new(),
                pieces: Vec::new(),
            });
        }
        self.whole_jobs.insert(fragment, result);
        Ok(failure)
    }

    fn next_single(&mut self, context: &PassageContext<'_>) -> Option<Decision> {
        let id = self.remaining_singles.pop_front()?;
        self.pending = vec![id];
        let rows = stage::batch_json(&self.rows(context.jobs));
        let original = &self.completed_requests[&0].response.request.text;
        Some(Decision::Retry(stage::render_subset_prompt(
            original, "", &rows,
        )))
    }

    fn repair_prompt(
        &mut self,
        jobs: &[ordinary::Job],
        failures: &[(usize, Rejection)],
    ) -> String {
        self.pending = failures.iter().map(|(id, _)| *id).collect();
        let mut correction = String::from(
            "\nTranslate only the supplied items. Keep each style tag paired around its text. Copy each placeholder exactly once with its clause in the same item. Do not output page or column separators.",
        );
        for (index, (id, rejection)) in failures.iter().enumerate() {
            if let BatchFailure::Pagination(PaginationError::OwnershipConflict { .. }) = rejection.cause {
                let item = &self.items[*id];
                let groups = item.sources.iter().filter(|part| !part.markers.is_empty()).map(|part| {
                    let markers = item.input.placeholders[part.markers.clone()].iter().map(|marker| {
                        match marker {
                            InputPlaceholder::Formula(_) if marker.is_display() => "display equation".to_owned(),
                            InputPlaceholder::Formula(f) => format!("f:{}", f.id),
                            InputPlaceholder::Rich(style) => format!("style:{}", style.id),
                        }
                    }).collect::<Vec<_>>();
                    format!("[{}]", markers.join(", "))
                }).collect::<Vec<_>>();
                correction.push_str(&format!(
                    "\nFor id {index}: Keep the source fragments in order, with their clauses and markers: {}. Reorder only within each group as needed for natural phrasing. Do not output the group notation.",
                    groups.join(" before ")
                ));
            }
            if let Some(instruction) = rejection.cause.repair_instruction() {
                correction.push_str(&format!("\nFor id {index}: {instruction}"));
            }
            if let Some(marker) = rejection.marker_id
                && matches!(rejection.cause, BatchFailure::Reply(OutputError::MissingFormula))
            {
                correction.push_str(&format!(" Restore the source marker with ID {marker}."));
            }
        }
        let rows = stage::batch_json(&self.rows(jobs));
        let original = &self.request_for(self.pending[0]).response.request.text;
        stage::render_subset_prompt(original, &correction, &rows)
    }

    fn next_repair(&mut self, jobs: &[ordinary::Job]) -> Option<Decision> {
        let failure = self.remaining_repairs.pop_front()?;
        Some(Decision::Retry(self.repair_prompt(jobs, &[failure])))
    }

    pub(super) fn receive(
        &mut self,
        context: &PassageContext<'_>,
        tracking: &mut stage::DocumentTracking,
        response: BodyResponse,
        stopped: bool,
    ) -> PyResult<Decision> {
        let tracker_indices = if self.independent && context.write_tracking {
            self.items[self.pending[0]].sources.iter().map(|part| {
                context.tracker(part.fragment).slot(tracking).llm_translate_trackers.len()
            }).collect()
        } else {
            Vec::new()
        };
        self.record_request(context, tracking, &response);
        let mut failures = self.receive_replies(context, tracking, &response)?;
        self.retain_request(response, tracker_indices);
        if self.joined && (self.remaining_singles.is_empty() || (stopped && !self.independent)) {
            self.distribute_replies(context, &mut failures);
        }
        let repairs = self.select_repairs(context, tracking, failures, stopped);
        if self.independent {
            self.remaining_repairs.extend(repairs);
            if !stopped && let Some(request) = self.next_repair(context.jobs) {
                return Ok(request);
            }
            if !self.remaining_singles.is_empty() {
                return Ok(Decision::NextItem);
            }
        } else if !repairs.is_empty() {
            if self.completed_requests[&0].response.raw.is_some() {
                return Ok(Decision::Retry(self.repair_prompt(context.jobs, &repairs)));
            }
            self.remaining_singles = repairs.into_iter().map(|(id, _)| id).collect();
        }
        if !stopped && let Some(request) = self.next_single(context) {
            return Ok(request);
        }
        let results = self.reassemble(context, tracking)?;
        let cacheable = (self.independent || self.accepted.iter().all(Option::is_some))
            && results.iter().all(|result| result.error.is_none());
        Ok(Decision::Publish { results, cacheable })
    }

    fn record_request(
        &self,
        context: &PassageContext<'_>,
        tracking: &mut stage::DocumentTracking,
        response: &BodyResponse,
    ) {
        let mut tracked = std::collections::HashSet::new();
        for &id in &self.pending {
            for part in &self.items[id].sources {
                if !tracked.insert(part.fragment) {
                    continue;
                }
                let slot = context.tracker(part.fragment).slot(tracking);
                let input = context.input(part.fragment);
                slot.pdf_unicode = Some(context.jobs[part.fragment].text.clone());
                slot.input = Some(input.text.clone());
                slot.original_placeholders = input.original_tokens.clone();
                slot.placeholders = ordinary::tracking_placeholders(input);
                slot.multi_paragraph_id = Some(context.batch.id);
                slot.multi_paragraph_index = Some(id);
                if context.write_tracking {
                    slot.llm_translate_trackers.push(response.tracking());
                }
            }
        }
    }

    fn receive_replies(
        &mut self,
        context: &PassageContext<'_>,
        tracking: &mut stage::DocumentTracking,
        response: &BodyResponse,
    ) -> PyResult<Vec<(usize, Rejection)>> {
        if let Some(checked) = self.prepared.take() {
            let id = self.pending[0];
            let failure = self.review_item(context, id, *checked);
            return Ok(failure.map(|error| (id, error)).into_iter().collect());
        }
        let replies = response.batch_outputs(self.pending.len());
        let read_only = ReadOnlyMath::from_contexts(self.pending.iter().filter_map(|&id| self.requests[id].context.as_ref()));
        let mut failures = Vec::new();
        for (position, reply) in replies.iter().enumerate() {
            let id = self.pending[position];
            let item = &self.items[id];
            let output = response.checked_reply(&read_only, &item.input, reply.as_deref());
            let failure = if let [source] = item.sources.as_slice()
                && source.covers_paragraph(context.input(source.fragment))
                && !self.joined
            {
                self.parse_whole_job(context, tracking, id, output)?
            } else {
                let checked = self.check_item(context.jobs, id, output);
                self.review_item(context, id, checked)
            };
            if let Some(failure) = failure {
                failures.push((id, failure));
            }
        }
        Ok(failures)
    }

    fn distribute_replies(
        &mut self,
        context: &PassageContext<'_>,
        failures: &mut Vec<(usize, Rejection)>,
    ) {
        let measure =
            PassageMeasure::new(context.document, context.mapper, context.jobs, context.lang);
        for id in 0..self.items.len() {
            if self.items[id].sources.len() == 1 || self.accepted[id].is_none() {
                continue;
            }
            match self.distribute(context, &measure, id) {
                Ok(ranges) => self.accepted[id].as_mut().unwrap().pieces = ranges,
                Err(rejection) => {
                    self.accepted[id] = None;
                    failures.push((id, rejection));
                }
            }
        }
    }

    fn select_repairs(
        &self,
        context: &PassageContext<'_>,
        tracking: &mut stage::DocumentTracking,
        failures: Vec<(usize, Rejection)>,
        stopped: bool,
    ) -> Vec<(usize, Rejection)> {
        let mut repairs = Vec::new();
        for (id, rejection) in failures {
            let item = &self.items[id];
            let request = self.request_for(id);
            let retry = !stopped && request.can_retry(self.pending.len() > 1)
                && match &rejection.cause {
                    BatchFailure::Pagination(PaginationError::OwnershipConflict { .. }) => self.independent,
                    BatchFailure::Pagination(PaginationError::NoLegalBreak) => false,
                    cause => cause.allow_repair(
                        &context.jobs[rejection.fragment],
                        &item.input,
                        context.retry_unchanged,
                    ),
                };
            context.log_rejection(id, &rejection, retry);
            if context.write_tracking {
                for (index, part) in item.sources.iter().enumerate() {
                    let records = &mut context.tracker(part.fragment).slot(tracking).llm_translate_trackers;
                    let record = if self.independent {
                        &mut records[request.tracker_indices[index]]
                    } else {
                        records.last_mut().unwrap()
                    };
                    record.has_error = true;
                    record.error_message = rejection.cause.code().to_owned();
                    record.fallback_to_translate = retry;
                }
            }
            if retry {
                repairs.push((id, rejection));
            }
        }
        repairs
    }
}

impl PassageBatch {
    fn distribute(
        &self,
        context: &PassageContext<'_>,
        measure: &PassageMeasure<'_>,
        id: usize,
    ) -> Result<Vec<Range<usize>>, Rejection> {
        let item = &self.items[id];
        let reply = self.accepted[id].as_ref().unwrap();
        let pieces =
            measure
                .paginate(&self.items, &self.accepted, id, |index, target| {
                    self.portable.contains_key(&(id, index, target))
                })
                .map_err(|issue| match issue {
                    PaginationError::NoLegalBreak => {
                        Rejection::new(item, BatchFailure::Pagination(issue))
                    }
                    PaginationError::OwnershipConflict { span } => Rejection::at_marker(
                        item,
                        reply.markers[span].1,
                        BatchFailure::Pagination(issue),
                    ),
                })?;
        for (owner, range) in pieces.iter().enumerate() {
            if range.is_empty() {
                continue;
            }
            let fragment = item.sources[owner].fragment;
            let mut input = item.source_input(owner, context.input(fragment));
            for (span, index) in &reply.markers {
                let belongs = item.owner(*index) == owner;
                let placed = range.contains(&span.start);
                if belongs != placed {
                    relocate_marker(&mut input, item.input.placeholders[*index].clone(), placed);
                }
            }
            let (text, markers) = ordinary_stage::checked_output(
                &input,
                &reply.text[range.clone()],
                context.input(fragment).has_measurements(),
            )
            .map_err(|failure| {
                let job = &context.jobs[fragment];
                let cause = match failure {
                    OutputFailure::Marker { issue, index } => {
                        return Rejection::at_marker(
                            item,
                            item.input.placeholders.iter().position(|marker| {
                                marker.opening() == input.placeholders[index].opening()
                            }).expect("passage marker"),
                            BatchFailure::Reply(issue),
                        );
                    }
                    OutputFailure::Measurement(difference) => BatchFailure::Measurement {
                        page: job.page,
                        paragraph: job.paragraph,
                        fragment: fragment + 1,
                        difference,
                    },
                    OutputFailure::Reply(issue) => BatchFailure::Reply(issue),
                };
                Rejection {
                    cause,
                    fragment,
                    marker_id: None,
                }
            })?;
            if item.sources[owner].covers_paragraph(context.input(fragment))
                && let Some(issue) =
                    passage_text_issue(&input, &text, &markers, TextScope::PhysicalParagraph)
            {
                return Err(Rejection {
                    cause: BatchFailure::Reply(issue),
                    fragment,
                    marker_id: None,
                });
            }
        }
        Ok(pieces)
    }

    pub(super) fn preserve_unsubmitted(
        &mut self,
        context: &PassageContext<'_>,
        tracking: &mut stage::DocumentTracking,
    ) -> PyResult<Vec<AppliedJob>> {
        self.reassemble(context, tracking)
    }

    fn reassemble(
        &mut self,
        context: &PassageContext<'_>,
        tracking: &mut stage::DocumentTracking,
    ) -> PyResult<Vec<AppliedJob>> {
        let mut results = Vec::new();
        for (fragment, job) in context.jobs.iter().enumerate() {
            if let Some(result) = self.whole_jobs.remove(&fragment) {
                results.push(result);
                continue;
            }
            let assembly = reassemble_fragment(fragment, &self.items, &self.accepted, || {
                &context.input(fragment).text
            });
            let (id, assembled, partial) = match assembly {
                Reassembly::Unassigned => continue,
                Reassembly::Translated {
                    first_id,
                    text,
                    partial,
                } => (first_id, text, partial),
                Reassembly::Original => {
                    results.push(AppliedJob {
                        parts: ordinary::expanded_job_output(job, context.input(fragment), None)
                            .into_iter()
                            .map(|(page, paragraph, _, _)| {
                                (
                                    (page, paragraph),
                                    AppliedParagraph::Passthrough(
                                        PassthroughReason::NoTranslatedText,
                                    ),
                                )
                            })
                            .collect(),
                        error: None,
                        corrected: None,
                    });
                    continue;
                }
            };
            let slot = context.tracker(fragment).slot(tracking);
            let mut result = if let Some((paragraph, input)) = self.relocated_paragraph(context, fragment) {
                let (applied, failure) = super::apply_output(
                    &paragraph, &input, Some(&assembled), TranslationPath::LlmOnly, slot,
                )?;
                AppliedJob {
                    parts: vec![((job.page, job.paragraph), applied)],
                    error: failure.map(|(issue, difference)| match difference {
                        Some(difference) => BatchFailure::Measurement {
                            page: job.page, paragraph: job.paragraph, fragment: fragment + 1, difference,
                        },
                        None => BatchFailure::Reply(issue),
                    }),
                    corrected: None,
                }
            } else {
                AppliedJob::parse(job, context.input(fragment), Ok(&assembled), context.document, slot, None)?
            };
            if let Some(error) = &result.error {
                let page_number = context.page_offset
                    + u64::from(context.document.pages()[job.page].page_number().0)
                    + 1;
                log::warn!(target: "babeldoc.translation", "page={page_number} paragraph={} fragment={} batch={} id={id} stage=Reassemble reason={} retry=false module=reassembly", job.paragraph + 1, fragment + 1, context.batch.id, error.code());
            }
            if partial {
                for (_, paragraph) in &mut result.parts {
                    if let AppliedParagraph::Translated {
                        outcome: ParagraphTranslationOutcome::Translated { path, .. },
                        ..
                    } = paragraph
                    {
                        *path = TranslationPath::PartialPassage;
                    }
                }
            }
            results.push(result);
        }
        Ok(results)
    }
}
