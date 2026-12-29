//! Native LLM-only batch planner and translator bridge over `StylesAndFormulasIrDocument`.
mod measure;
mod passage;

use super::{
    BodyRequest, BodyResponse,
    ordinary::{self, RegexService},
    paragraph_output::{
        AppliedParagraph, ParsedOutput, ReadingReview, ReplyOrder, apply_output, apply_parsed_output,
        materialize_applied_paragraph, sf_char_to_tr_char,
        sf_content_to_tr_content,
    },
};
use crate::{
    callbacks::{self, CancelFlag, ProgressError, PythonService, Recorder},
    font_mapper::FontMapperHandle,
    translation_service::{BodyRequests, TranslatorPoolPair},
};
use babeldoc_ir::{
    IneligibleReason, ParagraphTranslationOutcome, PassthroughReason, SkipTranslationReason,
    StylesAndFormulasIrDocument, TranslationIrDocument, TranslationParagraph, TranslationPath,
};
use babeldoc_pipeline_stages::{
    ProgressReporter,
    runtime::shared_context::SharedContextRoot,
    shared::layout_helper::is_list_item,
    translation::{
        author_names::{self, Byline},
        glossary::{Glossary, GlossaryEntry, missing_term, normalize_source},
        llm_only as stage,
        math_request::{MathRequest, ReadOnlyMath, context_tokens},
        ordinary::{
            self as ordinary_stage, OutputError, build_passthrough_outcome, build_skipped_translation_outcome,
        },
        pagination::PaginationError,
        reference::title,
        paragraph_helpers::caption_heading,
    },
};
use pyo3::{prelude::*, types::PyTuple};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

const MEASUREMENT_REPAIR: &str = "The previous translation changed numeric data. Copy each literal number, sign, unit and chemical formula exactly as written, with the same number of occurrences. Keep the original formula even if the glossary translates its name. Keep journal volume numbers inside their original style tags. Copy each complete protected tag unchanged and never repeat its value outside it.";

enum PassageFlow {
    Separate(Option<Box<PreparedParagraph>>),
    Planned(passage::PassageBatch),
}

struct Work {
    batch: stage::BatchPlan,
    jobs: Vec<ordinary::Job>,
    prompt: String,
    title_context: Option<(String, String)>,
    local_title_context: Option<(String, String)>,
    input_count: usize,
    tracker_group: usize,
    skipped_count: usize,
    flow: PassageFlow,
}

struct BatchSlot {
    batch: usize,
    item: usize,
    tokens: usize,
    allow_resend: bool,
}

struct PreparedParagraph {
    outputs: Vec<Option<String>>,
    parsed: Result<ParsedOutput<'static>, BatchFailure>,
}

impl Work {
    fn independent_repair(&mut self, slot: &BatchSlot, response: &BodyResponse) -> bool {
        let [job] = self.jobs.as_slice() else { return false };
        if self.batch.joined || !job.reading_text() || !slot.allow_resend || response.hit || response.raw.is_none() {
            return false;
        }
        match &mut self.flow {
            PassageFlow::Planned(plan) => plan.prepare_repair(&self.jobs, slot.item, response),
            PassageFlow::Separate(prepared) => {
                let input = job.input.as_ref().unwrap();
                if input.placeholders.is_empty() { return false; }
                let outputs = response.batch_outputs(1);
                let read_only = ReadOnlyMath::from_contexts(job.math_context.as_ref());
                let parsed = response.checked_reply(&read_only, input, outputs[0].as_deref()).map(|text| {
                    ordinary_stage::try_parse_output_detailed(input, text)
                        .map(|(text, parts)| (std::borrow::Cow::Owned(text.into_owned()), parts))
                });
                let missing = matches!(parsed, Ok(Err((OutputError::MissingFormula, _))));
                *prepared = Some(Box::new(PreparedParagraph { outputs, parsed }));
                missing
            }
        }
    }
}

enum Dispatch {
    Unsubmitted(Work),
    Request(BatchSlot, String),
}

struct BatchQueue {
    pending: VecDeque<Work>,
    active: HashMap<usize, Work>,
    sentence: Option<(usize, usize)>,
    retry: Option<(BatchSlot, String)>,
    replies: ReplyOrder<Completed>,
    ordered: bool,
    in_flight: usize,
    window: usize,
    review_limit: usize,
}

impl BatchQueue {
    fn new(works: Vec<Work>, workers: usize, ordered: bool) -> Self {
        Self {
            pending: works.into(),
            active: HashMap::new(),
            sentence: None,
            retry: None,
            replies: ReplyOrder::new(),
            ordered,
            in_flight: 0,
            window: workers.saturating_mul(2),
            review_limit: if workers == 1 { 1 } else { workers.saturating_mul(16) },
        }
    }

    fn can_send(&self, tasks: usize) -> bool {
        self.retry.is_some() || (self.in_flight < self.window
            && tasks < self.window.saturating_mul(2)
            && self.replies.len() < self.review_limit)
    }

    fn dispatch(&mut self, slot: BatchSlot, prompt: String) -> Dispatch {
        self.in_flight += 1;
        if self.ordered {
            self.replies.expect(slot.item, &self.active[&slot.batch].jobs[0]);
        }
        Dispatch::Request(slot, prompt)
    }

    fn next(&mut self, roles: &str, lang: &str, glossaries: &[Glossary]) -> Option<Dispatch> {
        if let Some((slot, prompt)) = self.retry.take() {
            return Some(self.dispatch(slot, prompt));
        }
        let (batch, item, tokens, prompt) = if let Some((batch, item)) = self.sentence {
            let work = &self.active[&batch];
            let PassageFlow::Planned(plan) = &work.flow else { unreachable!() };
            let (row, tokens) = plan.independent_row(item, &work.jobs);
            let prompt = batch_prompt(
                std::slice::from_ref(&row), roles, lang, &row.input,
                work.title_context.as_ref(), work.local_title_context.as_ref(), glossaries,
            );
            self.sentence = plan.next_independent(item).map(|id| (batch, id));
            (batch, item, tokens, prompt)
        } else {
            let mut work = self.pending.pop_front()?;
            if work.input_count == 0 {
                return Some(Dispatch::Unsubmitted(work));
            }
            let batch = work.batch.id;
            let item = match &work.flow {
                PassageFlow::Separate(_) => 0,
                PassageFlow::Planned(plan) => {
                    let item = plan.review_index();
                    self.sentence = plan.next_independent(item).map(|id| (batch, id));
                    item
                }
            };
            let tokens = work.batch.token_count;
            let prompt = std::mem::take(&mut work.prompt);
            self.active.insert(batch, work);
            (batch, item, tokens, prompt)
        };
        Some(self.dispatch(BatchSlot { batch, item, tokens, allow_resend: true }, prompt))
    }

    fn retry(&mut self, work: Work, mut slot: BatchSlot, prompt: String) {
        if let PassageFlow::Planned(plan) = &work.flow {
            slot.item = plan.review_index();
            slot.tokens = plan.pending_tokens();
        }
        self.active.insert(slot.batch, work);
        self.retry = Some((BatchSlot { allow_resend: false, ..slot }, prompt));
    }

    fn receive(&mut self, completed: Completed, stopped: bool) -> Option<Completed> {
        let (index, job) = match &completed {
            Completed::Batch(slot, response) => {
                self.in_flight -= 1;
                if !self.ordered { return Some(completed); }
                let work = self.active.get_mut(&slot.batch).unwrap();
                if !stopped && self.replies.waiting_before(&work.jobs[0], slot.item) && work.independent_repair(slot, response) {
                    return Some(completed);
                }
                (slot.item, &work.jobs[0])
            }
            Completed::Done(repair, _) if self.ordered && repair.job.reading_text() => (0, &repair.job),
            _ => return Some(completed),
        };
        self.replies.receive(index, (job.page, job.paragraph), completed);
        None
    }
}

fn batch_prompt(
    rows: &[stage::RequestRow],
    roles: &str,
    lang: &str,
    matching_text: &str,
    title: Option<&(String, String)>,
    local_title: Option<&(String, String)>,
    glossaries: &[Glossary],
) -> String {
    stage::render_batch_prompt(
        roles, lang, &stage::batch_json(rows), matching_text,
        title.map(|(id, text)| (id.as_str(), text.as_str())),
        local_title.map(|(id, text)| (id.as_str(), text.as_str())),
        glossaries, rows.iter().any(|item| is_list_item(item.layout_label.as_deref())),
    )
}

#[derive(Clone, Copy)]
struct Tracker {
    kind: stage::GroupKind,
    group: usize,
    index: usize,
}

impl Tracker {
    fn slot(self, tracking: &mut stage::DocumentTracking) -> &mut ordinary_stage::ParagraphTracking {
        let groups = match self.kind {
            stage::GroupKind::Page => &mut tracking.page,
            stage::GroupKind::CrossPage => &mut tracking.cross_page,
            stage::GroupKind::CrossColumn => &mut tracking.cross_column,
        };
        &mut groups[self.group].paragraph[self.index]
    }
}

struct Repair {
    job: ordinary::Job,
    input: ordinary_stage::TranslateInput,
    tracker: Tracker,
    batch: usize,
    pos: usize,
    previous: AppliedJob,
    conflict: Option<title::Conflict>,
    request: MathRequest,
}

// Retain the original cache key. Never commit an invalid reply, even when a
// successful single request made the rendered PDF look complete.
struct PendingBatch {
    response: BodyResponse,
    outputs: Vec<Option<String>>,
}

impl PendingBatch {
    fn finish(mut self, translator: &Py<PyAny>) -> PyResult<()> {
        let rows = self.outputs.into_iter().enumerate().map(|(id, output)| {
            serde_json::json!({"id": id, "output": output.expect("all outputs accepted")})
        }).collect::<Vec<_>>();
        self.response.raw = Some(serde_json::to_string(&rows).map_err(py_error)?);
        Python::attach(|py| self.response.commit(translator.bind(py)))
    }
}

enum Completed {
    Batch(BatchSlot, BodyResponse),
    Done(Repair, BodyResponse),
    Authors(Vec<String>),
    Stopped,
}

#[cfg(test)]
mod dispatch_tests {
    use super::*;
    use ordinary::tests::reading_job;

    #[test]
    fn fixed_panel_caption_requires_adjacent_math_in_the_same_figure() {
        use babeldoc_ir::{DebugId, FormulaId, LayoutId, ParagraphId, ParagraphLayoutRole, ParagraphOcrState,
            ParagraphOrigin, RenderScope, StylesAndFormulasParagraph, StylesAndFormulasParagraphContent::Formula, XobjId};
        let paragraph = |layout, label: &str, text: &str, scope, count| StylesAndFormulasParagraph::new(
            vec![], ParagraphId(layout), ParagraphOrigin::DocumentText {
                debug_id: DebugId(layout.to_string()), layout_id: LayoutId(layout),
                layout_role: ParagraphLayoutRole::OtherText { label: label.into() }, raw_layout_label: label.into(),
            }, None, None, (0..count).map(|id| Formula { id: FormulaId(id) }).collect(),
            scope, Some(text.into()), false, false, None, ParagraphOcrState::VisibleVector, None, None,
        );
        let main = RenderScope::PageMainStream;
        let lead = "Measured response at";
        let panels = "(a) (cid:0) (cid:0) and x, (b)(cid:0)(cid:1).";
        for (text, tail, layout, role, scope, count, expected) in [
            (lead, panels, 2, "source_note", main.clone(), 2, true),
            ("Seasonal estimates of salinity grouped according to", "(k)(cid:6)(cid:42),\n(l)(cid:12)(cid:8)",
                2, "source_note", main.clone(), 2, true),
            ("Response is stable.", panels, 2, "source_note", main.clone(), 2, false),
            ("The axes show a complete cycle.”", panels, 2, "source_note", main.clone(), 2, false),
            (lead, "(a) (cid:1)(cid:2) and x.", 2, "source_note", main.clone(), 2, false),
            (lead, "(a) measured and (b) calculated.", 2, "source_note", main.clone(), 2, false),
            (lead, panels, 2, "page_footnote", main.clone(), 2, false),
            (lead, panels, 2, "caption_prose", main.clone(), 2, false),
            (lead, panels, 3, "source_note", main.clone(), 2, false),
            (lead, panels, 2, "source_note", RenderScope::FormXobject { xobj_id: XobjId(1) }, 2, false),
            (lead, panels, 2, "source_note", main.clone(), 0, false),
            (lead, "(a)(cid:0)(cid:1), (c)(cid:2)(cid:3)", 2, "source_note", main.clone(), 2, false),
            (lead, "(a)(cid:0)(cid:1), (b) plain, (b)(cid:2)(cid:3)", 2, "source_note", main.clone(), 2, false),
            (lead, "(a)(cid:0)(cid:1) f(b)(cid:2)(cid:3)", 2, "source_note", main.clone(), 2, false),
            (lead, "(a)(cid:0)(cid:1), (b)(cid:2) only", 2, "source_note", main.clone(), 2, false),
        ] {
            let head = paragraph(2, "caption_prose", text, main.clone(), 0);
            let next = paragraph(layout, role, tail, scope, count);
            let mut job = reading_job(0, "caption_prose", text);
            job.paragraph = 0;
            assert_eq!(caption_with_fixed_panels(&job, &[head, next]), expected, "{text} {tail} {role}");
        }
        let scope = RenderScope::FormXobject { xobj_id: XobjId(4) };
        let text = "Light transmission varies across";
        let head = paragraph(5, "caption_prose", text, scope.clone(), 0);
        let note = paragraph(5, "source_note", "(P)(cid:6)(cid:18), (Q) (cid:1) (cid:5)", scope, 2);
        let mut job = reading_job(0, "caption_prose", text);
        job.paragraph = 0;
        assert!(caption_with_fixed_panels(&job, &[head, note]));
        for label in ["footnote_text", "figure_caption"] {
            let mut job = reading_job(0, label, lead);
            job.paragraph = 0;
            let head = paragraph(2, label, lead, main.clone(), 0);
            let next = paragraph(2, "source_note", panels, main.clone(), 2);
            assert!(!caption_with_fixed_panels(&job, &[head, next]));
        }
    }

    pub(super) fn work(texts: &[&str]) -> Work {
        let jobs = texts.iter().enumerate().map(|(page, text)| reading_job(page, "plain text", text))
            .collect::<Vec<_>>();
        let joined = jobs.len() > 1;
        let plan = passage::PassageBatch::plan(&jobs, &vec![(false, false); jobs.len()], joined, 1, true).unwrap();
        let title = ("first".into(), "Optical measurements".into());
        let local = ("local".into(), "Experiment details".into());
        let prompt = batch_prompt(&plan.rows(&jobs), "role", "zh", &texts.join(" "), Some(&title), Some(&local), &[]);
        Work {
            batch: stage::BatchPlan {
                joined, id: 5, token_count: plan.pending_tokens(),
                kind: if joined { stage::GroupKind::CrossPage } else { stage::GroupKind::Page },
                paragraphs: jobs.iter().map(|job| stage::ParagraphId { page: job.page, index: job.paragraph }).collect(),
            },
            jobs, prompt, title_context: Some(title), local_title_context: Some(local),
            input_count: 1, tracker_group: 0, skipped_count: 0, flow: PassageFlow::Planned(plan),
        }
    }

    pub(super) fn request(queue: &mut BatchQueue) -> Completed {
        let Some(Dispatch::Request(slot, prompt)) = queue.next("role", "zh", &[]) else { panic!() };
        let rows: Vec<serde_json::Value> = serde_json::from_str(prompt.rsplit_once("## Here is the input:").unwrap().1).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["id"], 0);
        assert!(prompt.contains("Optical measurements") && prompt.contains("Experiment details"));
        Completed::Batch(slot, BodyResponse {
            request: BodyRequest { kind: "batch", text: prompt },
            raw: Some(rows[0]["input"].as_str().unwrap().to_owned()), hit: false, can_resend: false,
        })
    }

    fn marked_reply(output: &str) -> (BatchQueue, Completed) {
        let marker = ordinary_stage::inline_placeholder("", 1690, 0, "Qian Wang", "Qian Wang");
        let source = format!("{} received the degree.", marker.token);
        let mut job = reading_job(1, "plain text", &source);
        let row = stage::RequestRow { input: source.clone(), layout_label: job.layout_label.clone(), math_context: None };
        let prompt = batch_prompt(&[row], "role", "zh", &source, None, None, &[]);
        job.input = Some(ordinary_stage::prepare_translated_text(
            &[source], vec![ordinary_stage::InputPlaceholder::Formula(marker)], vec![],
        ));
        let later = Work {
            batch: stage::BatchPlan {
                joined: false, id: 5, token_count: job.token_count, kind: stage::GroupKind::Page,
                paragraphs: vec![stage::ParagraphId { page: job.page, index: job.paragraph }],
            },
            jobs: vec![job], prompt, title_context: None, local_title_context: None,
            input_count: 1, tracker_group: 1, skipped_count: 0, flow: PassageFlow::Separate(None),
        };
        let mut queue = BatchQueue::new(vec![later], 4, true);
        let earlier = reading_job(0, "plain text", "The camera remains stable.");
        queue.replies.expect(0, &earlier);
        let Some(Dispatch::Request(slot, prompt)) = queue.next("role", "zh", &[]) else { panic!() };
        let response = BodyResponse {
            request: BodyRequest { kind: "batch", text: prompt },
            raw: Some(serde_json::json!([{"id": 0, "output": output}]).to_string()),
            hit: false, can_resend: false,
        };
        (queue, Completed::Batch(slot, response))
    }

    fn split_reply(selection_edge: bool, output: &str) -> (BatchQueue, Completed) {
        let first = ordinary_stage::inline_placeholder("", 11, 0, "23 cm", "23 cm");
        let second = ordinary_stage::inline_placeholder("", 42, 1, "65 K", "65 K");
        let text = format!("The rod measured {}. We cooled the cell to {}.", first.token, second.token);
        let mut later = work(&[&text]);
        let job = &mut later.jobs[0];
        job.page = 1;
        job.input = Some(ordinary_stage::prepare_translated_text(
            &[text.clone()], vec![ordinary_stage::InputPlaceholder::Formula(first),
                ordinary_stage::InputPlaceholder::Formula(second)], vec![],
        ));
        let plan = passage::PassageBatch::plan(&later.jobs, &[(selection_edge, false)], false, 1, true).unwrap();
        assert_eq!(plan.review_index(), usize::from(selection_edge));
        later.prompt = batch_prompt(&plan.rows(&later.jobs), "role", "zh", &text, None, None, &[]);
        later.flow = PassageFlow::Planned(plan);
        let mut queue = BatchQueue::new(vec![later], 4, true);
        let earlier = reading_job(0, "plain text", "The coil is dry.");
        queue.replies.expect(0, &earlier);
        let Some(Dispatch::Request(slot, prompt)) = queue.next("role", "zh", &[]) else { panic!() };
        let response = BodyResponse {
            request: BodyRequest { kind: "batch", text: prompt },
            raw: Some(serde_json::json!([{"id": 0, "output": output}]).to_string()),
            hit: false, can_resend: false,
        };
        (queue, Completed::Batch(slot, response))
    }

    #[test]
    fn omitted_selection_edge_does_not_hide_a_missing_marker_in_the_current_sentence() {
        let (mut queue, reply) = split_reply(true, "冷却了电池。");
        assert!(matches!(queue.receive(reply, false), Some(Completed::Batch(_, _))));
        let (mut queue, reply) = split_reply(true, r#"电池被冷却至<f id="42">65 K</f>。"#);
        assert!(queue.receive(reply, false).is_none());
    }

    #[test]
    fn foreign_marker_is_not_a_missing_marker_in_the_current_sentence() {
        let (mut queue, reply) = split_reply(false, r#"该杆长度为<f id="42">65 K</f>。"#);
        assert!(queue.receive(reply, false).is_none());
    }

    #[test]
    fn missing_inline_can_start_its_one_repair_before_an_unrelated_reply() {
        let (mut queue, completed) = marked_reply("获得了学位。");
        let Some(Completed::Batch(slot, response)) = queue.receive(completed, false) else {
            panic!("Missing inline object remained behind an unrelated page");
        };
        let work = queue.active.remove(&slot.batch).unwrap();
        queue.retry(work, slot, response.request.text);
        let Some(Dispatch::Request(slot, prompt)) = queue.next("role", "zh", &[]) else { panic!() };
        assert!(!slot.allow_resend);
        let reply = BodyResponse {
            request: BodyRequest { kind: "batch", text: prompt },
            raw: Some("[]".into()), hit: false, can_resend: false,
        };
        assert!(queue.receive(Completed::Batch(slot, reply), false).is_none());
        assert!(queue.replies.next(false).is_none());
        assert_eq!(queue.replies.len(), 2);
        let earlier = reading_job(0, "plain text", "The camera remains stable.");
        queue.replies.receive(0, (earlier.page, earlier.paragraph), Completed::Stopped);
        assert!(matches!(queue.replies.next(false), Some(Completed::Stopped)));
        assert!(matches!(queue.replies.next(false), Some(Completed::Batch(_, _))));
        assert_eq!(queue.replies.len(), 0);
    }

    #[test]
    fn changed_name_is_independent_but_equivalent_spacing_keeps_its_review_position() {
        let (mut queue, changed) = marked_reply(r#"<f id="1690">王倩</f>获得了学位。"#);
        assert!(matches!(queue.receive(changed, false), Some(Completed::Batch(_, _))));
        for name in ["Qian Wang", "Qian   Wang"] {
            let (mut queue, reply) = marked_reply(&format!(r#"<f id="1690">{name}</f>获得了学位。"#));
            assert!(queue.receive(reply, false).is_none());
            assert!(queue.replies.next(false).is_none());
        }
    }

    #[test]
    fn stopped_cached_and_joined_replies_keep_their_review_positions() {
        let (mut queue, completed) = marked_reply("获得了学位。");
        queue.active.get_mut(&5).unwrap().batch.joined = true;
        assert!(queue.receive(completed, false).is_none());
        assert!(queue.replies.next(false).is_none());
        let (mut queue, completed) = marked_reply("获得了学位。");
        assert!(queue.receive(completed, true).is_none());
        assert!(queue.replies.next(false).is_none());
        let (mut queue, Completed::Batch(slot, mut response)) = marked_reply("获得了学位。") else { panic!() };
        response.hit = true;
        assert!(queue.receive(Completed::Batch(slot, response), false).is_none());
        assert!(queue.replies.next(false).is_none());
    }

    #[test]
    fn reading_parallel_six_workers_refill_before_slow_head_and_bound_buffered_replies() {
        let text = (0..120).map(|n| format!("The sensor records sample {n}.")).collect::<Vec<_>>().join(" ");
        let mut queue = BatchQueue::new(vec![work(&[&text])], 6, true);
        let mut sent = Vec::new();
        while queue.can_send(sent.len()) {
            sent.push(request(&mut queue));
        }
        assert_eq!(sent.len(), 12);
        let first = sent.remove(0);
        for completed in sent.into_iter().rev() {
            assert!(queue.receive(completed, false).is_none());
        }
        assert_eq!(queue.in_flight, 1);
        while queue.can_send(1) {
            let completed = request(&mut queue);
            assert!(queue.receive(completed, false).is_none());
        }
        assert_eq!(queue.replies.len(), 96);
        assert!(queue.replies.next(false).is_none());
        assert!(queue.receive(first, false).is_none());
        for index in 0..96 {
            let Some(Completed::Batch(slot, response)) = queue.replies.next(false) else { panic!() };
            assert_eq!(slot.item, index);
            assert_eq!(response.raw.unwrap(), format!("The sensor records sample {index}."));
        }
        assert!(queue.can_send(0));
        let Completed::Batch(slot, _) = request(&mut queue) else { panic!() };
        assert_eq!(slot.item, 96);
    }

    #[test]
    fn reading_parallel_cross_page_retry_reuses_one_position_and_preserves_following_prompt() {
        let mut queue = BatchQueue::new(vec![work(&[
            "We collect samples. The result depends on", "the applied pressure. The experiment continues.",
        ])], 6, true);
        let mut sent = (0..3).map(|_| request(&mut queue)).collect::<Vec<_>>();
        assert!(queue.next("role", "zh", &[]).is_none());
        while let Some(completed) = sent.pop() {
            assert!(queue.receive(completed, false).is_none());
        }
        let Some(Completed::Batch(first, _)) = queue.replies.next(false) else { panic!() };
        let work = queue.active.get_mut(&first.batch).unwrap();
        let PassageFlow::Planned(plan) = &mut work.flow else { panic!() };
        plan.advance_item();
        let Some(Completed::Batch(middle, reply)) = queue.replies.next(false) else { panic!() };
        assert_eq!(middle.item, plan.review_index());
        assert_eq!(middle.tokens, plan.pending_tokens());
        assert!(reply.request.text.contains("cross_page_sentence"));
        assert_eq!(reply.raw.as_deref(), Some("The result depends on the applied pressure."));
        let original = reply.request.text;
        let work = queue.active.remove(&middle.batch).unwrap();
        queue.retry(work, middle, original.clone());
        let resend = request(&mut queue);
        assert!(queue.replies.next(false).is_none());
        assert!(queue.receive(resend, false).is_none());
        let Some(Completed::Batch(retry, reply)) = queue.replies.next(false) else { panic!() };
        assert_eq!((retry.item, retry.allow_resend, reply.request.text), (1, false, original));
        let Some(Completed::Batch(last, reply)) = queue.replies.next(false) else { panic!() };
        assert_eq!(last.item, 2);
        assert_eq!(reply.raw.as_deref(), Some("The experiment continues."));
        assert_eq!(queue.in_flight, 0);
    }

    #[test]
    fn reading_late_repair_uses_the_pending_sentence_instead_of_the_tail_slot() {
        let mut queue = BatchQueue::new(vec![work(&[
            "We collect the samples and measure", "the total pressure. The cell is dry.",
        ])], 6, true);
        let first = request(&mut queue);
        let tail = request(&mut queue);
        assert!(queue.receive(tail, false).is_none());
        assert!(queue.receive(first, false).is_none());
        let Some(Completed::Batch(crossing, original)) = queue.replies.next(false) else { panic!() };
        let Some(Completed::Batch(last, _)) = queue.replies.next(false) else { panic!() };
        let work = queue.active.remove(&last.batch).unwrap();
        queue.retry(work, last, original.request.text);
        let Completed::Batch(retry, response) = request(&mut queue) else { panic!() };
        assert_eq!((retry.item, retry.tokens, retry.allow_resend), (crossing.item, crossing.tokens, false));
        assert!(response.request.text.contains("cross_page_sentence"));
    }

    #[test]
    fn reading_parallel_one_worker_retries_before_the_next_sentence() {
        let mut queue = BatchQueue::new(vec![work(&["We collect samples. The experiment continues."])], 1, true);
        let first = request(&mut queue);
        assert!(!queue.can_send(1));
        assert!(queue.receive(first, false).is_none());
        assert!(!queue.can_send(0));
        let Some(Completed::Batch(slot, reply)) = queue.replies.next(false) else { panic!() };
        let work = queue.active.remove(&slot.batch).unwrap();
        queue.retry(work, slot, reply.request.text);
        let retry = request(&mut queue);
        assert!(queue.receive(retry, false).is_none());
        let Some(Completed::Batch(slot, _)) = queue.replies.next(false) else { panic!() };
        assert_eq!((slot.item, slot.allow_resend), (0, false));
        let PassageFlow::Planned(plan) = &mut queue.active.get_mut(&slot.batch).unwrap().flow else { panic!() };
        plan.advance_item();
        let Completed::Batch(last, _) = request(&mut queue) else { panic!() };
        assert_eq!((last.item, last.allow_resend), (1, true));
    }
}

fn py_error(error: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(error.to_string())
}

type ParagraphMap = HashMap<(usize, usize), AppliedParagraph>;

enum BatchFailure {
    RequestRejected,
    Reply(OutputError),
    MissingGlossaryTerm(GlossaryEntry),
    Measurement {
        page: usize,
        paragraph: usize,
        fragment: usize,
        difference: ordinary_stage::MeasurementDifference,
    },
    ForeignMarker,
    Pagination(PaginationError),
}

impl BatchFailure {
    fn code(&self) -> &'static str {
        match self {
            Self::RequestRejected => "http_400",
            Self::Reply(issue) => issue.code(),
            Self::MissingGlossaryTerm(_) => "missing_glossary_term",
            Self::Measurement { .. } => OutputError::MeasurementMismatch.code(),
            Self::ForeignMarker => "foreign_marker",
            Self::Pagination(issue) => issue.code(),
        }
    }

    fn record(self, selected: &mut Option<Self>) {
        match (&*selected, &self) {
            (None, _)
            | (Some(Self::Reply(_)), Self::Measurement { .. })
            | (Some(Self::Reply(OutputError::Unchanged { .. })), Self::Reply(_)) => *selected = Some(self),
            _ => {}
        }
    }

    fn allow_repair(&self, job: &ordinary::Job, input: &ordinary_stage::TranslateInput, retry_unchanged: bool) -> bool {
        match self {
            Self::Reply(OutputError::Unchanged { has_words }) => retry_unchanged
                && !contains_han(&input.text) && (job.is_reference() || *has_words),
            _ => true,
        }
    }

    fn location(failure: Option<&Self>, job: &ordinary::Job, page_number: impl Fn(usize) -> u64) -> String {
        match failure {
            Some(Self::Measurement { page, paragraph, fragment, difference }) => {
                format!("page={} paragraph={} fragment={fragment} {difference}", page_number(*page), paragraph + 1)
            }
            _ => format!("page={} paragraph={}", page_number(job.page), job.paragraph + 1),
        }
    }

    fn repair_instruction(&self) -> Option<String> {
        match self {
            Self::Reply(OutputError::InvalidReference) => Some("Translate only this entry's title. Keep its own subject and the direction of the action. Do not borrow wording from other entries. Keep the original fields and values.".into()),
            Self::Reply(OutputError::UntranslatedProse) => Some("Translate all prose in the supplied sentence. Do not repeat its English wording in the translation.".into()),
            Self::Reply(OutputError::IncompleteRelation) => Some("Translate the complete sentence, including its main conclusion, the scope of negation, both sides of comparisons, and any conditions or exceptions. Keep the original direction of every relationship.".into()),
            Self::Reply(OutputError::MissingMember) => Some("Preserve each defined abbreviation alongside its full form and include all members of the enumeration. Keep the supplied terminology.".into()),
            Self::Reply(OutputError::RepeatedTranslation) => Some("Translate this source independently. Preserve its distinct subject and meaning without copying a neighboring translation.".into()),
            Self::Reply(OutputError::RepetitiveOutput) => Some("Translate the source once. Do not generate repeated sequences absent from the source.".into()),
            Self::Reply(OutputError::MissingFormula) => Some("The previous reply omitted a protected value. Copy each complete protected span from this item exactly once, preserving its ID and contents. Keep every occurrence even when values match.".into()),
            Self::Reply(OutputError::DuplicateMarker | OutputError::InvalidStyle) => Some("The previous reply repeated or damaged a marker. Use each source ID exactly once. Keep each styled phrase in one complete pair of tags. Leave unstyled text outside those tags.".into()),
            Self::Reply(OutputError::DuplicateInlineValue) => Some("The previous reply repeated a protected value outside its tags. Use only the complete protected span for that occurrence.".into()),
            Self::Measurement { fragment, difference, .. } => Some(format!("{MEASUREMENT_REPAIR}\nPhysical fragment {fragment}: {difference}. Restore missing literals, omit extra ones. A dash means none. Do not copy this diagnostic.")),
            Self::MissingGlossaryTerm(entry) => Some(format!("Translate the full clause containing \"{}\". Use the complete term \"{}\" exactly as given. Keep any associated quantity with it.", entry.source, entry.target)),
            _ => None,
        }
    }

    fn render_repair_prompt(
        &self,
        roles: &str,
        lang: &str,
        glossary: &str,
        mut context: String,
        source: &str,
    ) -> String {
        if !matches!(self, Self::Reply(OutputError::Unassigned)) {
            context.push_str("\nPreserve every marker exactly once, including tags around spaces or punctuation and all bibliography fields. Keep quantities and units intact. Translate written-out counts as words.\n");
        }
        if let Some(instruction) = self.repair_instruction() {
            context.push_str(&instruction);
            context.push('\n');
        }
        // The source already contains each protected value. Do not list missing spans again.
        ordinary_stage::render_prompt(roles, lang, glossary, &context, source)
    }
}

#[test]
fn formula_repair_sends_each_protected_occurrence_only_in_the_source() {
    let source = r#"Compare <f id="41">RI₂</f> with <f id="87">RI₂</f>."#;
    for error in [OutputError::MissingFormula, OutputError::DuplicateMarker, OutputError::DuplicateInlineValue] {
        let prompt = BatchFailure::Reply(error).render_repair_prompt("", "zh", "", String::new(), source);
        let (instructions, input) = prompt.rsplit_once("Now translate the following text:\n\n").unwrap();
        assert_eq!(input, source);
        assert!(!instructions.contains("RI₂"));
        assert!(!instructions.contains("{id:"));
        assert!(instructions.contains("exactly once"));
    }
}

impl BodyResponse {
    fn batch_outputs(&self, count: usize) -> Vec<Option<String>> {
        match &self.raw {
            Some(reply) => stage::interpret_response(reply.trim(), count),
            None => vec![None; count],
        }
    }

    fn checked_reply<'a>(
        &self,
        read_only: &ReadOnlyMath,
        input: &ordinary_stage::TranslateInput,
        text: Option<&'a str>,
    ) -> Result<&'a str, BatchFailure> {
        let output = match &self.raw {
            None => return Err(BatchFailure::RequestRejected),
            Some(_) => text.ok_or(BatchFailure::Reply(OutputError::Unassigned))?,
        };
        read_only.check(input, output).map_err(BatchFailure::Reply)?;
        Ok(output)
    }

    fn tracking(&self) -> ordinary_stage::LlmTracking {
        ordinary_stage::LlmTracking {
            input: self.request.text.clone(),
            output: self.raw.clone().unwrap_or_default(),
            ..Default::default()
        }
    }
}

struct TermCheck<'terms> {
    glossaries: &'terms [Glossary],
    auto_name: &'terms str,
    review: Option<ReadingReview>,
}

impl TermCheck<'_> {
    fn prose_issue(&self, job: &ordinary::Job, input: &ordinary_stage::TranslateInput, output: &str) -> Option<OutputError> {
        if !job.reading_text() { return None; }
        self.review.as_ref()?.issue(job, input, output, self.glossaries)
    }

    fn applies_to(&self, job: &ordinary::Job) -> bool {
        let use_automatic = stage::is_caption(job.layout_label.as_deref()) || job.tracker_unicode.contains(['(', '（']);
        !job.is_reference() && self.glossaries.iter().any(|glossary| use_automatic || glossary.name != self.auto_name)
    }

    fn missing(&self, job: &ordinary::Job, input: &ordinary_stage::TranslateInput, output: &str) -> Option<&GlossaryEntry> {
        if !self.applies_to(job) {
            return None;
        }
        let caption = stage::is_caption(job.layout_label.as_deref());
        let source = input.unmarked_text(&input.text);
        let translated = input.unmarked_text(output);
        missing_term(self.glossaries, self.auto_name, &source, &translated, caption.then_some(&job.tracker_unicode))
    }

}

struct AppliedJob {
    parts: Vec<((usize, usize), AppliedParagraph)>,
    error: Option<BatchFailure>,
    corrected: Option<String>,
}

impl AppliedJob {
    fn keep_accepted_parts(&mut self, previous: Self) {
        for ((key, value), (old_key, old)) in self.parts.iter_mut().zip(previous.parts) {
            if *key == old_key && matches!(value, AppliedParagraph::Passthrough(_)) {
                *value = old;
            }
        }
    }

    fn parse(
        job: &ordinary::Job,
        input: &ordinary_stage::TranslateInput,
        reply: Result<&str, BatchFailure>,
        document: &StylesAndFormulasIrDocument,
        slot: &mut ordinary_stage::ParagraphTracking,
        terms: Option<&TermCheck<'_>>,
    ) -> PyResult<Self> {
        Self::apply(job, input, reply, None, document, slot, terms)
    }

    fn apply(
        job: &ordinary::Job,
        input: &ordinary_stage::TranslateInput,
        reply: Result<&str, BatchFailure>,
        mut parsed: Option<ParsedOutput<'static>>,
        document: &StylesAndFormulasIrDocument,
        slot: &mut ordinary_stage::ParagraphTracking,
        terms: Option<&TermCheck<'_>>,
    ) -> PyResult<Self> {
        let mut parts = Vec::new();
        let (output, mut error) = match reply {
            Ok(text) => (Some(text), None),
            Err(failure) => (None, Some(failure)),
        };
        let mut corrected = None;
        for (page, paragraph, input, text) in ordinary::expanded_job_output(job, input, output) {
            if output.is_none() {
                parts.push(((page, paragraph), AppliedParagraph::Passthrough(PassthroughReason::NoTranslatedText)));
                continue;
            }
            let src = &document.pages()[page].paragraphs()[paragraph];
            let (mut applied, failure) = match parsed.take() {
                Some(parsed) => apply_parsed_output(src, input, parsed, TranslationPath::LlmOnly, slot)?,
                None => apply_output(src, input, text.as_deref(), TranslationPath::LlmOnly, slot)?,
            };
            if let AppliedParagraph::Translated { text: accepted, .. } = &applied {
                if !job.is_reference() && text.as_deref() != Some(accepted) {
                    corrected = Some(accepted.clone());
                }
                if let Some(issue) = terms.and_then(|t| t.prose_issue(job, input, accepted)) {
                    error = Some(BatchFailure::Reply(issue));
                    applied = AppliedParagraph::Passthrough(PassthroughReason::NoTranslatedText);
                    slot.output = None;
                } else if let Some(entry) = terms.and_then(|terms| terms.missing(job, input, accepted)) {
                    error = Some(BatchFailure::MissingGlossaryTerm(entry.clone()));
                    applied = AppliedParagraph::Passthrough(PassthroughReason::NoTranslatedText);
                    slot.output = None;
                }
            }
            if let Some((issue, difference)) = failure {
                let cause = match difference {
                    Some(difference) => BatchFailure::Measurement {
                        page, paragraph, fragment: parts.len() + 1, difference,
                    },
                    None => BatchFailure::Reply(issue),
                };
                cause.record(&mut error);
            }
            parts.push(((page, paragraph), applied));
        }
        if output.is_some_and(|s| s.trim().is_empty()) {
            error = Some(BatchFailure::Reply(OutputError::Empty));
        }
        if let Some(issue) = &error
            && let Some(last) = slot.llm_translate_trackers.last_mut()
        {
            last.has_error = true;
            last.error_message = issue.code().to_owned();
            last.placeholder_full_match = matches!(issue, BatchFailure::MissingGlossaryTerm(_) | BatchFailure::Reply(OutputError::Unchanged { .. } | OutputError::NoTranslatedText));
        }
        Ok(Self { parts, error, corrected })
    }

    fn publish(
        self,
        document: &StylesAndFormulasIrDocument,
        applied: &mut ParagraphMap,
        drafts: Option<&crate::production_stages::DraftSender>,
    ) -> PyResult<()> {
        for ((page, paragraph), value) in self.parts {
            let src = &document.pages()[page].paragraphs()[paragraph];
            value.send_draft(drafts, page, paragraph, src)?;
            applied.insert((page, paragraph), value);
        }
        Ok(())
    }
}

fn contains_han(text: &str) -> bool {
    text.chars().any(|c| matches!(c, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{20000}'..='\u{323af}'))
}

fn pages_and_jobs(
    document: &StylesAndFormulasIrDocument,
    root: &SharedContextRoot,
    translator: &Bound<'_, PyAny>,
    patterns: &ordinary_stage::PlaceholderPatterns,
    allow_rich: bool,
    min_text_length: usize,
    translate_references: bool,
    preserve_cover_authors: bool,
) -> PyResult<(
    Vec<Vec<stage::ParagraphFacts>>,
    Vec<ordinary::Job>,
    Vec<usize>,
)> {
    let mut regex = RegexService {
        service: translator.clone(),
    };
    let math = root.math_index(document);
    let page_offset = root.page_offset();
    let (jobs, page_lengths, _) = ordinary::collect(
        document,
        root,
        &math,
        translator,
        &mut regex,
        patterns,
        allow_rich,
        min_text_length,
        true,
        translate_references,
        preserve_cover_authors,
    )?;
    let mut pages = page_lengths
        .iter()
        .map(|length| vec![None; *length])
        .collect::<Vec<Vec<Option<stage::ParagraphFacts>>>>();
    for job in &jobs {
        let page = &document.pages()[job.page];
        let paragraph = &page.paragraphs()[job.paragraph];
        let absolute_page = page_offset + page.page_number().0 as usize;
        let (font_size, has_superscript) = if job.page == 0 {
            stage::byline_typography(paragraph.content(), page.styles())
        } else {
            (None, false)
        };
        pages[job.page][job.paragraph] = Some(stage::ParagraphFacts {
            debug_id: job.debug_id.clone(),
            unicode: job.unicode_present.then(|| job.text.clone()),
            layout_label: job.layout_label.clone(),
            algorithm_row: job.algorithm_row,
            cid: job.cid,
            pure_numeric: job.pure_numeric,
            placeholder_only: job.placeholder_only || !job.eligible,
            non_prose: math.is_publication_notice(absolute_page, job.paragraph)
                || !job.unicode_present && stage::is_body(job.layout_label.as_deref())
                    && (stage::non_prose_source(paragraph, math.is_display_part(absolute_page, job.paragraph))
                        || caption_heading(&job.text)),
            invisible_metadata: job.invisible_metadata,
            box_x: paragraph.bounding_box().as_ref().map(|bounds| bounds.x),
            box_y2: job.box_y2,
            title: job.title_paragraph,
            font_size,
            has_superscript,
            math_tokens: context_tokens(job.math_context.as_ref()),
            source_page: Some(page.page_number().0 as usize),
            display_above: job.displays.0,
            display_below: job.displays.1,
            unselected_page_before: false,
            unselected_page_after: false,
        });
    }
    let facts = pages
        .into_iter()
        .map(|page| {
            page.into_iter()
                .map(|value| value.unwrap_or_default())
                .collect()
        })
        .collect();
    Ok((facts, jobs, page_lengths))
}

fn author_args(
    py: Python<'_>,
    group: &Byline,
    lang: &str,
    glossaries: &[Glossary],
    auto_name: &str,
) -> PyResult<(Py<PyTuple>, HashSet<String>)> {
    let names = group
        .rows
        .iter()
        .flat_map(|(_, row)| row.iter().map(|name| name.source.clone()))
        .collect::<Vec<_>>();
    let mut manual = HashMap::new();
    let mut hints = HashMap::new();
    for name in &names {
        let key = normalize_source(name);
        for glossary in glossaries {
            for (source, target) in glossary.active_entries_for_text(name) {
                if normalize_source(&source) != key {
                    continue;
                }
                if glossary.name == auto_name {
                    if normalize_source(&target) != key {
                        hints.insert(name.clone(), target);
                    }
                } else {
                    manual.entry(name.clone()).or_insert(target);
                }
            }
        }
    }
    let keep_original = manual
        .iter()
        .filter(|(source, target)| source == target)
        .map(|(source, _)| source.clone())
        .collect();
    let args = (names, &group.title, &group.affiliation, lang, manual, hints)
        .into_pyobject(py)?
        .unbind();
    Ok((args, keep_original))
}

async fn translate_byline(
    pool: &TranslatorPoolPair,
    expected: usize,
    args: Py<PyTuple>,
    flag: &CancelFlag,
) -> PyResult<Vec<String>> {
    flag.checkpoint()?;
    let response = pool
        .request(
            "translate_author_names",
            "author-names",
            args,
            None,
            0,
            || !flag.is_cancelled(),
        )
        .await;
    flag.checkpoint()?;
    let names = match response {
        Ok(Some(value)) => {
            Python::attach(|py| value.extract::<Vec<String>>(py)).unwrap_or_default()
        }
        Err(callbacks::CallbackError::Python(error)) => {
            // Cancellation, KeyboardInterrupt and other control-flow exceptions must propagate.
            if !Python::attach(|py| error.is_instance_of::<pyo3::exceptions::PyException>(py)) {
                return Err(error);
            }
            Vec::new()
        }
        _ => Vec::new(),
    };
    Ok(if names.len() == expected {
        names
    } else {
        Vec::new()
    })
}

fn caption_with_fixed_panels(job: &ordinary::Job, paragraphs: &[babeldoc_ir::StylesAndFormulasParagraph]) -> bool {
    use babeldoc_ir::{ParagraphOrigin::DocumentText, StylesAndFormulasParagraphContent::Formula};
    use babeldoc_pipeline_stages::translation::paragraph_helpers::is_cid_text;

    if job.layout_label.as_deref() != Some("caption_prose") {
        return false;
    }
    let head = &paragraphs[job.paragraph];
    let Some(tail) = paragraphs.get(job.paragraph + 1) else { return false };
    let (DocumentText { layout_id, .. }, DocumentText { layout_id: next, raw_layout_label, .. }) =
        (head.origin(), tail.origin()) else { return false };
    if layout_id != next || head.scope() != tail.scope() || raw_layout_label != "source_note" {
        return false;
    }
    let Some((lead, suffix)) = head.unicode().as_deref().zip(tail.unicode().as_deref()) else {
        return false;
    };
    if !lead.trim_end().ends_with(char::is_alphabetic) {
        return false;
    }
    let panels = suffix.trim_start();
    let mut markers = panels.match_indices('(').filter_map(|(offset, _)| {
        let [_, letter, b')', ..] = panels.as_bytes()[offset..] else { return None };
        (letter.is_ascii_alphabetic() && (offset == 0 || panels[..offset].ends_with(char::is_whitespace)))
            .then_some((offset, letter.to_ascii_lowercase()))
    });
    let (Some((0, first)), Some((second_at, second))) = (markers.next(), markers.next()) else {
        return false;
    };
    let starts_with_cids = |offset| {
        let mut values = panels[offset + 3..].split_inclusive(')');
        (0..2).all(|_| values.next().is_some_and(|s| is_cid_text(s.trim_start())))
    };
    second == first + 1 && starts_with_cids(0) && starts_with_cids(second_at)
        && tail.content().iter().filter(|part| matches!(part, Formula { .. })).nth(1).is_some()
}

/// Run a complete LLM-only stage on `StylesAndFormulasIrDocument -> TranslationIrDocument`.
#[allow(clippy::too_many_arguments)]
pub fn process(
    py: Python<'_>,
    mut document: StylesAndFormulasIrDocument,
    config: &Bound<'_, PyAny>,
    shared_context: &Bound<'_, PyAny>,
    mapper: &FontMapperHandle,
    dispatcher_a: Py<PyAny>,
    dispatcher_b: Py<PyAny>,
    translator_service: Py<PyAny>,
    flag: CancelFlag,
    monitor: Py<PyAny>,
    drafts: Option<crate::production_stages::DraftSender>,
    page_offset: u64,
) -> PyResult<(TranslationIrDocument, (usize, usize, usize))> {
    let native_mapper = &mapper.mapper;
    let root = crate::shared_context::root_from_handle(shared_context)?;
    let initial_first = root.first_paragraph().map(|title| {
        (
            title.debug_id.unwrap_or_default(),
            ordinary::title_hint_text(title.unicode),
        )
    });
    let initial_recent = root.recent_title_paragraph().map(|title| {
        (
            title.debug_id.unwrap_or_default(),
            ordinary::title_hint_text(title.unicode),
        )
    });
    let translator = translator_service.bind(py).clone();
    let formula = ordinary::LLM_FORMULA_PATTERN.to_owned();
    let left = ordinary::legacy_pattern(&translator, "get_rich_text_left_placeholder")?;
    let right = ordinary::legacy_pattern(&translator, "get_rich_text_right_placeholder")?;
    let patterns = ordinary_stage::PlaceholderPatterns {
        formula,
        rich_left: left,
        rich_right: right,
        inline_values: true,
    };
    let supports_llm = translator
        .call_method0("probe_il_translator")?
        .extract::<bool>()?;
    if !supports_llm {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "LLM translator not supported",
        ));
    }
    let disable_rich = config
        .getattr("disable_rich_text_translate")?
        .extract::<bool>()?;
    let min_length = config.getattr("min_text_length")?.extract::<usize>()?;
    let lang = config.getattr("lang_out")?.extract::<String>()?;
    let check_prose = ordinary::english_to_chinese(config, &lang)?;
    let translate_authors = author_names::chinese(&lang)
        && config
            .getattr("translate_author_names")
            .and_then(|value| value.extract::<bool>())
            .unwrap_or(false);
    let first_part = config.getattr("_capture_part_index")?.extract::<usize>()? == 0;
    let (mut facts, mut jobs, page_lengths) = pages_and_jobs(
        &document,
        &root,
        &translator,
        &patterns,
        !disable_rich,
        min_length,
        config
            .getattr("translate_references")
            .and_then(|value| value.extract::<bool>())
            .unwrap_or(false),
        first_part && !translate_authors,
    )?;
    let edges = config.getattr("source_selection_edges")?.extract::<stage::SelectionEdges>()?;
    for (page_index, page) in document.pages().iter().enumerate() {
        let number = page_offset as usize + page.page_number().0 as usize + 1;
        stage::mark_source_selection_edges(page, &mut facts[page_index], number, &edges);
    }
    let first_title = jobs.iter().find(|job| job.title_paragraph).map(|job| {
        (
            job.debug_id.clone().unwrap_or_default(),
            ordinary::title_hint_text(job.unicode_present.then(|| job.text.clone())),
        )
    });
    let cross_title = initial_first.or_else(|| first_title.clone());
    let cross_recent = initial_recent.or(first_title);
    let retry_unchanged = author_names::chinese(&lang)
        && !config.getattr("disable_same_text_fallback")?.extract::<bool>()?;
    let byline = if first_part
        && document
            .pages()
            .first()
            .is_some_and(|p| p.page_number().0 == 0)
    {
        facts.first().and_then(|page| {
            // Affiliation text is useful byline context even when excluded from requests.
            let mut context = page.clone();
            for (fact, source) in context.iter_mut().zip(stage::page_paragraph_facts(&document.pages()[0])) {
                fact.unicode = source.unicode;
            }
            let input = |index: usize| jobs[index].input.as_ref();
            if translate_authors {
                author_names::detect(&context, input)
            } else {
                author_names::reading_byline(&context, input)
            }
        })
    } else {
        None
    };
    if let Some(group) = &byline {
        for (index, _) in &group.rows {
            jobs[*index].preserved = Some(PassthroughReason::AuthorLine);
        }
    }
    let workers = config
        .getattr("pool_max_workers")?
        .extract::<usize>()?
        .max(1);
    let custom = config
        .getattr("custom_system_prompt")
        .ok()
        .and_then(|v| v.extract::<String>().ok());
    let auto_extract = config
        .getattr("auto_extract_glossary")
        .and_then(|v| v.extract::<bool>())
        .unwrap_or(false);
    if translate_authors
        && auto_extract
        && let Some(group) = &byline
    {
        root.ignore_author_echoes(
            group
                .rows
                .iter()
                .flat_map(|(_, row)| row.iter().map(|n| n.source.as_str())),
        );
    }
    let glossaries = root.get_glossaries_for_translation(auto_extract);
    let auto_name = root.unique_name();
    let (author_request, keep_original) = byline
        .as_ref()
        .filter(|_| translate_authors)
        .map(|group| author_args(py, group, &lang, &glossaries, &auto_name))
        .transpose()?
        .map(|(args, keep)| (Some(args), keep))
        .unwrap_or_default();
    let author_count = if author_request.is_some() {
        byline.as_ref().map_or(0, |g| g.rows.len())
    } else {
        0
    };
    let roles = ordinary_stage::role_block(custom.as_deref(), &lang);
    let review = check_prose.then(|| ReadingReview::new(true, &jobs));
    let mut by_id = HashMap::new();
    for job in jobs {
        by_id.insert((job.page, job.paragraph), job);
    }
    let plans = stage::plan_body_requests(&facts, min_length, byline.as_ref(), |id| {
        check_prose && by_id[&(id.page, id.index)].reading_text()
    });
    let mut works = Vec::new();
    let mut tracking = stage::DocumentTracking::new(&page_lengths);
    let mut kind_offsets = HashMap::<stage::GroupKind, usize>::new();
    for mut batch in plans {
        let work_jobs = batch
            .paragraphs
            .iter()
            .filter_map(|id| by_id.get(&(id.page, id.index)).cloned())
            .collect::<Vec<_>>();
        let mut json_items = Vec::new();
        let mut glossary_sources = Vec::new();
        let mut skipped_count = 0;
        let joined = batch.joined;
        for job in &work_jobs {
            let Some(input) = &job.input else {
                skipped_count += 1;
                continue;
            };
            if !joined && !job.meets_min_length(&input.text, min_length) {
                skipped_count += 1;
                continue;
            }
            let label = if caption_with_fixed_panels(job, document.pages()[job.page].paragraphs()) {
                Some("caption_prose:fixed_math_panels".into())
            } else {
                job.layout_label.clone()
            };
            glossary_sources.push(job.glossary_text(input));
            json_items.push(stage::RequestRow {
                input: input.text.clone(), layout_label: label, math_context: job.math_context.clone(),
            });
        }
        let matching_text = glossary_sources.join(if joined { " " } else { "\n" });
        let selection_edges = work_jobs
            .iter()
            .map(|job| {
                let fact = &facts[job.page][job.paragraph];
                (fact.unselected_page_before, fact.unselected_page_after)
            })
            .collect::<Vec<_>>();
        let flow = match passage::PassageBatch::plan(
            &work_jobs,
            &selection_edges,
            joined,
            min_length,
            check_prose,
        ) {
            Some(mut plan) => {
                plan.prepare_formulas(&mut document, &work_jobs);
                json_items = plan.rows(&work_jobs);
                batch.token_count = plan.pending_tokens();
                PassageFlow::Planned(plan)
            }
            None => {
                // The existing batch planner uses the natural paragraph text.
                // Charge the dispatcher for the actual marked inputs it sends.
                batch.token_count = work_jobs.iter().filter(|job| {
                    job.input.as_ref().is_some_and(|input| job.meets_min_length(&input.text, min_length))
                }).map(|job| job.token_count).sum();
                PassageFlow::Separate(None)
            }
        };
        let first = work_jobs.first();
        let last = work_jobs.last();
        let (title_value, local_title_value) = if batch.kind == stage::GroupKind::Page {
            (
                first.and_then(|job| job.title.as_ref()),
                last.and_then(|job| job.local_title.as_ref()),
            )
        } else {
            (cross_title.as_ref(), cross_recent.as_ref())
        };
        // A title already in this batch must not be copied into the hints in
        // unmarked form. The same filtered context is used for local retries.
        let outside_batch = |hint: &&(String, String)| !work_jobs.iter().any(|job| {
            job.input.is_some() && (job.debug_id.as_ref() == Some(&hint.0) || job.text == hint.1)
        });
        let title_value = title_value.filter(outside_batch);
        let local_title_value = local_title_value.filter(outside_batch);
        let prompt = batch_prompt(
            &json_items,
            &ordinary::prompt_roles(&roles, work_jobs.iter().any(|job| job.algorithm_row)),
            &lang,
            &matching_text,
            title_value,
            local_title_value,
            &glossaries,
        );
        let title_context = title_value.cloned();
        let local_title_context = local_title_value.cloned();
        let group = if batch.kind == stage::GroupKind::Page {
            batch.paragraphs.first().map_or(0, |id| id.page)
        } else {
            let offset = kind_offsets.entry(batch.kind).or_default();
            let result = *offset;
            *offset += 1;
            result
        };
        if batch.kind != stage::GroupKind::Page {
            tracking.new_group(batch.kind, batch.paragraphs.len());
        }
        works.push(Work {
            batch,
            jobs: work_jobs,
            prompt,
            title_context,
            local_title_context,
            input_count: json_items.len(),
            tracker_group: group,
            skipped_count,
            flow,
        });
    }
    let planned = works
        .iter()
        .flat_map(|work| work.batch.paragraphs.iter().copied())
        .collect::<HashSet<_>>();
    if check_prose {
        works.sort_by_key(|work| (work.jobs[0].page, work.jobs[0].paragraph));
    }
    let pre_skipped = facts
        .iter()
        .enumerate()
        .flat_map(|(page, values)| {
            values
                .iter()
                .enumerate()
                .map(move |(index, value)| (page, index, value))
        })
        .filter(|(page, index, facts)| {
            facts.debug_id.is_some()
                && facts.unicode.is_some()
                && !planned.contains(&stage::ParagraphId {
                    page: *page,
                    index: *index,
                })
        })
        .count();
    let tracking_path = config
        .call_method1("get_working_file_path", ("translate_tracking.json",))?
        .str()?
        .to_str()?
        .to_owned();
    let write_tracking =
        config.getattr("debug")?.extract::<bool>()? || !config.getattr("working_dir")?.is_none();
    let recorder_a = Recorder::for_dispatcher(py, dispatcher_a.bind(py));
    let recorder_b = Recorder::for_dispatcher(py, dispatcher_b.bind(py));
    let a_service = PythonService {
        dispatcher: dispatcher_a,
        recorder: recorder_a,
    };
    let b_service = PythonService {
        dispatcher: dispatcher_b,
        recorder: recorder_b,
    };
    let pool_a = Arc::new(TranslatorPoolPair::new(
        a_service,
        stage::STAGE_NAME,
        workers,
        root,
    ));
    let pool_b = Arc::new(pool_a.repair_pool(b_service));
    let source_doc = &document;
    // The legacy return tuple records accepted batches, dispatched single
    // fallbacks and total dispatched batches. Cache hits do not make requests.
    let counters = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let counters_out = counters.clone();
    let mut author_results = Vec::new();
    let author_result = &mut author_results;
    let expected_names = byline
        .as_ref()
        .map_or(0, |g| g.rows.iter().map(|(_, row)| row.len()).sum());
    let (mut applied_by_id, mut result_tracking) =
        callbacks::run(py, workers, move |runtime, progress_run| {
            let progress = progress_run
                .start(
                    monitor,
                    stage::STAGE_NAME,
                    stage::stage_total(&facts) as u64,
                    Duration::from_millis(30),
                )
                .map_err(ProgressError::into_python)?;
            let pre_skipped = pre_skipped.saturating_sub(author_count);
            if pre_skipped > 0 {
                progress
                    .report(pre_skipped as u64, None)
                    .map_err(|error| error.into_python())?;
            }
            let mut result_tracking = tracking;
            let mut applied = HashMap::new();
            let run = runtime.block_on(async {
                // Both pools report to the same completion queue. Keep enough work in flight
                // to overlap model latency without enqueuing every page or cloning the plan.
                let mut tasks = tokio::task::JoinSet::new();
                let requests = BodyRequests::default();
                let terms = TermCheck { glossaries: &glossaries, auto_name: &auto_name, review };
                let mut queue = BatchQueue::new(works, workers, check_prose);
                let mut repairing = HashMap::<usize, PendingBatch>::new();
                let page_number = |index: usize| page_offset + u64::from(source_doc.pages()[index].page_number().0) + 1;
                if let Some(args) = author_request {
                    let pool = Arc::clone(&pool_b);
                    let flag = flag.clone();
                    tasks.spawn(async move {
                        translate_byline(&pool, expected_names, args, &flag)
                            .await
                            .map(Completed::Authors)
                    });
                }
                loop {
                    flag.checkpoint()?;
                    // Reserve a second window for repairs so that new batches keep moving.
                    while !requests.stopped() && queue.can_send(tasks.len()) {
                        flag.checkpoint()?;
                        let (slot, prompt) = match queue.next(&roles, &lang, &glossaries) {
                            None => break,
                            Some(Dispatch::Request(slot, prompt)) => (slot, prompt),
                            Some(Dispatch::Unsubmitted(mut work)) => {
                                if let PassageFlow::Planned(plan) = &mut work.flow {
                                    let context = passage::PassageContext {
                                        jobs: &work.jobs, document: source_doc, batch: &work.batch,
                                        tracker_group: work.tracker_group, terms: &terms, write_tracking,
                                        mapper: native_mapper, lang: &lang, page_offset, retry_unchanged,
                                    };
                                    for result in plan.preserve_unsubmitted(&context, &mut result_tracking)? {
                                        result.publish(source_doc, &mut applied, drafts.as_ref())?;
                                    }
                                }
                                if work.skipped_count > 0 {
                                    progress
                                        .report(work.skipped_count as u64, None)
                                        .map_err(|e| e.into_python())?;
                                }
                                continue;
                            }
                        };
                        let req_flag = flag.clone();
                        let request = BodyRequest { kind: "batch", text: prompt };
                        let args = request.args(slot.tokens)?;
                        let pool = Arc::clone(&pool_a);
                        let requests = requests.clone();
                        tasks.spawn(async move {
                            let response = requests
                                .request(
                                    &pool,
                                    format!("llm-only:{}", slot.batch),
                                    args,
                                    1_048_576 - slot.tokens as i64,
                                    move || !req_flag.is_cancelled(),
                                    false,
                                )
                                .await;
                            let response = match response {
                                Ok(Some(value)) => request.response(value)?,
                                Ok(None) => return Ok(Completed::Stopped),
                                Err(callbacks::CallbackError::Python(error)) => return Err(error),
                                Err(callbacks::CallbackError::Bridge(error)) => {
                                    return Err(py_error(error));
                                }
                            };
                            Ok(Completed::Batch(slot, response))
                        });
                    }
                    let completion = if let Some(ready) = queue.replies.next(tasks.is_empty()) {
                        ready
                    } else {
                        let Some(joined) = tasks.join_next().await else { break };
                        flag.checkpoint()?;
                        let Some(completed) = queue.receive(joined.map_err(py_error)??, requests.stopped()) else { continue };
                        completed
                    };
                    let (mut work, slot, response) = match completion {
                        Completed::Stopped => continue,
                        Completed::Batch(slot, response) => {
                            let work = queue.active.remove(&slot.batch).unwrap();
                            (work, slot, response)
                        }
                        Completed::Authors(names) => {
                            *author_result = names;
                            progress
                                .report(author_count as u64, None)
                                .map_err(|e| e.into_python())?;
                            continue;
                        }
                        Completed::Done(repair, mut response) => {
                            let Repair { job, input, tracker, batch, pos, previous, conflict, request } = repair;
                            let slot = tracker.slot(&mut result_tracking);
                            if write_tracking {
                                slot.llm_translate_trackers.push(response.tracking());
                            }
                            let read_only = ReadOnlyMath::from_contexts(request.context.as_ref());
                            let reply = response.raw.as_deref().ok_or(BatchFailure::RequestRejected)
                                .and_then(|text| read_only.check(&input, text).map(|()| text).map_err(BatchFailure::Reply));
                            let reply = reply.and_then(|text| {
                                if let Some(conflict) = conflict
                                    && let Some(revised) = job.title_text(text)
                                    && conflict.still_misplaced(&revised)
                                {
                                    return Err(BatchFailure::Reply(OutputError::InvalidReference));
                                }
                                Ok(text)
                            });
                            let mut result = AppliedJob::parse(&job, &input, reply, source_doc, slot, Some(&terms))?;
                            let accepted = result.error.is_none();
                            log::warn!(target: "babeldoc.translation",
                                "{} batch={batch} id={pos} stage=single cache_hit={} has_han={} repair={} reason={}",
                                BatchFailure::location(result.error.as_ref(), &job, page_number), response.hit, response.raw.as_deref().is_some_and(contains_han),
                                if accepted { "accepted" } else { "rejected" }, result.error.as_ref().map_or("ok", BatchFailure::code));
                            if !accepted {
                                repairing.remove(&batch);
                                // Bibliography entries can span several physical paragraphs.
                                // A failed retry must not lose an already valid fragment.
                                result.keep_accepted_parts(previous);
                            }
                            let corrected = result.corrected.take();
                            result.publish(source_doc, &mut applied, drafts.as_ref())?;
                            if accepted {
                                if corrected.is_some() {
                                    response.raw = corrected;
                                }
                                if let Some(batch_cache) = repairing.get_mut(&batch) {
                                    batch_cache.outputs[pos] = response.raw.clone();
                                    if batch_cache.outputs.iter().all(Option::is_some) {
                                        let ready = repairing.remove(&batch).expect("pending batch");
                                        if !ready.response.hit {
                                            counters_out.0.fetch_add(1, Ordering::Relaxed);
                                        }
                                        ready.finish(&translator_service)?;
                                    }
                                }
                                if !response.hit {
                                    Python::attach(|py| response.commit(translator_service.bind(py)))?;
                                }
                            }
                            progress.report(1, None).map_err(|e| e.into_python())?;
                            continue;
                        }
                    };
                    if !response.hit {
                        counters_out.2.fetch_add(1, Ordering::Relaxed);
                    }
                    if response.can_resend && slot.allow_resend && !requests.stopped() {
                        log::warn!(target: "babeldoc.translation",
                            "batch={} stage=batch reason=http_400 resend=true module=transport", work.batch.id);
                        queue.retry(work, slot, response.request.text);
                        continue;
                    }
                    let prepared = match &mut work.flow {
                        PassageFlow::Separate(prepared) => prepared.take(),
                        PassageFlow::Planned(plan) => {
                            if requests.stopped() && !plan.resume_review(slot.item) {
                                queue.active.insert(slot.batch, work);
                                continue;
                            }
                            let context = passage::PassageContext {
                                jobs: &work.jobs, document: source_doc, batch: &work.batch,
                                tracker_group: work.tracker_group, terms: &terms, write_tracking,
                                mapper: native_mapper, lang: &lang, page_offset, retry_unchanged,
                            };
                            match plan.receive(&context, &mut result_tracking, response, requests.stopped())? {
                                passage::Decision::NextItem => {
                                    plan.advance_item();
                                    queue.active.insert(slot.batch, work);
                                    continue;
                                }
                                passage::Decision::Retry(prompt) => {
                                    queue.retry(work, slot, prompt);
                                    continue;
                                }
                                passage::Decision::Publish { results, cacheable } => {
                                    let passage_drafts = drafts.as_ref().filter(|_| !plan.moved_formulas());
                                    for result in results {
                                        result.publish(source_doc, &mut applied, passage_drafts)?;
                                    }
                                    if cacheable {
                                        for complete in plan.cache() {
                                            if !complete.response.hit { counters_out.0.fetch_add(1, Ordering::Relaxed); }
                                            complete.finish(&translator_service)?;
                                        }
                                    }
                                }
                            }
                            progress.report(work.jobs.len() as u64, None).map_err(|error| error.into_python())?;
                            continue;
                        }
                    };
                    let (mut outputs, mut prepared, read_only) = match prepared {
                        Some(prepared) => (prepared.outputs, Some(prepared.parsed), None),
                        None => {
                            let read_only = ReadOnlyMath::from_contexts(work.jobs.iter().filter_map(|job| job.math_context.as_ref()));
                            (response.batch_outputs(work.input_count), None, Some(read_only))
                        }
                    };
                    let mut conflicts = if check_prose && work.jobs.iter().any(ordinary::Job::is_reference) {
                        let inputs = work.jobs.iter().filter_map(|job| {
                            let input = job.input.as_ref()?;
                            job.meets_min_length(&input.text, min_length).then_some((job, &input.text))
                        });
                        title::misplaced(inputs.zip(&outputs).enumerate().filter_map(|(pos, ((job, source), reply))| {
                            Some((pos, job.title_text(source)?, job.title_text(reply.as_deref()?)?))
                        }))
                    } else {
                        HashMap::new()
                    };
                    let mut submitted = outputs.iter_mut().enumerate();
                    let mut cacheable = true;
                    let batch = work.batch.id;
                    for (tracker_index, mut job) in work.jobs.into_iter().enumerate() {
                        let Some(input) = job.input.take() else {
                            progress.report(1, None).map_err(|e| e.into_python())?;
                            continue;
                        };
                        let tracker = Tracker {
                            kind: work.batch.kind,
                            group: work.tracker_group,
                            index: if work.batch.kind == stage::GroupKind::Page { job.paragraph } else { tracker_index },
                        };
                        let slot = tracker.slot(&mut result_tracking);
                        slot.pdf_unicode = Some(job.text.clone());
                        slot.input = Some(input.text.clone());
                        slot.original_placeholders = input.original_tokens.clone();
                        slot.placeholders = ordinary::tracking_placeholders(&input);
                        if !job.meets_min_length(&input.text, min_length) {
                            progress.report(1, None).map_err(|e| e.into_python())?;
                            continue;
                        }
                        let (pos, text) = submitted.next().expect("one response slot per submitted input");
                        slot.multi_paragraph_id = Some(batch);
                        slot.multi_paragraph_index = Some(pos);
                        if write_tracking {
                            slot.llm_translate_trackers.push(response.tracking());
                        }
                        let conflict = conflicts.remove(&pos);
                        let (reply, parsed) = match prepared.take() {
                            _ if conflict.is_some() => (Err(BatchFailure::Reply(OutputError::InvalidReference)), None),
                            Some(Ok(parsed)) => (Ok(text.as_deref().unwrap()), Some(parsed)),
                            Some(Err(issue)) => (Err(issue), None),
                            None => (response.checked_reply(read_only.as_ref().unwrap(), &input, text.as_deref()), None),
                        };
                        let mut previous = AppliedJob::apply(&job, &input, reply, parsed, source_doc, slot, Some(&terms))?;
                        let Some(issue) = &previous.error else {
                            if let Some(corrected) = previous.corrected.take() {
                                *text = Some(corrected);
                                log::info!(target: "babeldoc.translation",
                                    "page={} paragraph={} batch={batch} id={pos} stage=batch cache_hit={} repair=local_markers",
                                    page_number(job.page), job.paragraph + 1, response.hit);
                            }
                            previous.publish(source_doc, &mut applied, drafts.as_ref())?;
                            progress.report(1, None).map_err(|e| e.into_python())?;
                            continue;
                        };
                        let retry = match issue {
                            _ if requests.stopped() => None,
                            BatchFailure::Reply(OutputError::Unassigned) => {
                                cacheable = false;
                                Some(input)
                            }
                            _ if !issue.allow_repair(&job, &input, retry_unchanged) => None,
                            _ => Some(input),
                        };
                        log::warn!(target: "babeldoc.translation",
                            "{} batch={batch} id={pos} stage=batch cache_hit={} assigned={} has_han={} reason={} repair={}",
                            BatchFailure::location(Some(issue), &job, page_number), response.hit, text.is_some(),
                            text.as_deref().is_some_and(contains_han), issue.code(),
                            if retry.is_some() { "scheduled" } else { "skipped" });
                        let Some(input) = retry else {
                            cacheable = false;
                            previous.publish(source_doc, &mut applied, drafts.as_ref())?;
                            progress.report(1, None).map_err(|e| e.into_python())?;
                            continue;
                        };
                        let request = MathRequest::new(&input, job.math_context.clone());
                        *text = None;
                        if let Some(last) = slot.llm_translate_trackers.last_mut() {
                            last.fallback_to_translate = true;
                        }
                        slot.pdf_unicode = Some(job.tracker_unicode.clone());
                        slot.input = Some(input.text.clone());
                        slot.original_placeholders = input.original_tokens.clone();
                        slot.placeholders = ordinary::tracking_placeholders(&input);
                        let context = ordinary_stage::context_block(
                            work.title_context
                                .as_ref()
                                .map(|(id, t)| (id.as_str(), t.as_str())),
                            work.local_title_context
                                .as_ref()
                                .map(|(id, t)| (id.as_str(), t.as_str())),
                            request.context.as_ref(),
                        );
                        let single = BodyRequest {
                            kind: "llm-single",
                            text: issue.render_repair_prompt(
                                &ordinary::prompt_roles(&roles, job.algorithm_row),
                                &lang,
                                &ordinary_stage::glossary_block(job.glossary_text(&input), &glossaries),
                                context,
                                &request.text,
                            ),
                        };
                        let pool = Arc::clone(&pool_b);
                        let requests = requests.clone();
                        let flag = flag.clone();
                        let fallback_calls = Arc::clone(&counters_out.1);
                        let token_count = request.tokens();
                        if check_prose && job.reading_text() { queue.replies.expect(0, &job); }
                        tasks.spawn(async move {
                            let value = match requests
                                .request(
                                    &pool,
                                    format!("fallback:{}:{}", job.page, job.paragraph),
                                    single.args(token_count)?,
                                    1_048_576 - token_count as i64,
                                    || !flag.is_cancelled(),
                                    false,
                                )
                                .await
                            {
                                Ok(Some(value)) => value,
                                Ok(None) => return Ok(Completed::Stopped),
                                Err(callbacks::CallbackError::Python(error)) => return Err(error),
                                Err(callbacks::CallbackError::Bridge(error)) => {
                                    return Err(py_error(error));
                                }
                            };
                            let response = single.response(value)?;
                            if !response.hit {
                                fallback_calls.fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(Completed::Done(Repair { job, input, tracker, batch, pos, previous, conflict, request }, response))
                        });
                    }
                    if cacheable {
                        if outputs.iter().any(Option::is_none) {
                            repairing.insert(batch, PendingBatch { response, outputs });
                        } else if !response.hit {
                            counters_out.0.fetch_add(1, Ordering::Relaxed);
                            PendingBatch { response, outputs }.finish(&translator_service)?;
                        }
                    }
                }
                flag.checkpoint()?;
                requests.finish()?;
                Ok::<_, PyErr>(applied)
            });
            match run {
                Ok(applied) => {
                    progress.end(None).map_err(ProgressError::into_python)?;
                    Ok((applied, result_tracking))
                }
                Err(error) => {
                    let report = ProgressError::from(error);
                    let _ = progress.end(Some(report.clone()));
                    Err(report.into_python())
                }
            }
        })?;

    if let Some(group) = byline.filter(|_| translate_authors) {
        let mut offset = 0;
        for (index, names) in group.rows {
            let range = offset..offset + names.len();
            offset = range.end;
            let key = (0, index);
            let source = &document.pages()[0].paragraphs()[index];
            let slot = &mut result_tracking.page[0].paragraph[index];
            // Rows without safe name spans, or explicitly preserved by the user,
            // never require a translation and retain the ordinary AuthorLine outcome.
            if names
                .iter()
                .all(|name| keep_original.contains(&name.source))
            {
                continue;
            }
            let row = by_id[&key].input.as_ref().and_then(|input| {
                let targets = author_results.get(range)?;
                let row = author_names::reconstruct(&input.text, &names, targets, &keep_original)?;
                Some((input, row))
            });
            let Some((input, row)) = row else {
                applied_by_id.insert(
                    key,
                    AppliedParagraph::Passthrough(PassthroughReason::NoTranslatedText),
                );
                continue;
            };
            slot.pdf_unicode = source.unicode().clone();
            slot.input = Some(input.text.clone());
            slot.placeholders = ordinary::tracking_placeholders(input);
            let mut applied = apply_output(
                source,
                input,
                Some(&row.text),
                TranslationPath::LlmOnly,
                slot,
            )?.0;
            if let AppliedParagraph::Translated {
                outcome: ParagraphTranslationOutcome::Translated { path, .. },
                ..
            } = &mut applied
            {
                *path = if row.unresolved {
                    TranslationPath::PartialAuthorNames
                } else {
                    TranslationPath::AuthorNames
                };
            }
            applied_by_id.insert(key, applied);
        }
    }
    let sf_pages = std::mem::take(document.pages_mut());
    let mut tr_pages = Vec::with_capacity(sf_pages.len());
    for (page_idx, mut sf_page) in sf_pages.into_iter().enumerate() {
        let src_paragraphs = std::mem::take(sf_page.paragraphs_mut());
        let mut out_paragraphs: Vec<TranslationParagraph> =
            Vec::with_capacity(src_paragraphs.len());
        for (para_idx, mut src_para) in src_paragraphs.into_iter().enumerate() {
            let key = (page_idx, para_idx);
            if let Some(applied) = applied_by_id.remove(&key) {
                out_paragraphs.push(materialize_applied_paragraph(src_para, applied));
            } else {
                let job = by_id.get(&key);
                if let Some(reason) = job.and_then(|j| j.preserved.clone()) {
                    let outcome = build_passthrough_outcome(src_para.content(), reason);
                    let content =
                        sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                    out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                    continue;
                }
                if job.is_some_and(|j| j.invisible_metadata) {
                    let outcome = build_passthrough_outcome(
                        src_para.content(),
                        PassthroughReason::InvisibleMetadata,
                    );
                    let content =
                        sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                    out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                    continue;
                }
                let skip_reason = if let Some(err) = job.and_then(|job| job.missing_font_style.as_ref()) {
                    SkipTranslationReason::MissingFontStyle {
                        error: err.key_error_message(),
                    }
                } else if let Some(reason) = job.and_then(|j| j.ineligible_reason.clone()) {
                    SkipTranslationReason::NotEligible { reason }
                } else if let Some(j) = job.filter(|j| j.cid) {
                    let _ = j;
                    SkipTranslationReason::NotEligible {
                        reason: IneligibleReason::CidText,
                    }
                } else if let Some(j) = job {
                    SkipTranslationReason::NotEligible {
                        reason: IneligibleReason::BelowMinLength {
                            chars: j.text.chars().count(),
                            min_length,
                        },
                    }
                } else {
                    SkipTranslationReason::NotEligible {
                        reason: IneligibleReason::EmptyComposition,
                    }
                };
                let outcome = build_skipped_translation_outcome(src_para.content(), skip_reason);
                let content =
                    sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
            }
        }
        let xobjects = sf_page
            .xobjects()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasFormXobject::into_translation)
            .collect();
        let layouts = sf_page
            .layouts()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasLayoutRegion::into_translation)
            .collect();
        let debug_rectangles = sf_page
            .debug_rectangles()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasDebugRectangle::into_translation)
            .collect();
        let debug_labels = sf_page
            .debug_labels()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasDebugLabel::into_translation)
            .collect();
        let ungrouped_characters = sf_page
            .ungrouped_characters()
            .iter()
            .cloned()
            .map(sf_char_to_tr_char)
            .collect();
        let curves = sf_page
            .curves()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasCurve::into_translation)
            .collect();
        let forms = sf_page
            .forms()
            .iter()
            .cloned()
            .map(babeldoc_ir::StylesAndFormulasFormInstance::into_translation)
            .collect();
        tr_pages.push(sf_page.into_translation(
            xobjects,
            layouts,
            debug_rectangles,
            debug_labels,
            out_paragraphs,
            ungrouped_characters,
            curves,
            forms,
        ));
    }

    if write_tracking {
        if let Some(parent) = std::path::Path::new(&tracking_path).parent() {
            std::fs::create_dir_all(parent).map_err(py_error)?;
        }
        std::fs::write(&tracking_path, result_tracking.to_json()).map_err(py_error)?;
    }
    let tr_doc = document.into_translation(tr_pages);
    Ok((
        tr_doc,
        (
            counters.0.load(Ordering::Relaxed),
            counters.1.load(Ordering::Relaxed),
            counters.2.load(Ordering::Relaxed),
        ),
    ))
}
