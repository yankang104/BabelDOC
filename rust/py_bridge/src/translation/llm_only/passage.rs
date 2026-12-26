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
            foreign_marker, passage_text_issue, plan_passage_at_selection_edges,
            reassemble_fragment,
        },
    },
};
use pyo3::PyResult;
use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
};

pub(super) struct PassageBatch {
    portable: HashMap<(usize, usize, usize), FormulaId>,
    items: Vec<PassageItem>,
    requests: Vec<MathRequest>,
    accepted: Vec<Option<AcceptedItem>>,
    whole_jobs: HashMap<usize, AppliedJob>,
    pending: Vec<usize>,
    original_prompt: Option<String>,
    remaining_singles: VecDeque<usize>,
    joined: bool,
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
    if marker.is_list_marker || marker.is_source_object() { return None; }
    let source = &document.pages()[from.page];
    let target = &document.pages()[to.page];
    let paragraph = &source.paragraphs()[from.paragraph];
    let [StylesAndFormulasParagraphContent::Formula { id }] =
        &paragraph.content()[marker.composition_range.clone()] else { return None };
    let formula = source.formulas().get(*id);
    if paragraph.scope() != &RenderScope::PageMainStream
        || target.paragraphs()[to.paragraph].scope() != &RenderScope::PageMainStream
        || formula.characters.iter().any(|character| character.link_anchor_id().is_some())
        || !formula.curves.is_empty() || !formula.forms.is_empty() || formula.continues_previous
    {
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
    Publish {
        results: Vec<AppliedJob>,
        accepted: bool,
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
        &self,
        item: &PassageItem,
        text: &str,
        difference: ordinary_stage::MeasurementDifference,
    ) -> Rejection {
        let fragment = item
            .sources
            .iter()
            .find(|source| {
                let prose = &self.input(source.fragment).text[source.range.clone()];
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
        let job = &self.jobs[fragment];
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
    ) -> Option<Self> {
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
            plan_passage_at_selection_edges(
                &inputs,
                selection_edges[0].0,
                selection_edges.last().unwrap().1,
            )
        } else {
            if !jobs.iter().enumerate().any(|(index, job)| {
                over_budget(job) || selection_edges[index] != (false, false)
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
                if over_budget(job) || before || after {
                    let mut groups =
                        plan_passage_at_selection_edges(&[input], before, after);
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
            if !split {
                return None;
            }
            planned
        };
        let requests = items.iter().map(|item| MathRequest::for_passage(item, |fragment| {
            let job = &jobs[fragment];
            (job.input.as_ref().unwrap(), job.math_context.as_ref())
        })).collect();
        Some(Self {
            portable: HashMap::new(),
            whole_jobs: HashMap::new(),
            accepted: (0..items.len()).map(|_| None).collect(),
            pending: items
                .iter()
                .enumerate()
                .filter_map(|(index, item)| item.submitted.then_some(index))
                .collect(),
            items,
            requests,
            original_prompt: None,
            remaining_singles: VecDeque::new(),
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

    pub(super) fn rows(&self, jobs: &[ordinary::Job]) -> Vec<stage::RequestRow> {
        self.pending
            .iter()
            .map(|&index| {
                let item = &self.items[index];
                let first = &jobs[item.sources[0].fragment];
                let label = if !self.joined {
                    first.layout_label.clone()
                } else if item.sources.len() == 1 {
                    Some("passage_context".into())
                } else if item
                    .sources
                    .iter()
                    .any(|part| jobs[part.fragment].page != first.page)
                {
                    Some("cross_page_sentence".into())
                } else {
                    Some("cross_column_sentence".into())
                };
                let request = &self.requests[index];
                stage::RequestRow {
                    input: request.text.clone(), layout_label: label, math_context: request.context.clone(),
                }
            })
            .collect()
    }

    pub(super) fn repaired(&self) -> bool {
        self.original_prompt.is_some()
    }

    pub(super) fn pending_tokens(&self) -> usize {
        self.pending
            .iter()
            .map(|&id| self.requests[id].tokens())
            .sum()
    }

    pub(super) fn cache(&mut self, mut response: BodyResponse) -> PendingBatch {
        if let Some(original) = self.original_prompt.take() {
            response.request.text = original;
        }
        let outputs = self
            .accepted
            .iter_mut()
            .map(|reply| reply.take().map(|accepted| accepted.text))
            .collect();
        PendingBatch { response, outputs }
    }

    fn check_item(
        &self,
        context: &PassageContext<'_>,
        id: usize,
        output: Result<&str, BatchFailure>,
    ) -> Result<AcceptedItem, Rejection> {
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
            .any(|part| context.input(part.fragment).has_measurements());
        let (reply, markers) =
            ordinary_stage::checked_output(&item.input, text, check_measurements).map_err(
                |failure| match failure {
                    OutputFailure::Measurement(difference) => {
                        context.measurement_error(item, text, difference)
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
        if let Some(entry) = item.sources.iter().find_map(|part| {
            context
                .terms
                .missing(&context.jobs[part.fragment], &item.input, &reply)
        }) {
            return Err(Rejection::new(
                item,
                BatchFailure::MissingGlossaryTerm(entry.clone()),
            ));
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
        let original = self.original_prompt.as_deref().expect("rejected batch");
        Some(Decision::Retry(stage::render_subset_prompt(
            original, "", &rows,
        )))
    }

    fn repair_prompt(
        &mut self,
        context: &PassageContext<'_>,
        response: &BodyResponse,
        failures: &[(usize, Rejection)],
    ) -> String {
        self.pending = failures.iter().map(|(id, _)| *id).collect();
        let mut correction = String::from(
            "\nTranslate only the supplied items. Keep each style tag paired around its text. Copy each placeholder exactly once with its clause in the same item. Do not output page or column separators.",
        );
        for (index, (_, rejection)) in failures.iter().enumerate() {
            if let Some(instruction) = rejection.cause.repair_instruction() {
                correction.push_str(&format!("\nFor id {index}: {instruction}"));
            }
            if let Some(marker) = rejection.marker_id
                && matches!(rejection.cause, BatchFailure::Reply(OutputError::MissingFormula))
            {
                correction.push_str(&format!(" Restore the source marker with ID {marker}."));
            }
        }
        let rows = stage::batch_json(&self.rows(context.jobs));
        stage::render_subset_prompt(&response.request.text, &correction, &rows)
    }

    pub(super) fn receive(
        &mut self,
        context: &PassageContext<'_>,
        tracking: &mut stage::DocumentTracking,
        response: &BodyResponse,
        stopped: bool,
    ) -> PyResult<Decision> {
        self.record_request(context, tracking, response);
        let mut failures = self.receive_replies(context, tracking, response)?;
        if self.joined && (stopped || self.remaining_singles.is_empty()) {
            self.distribute_replies(context, &mut failures);
        }
        let can_retry =
            !self.repaired() && !stopped && (response.raw.is_some() || self.pending.len() > 1);
        let repairs = self.select_repairs(context, tracking, failures, can_retry);
        if !repairs.is_empty() {
            self.original_prompt = Some(response.request.text.clone());
            if response.raw.is_some() {
                return Ok(Decision::Retry(
                    self.repair_prompt(context, response, &repairs),
                ));
            }
            self.remaining_singles = repairs.into_iter().map(|(id, _)| id).collect();
        }
        if !stopped && let Some(request) = self.next_single(context) {
            return Ok(request);
        }
        let results = self.reassemble(context, tracking)?;
        let accepted = self.accepted.iter().all(Option::is_some)
            && results.iter().all(|result| result.error.is_none());
        Ok(Decision::Publish { results, accepted })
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
        let replies = response.batch_outputs(self.pending.len());
        let read_only = ReadOnlyMath::from_contexts(self.pending.iter().filter_map(|&id| self.requests[id].context.as_ref()));
        let mut failures = Vec::new();
        for (position, reply) in replies.iter().enumerate() {
            let id = self.pending[position];
            let item = &self.items[id];
            let output = match reply.as_deref() {
                Some(text) => read_only.check(&item.input, text).map(|()| text).map_err(BatchFailure::Reply),
                None if response.raw.is_none() => Err(BatchFailure::RequestRejected),
                None => Err(BatchFailure::Reply(OutputError::Unassigned)),
            };
            let failure = if let [source] = item.sources.as_slice()
                && source.covers_paragraph(context.input(source.fragment))
                && !self.joined
            {
                self.parse_whole_job(context, tracking, id, output)?
            } else {
                match self.check_item(context, id, output) {
                    Ok(accepted) => {
                        self.accepted[id] = Some(accepted);
                        None
                    }
                    Err(rejection) => Some(rejection),
                }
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
        can_retry: bool,
    ) -> Vec<(usize, Rejection)> {
        let mut repairs = Vec::new();
        for (id, rejection) in failures {
            let item = &self.items[id];
            let retry = can_retry
                && !matches!(rejection.cause, BatchFailure::Pagination(_))
                && rejection.cause.allow_repair(
                    &context.jobs[rejection.fragment],
                    &item.input,
                    context.retry_unchanged,
                );
            context.log_rejection(id, &rejection, retry);
            for part in &item.sources {
                let slot = context.tracker(part.fragment).slot(tracking);
                if let Some(last) = slot.llm_translate_trackers.last_mut() {
                    last.has_error = true;
                    last.error_message = rejection.cause.code().to_owned();
                    last.fallback_to_translate = retry;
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
