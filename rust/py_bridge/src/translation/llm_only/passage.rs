use super::{
    AppliedJob, AppliedParagraph, BatchFailure, BodyResponse, ParagraphTranslationOutcome,
    PendingBatch, TermCheck, Tracker, TranslationPath,
    measure::PassageMeasure,
    ordinary,
    ordinary_stage::{self, OutputError, OutputFailure, TranslateInput},
    stage,
};
use babeldoc_ir::{PassthroughReason, StylesAndFormulasIrDocument};
use babeldoc_pipeline_stages::{
    font_mapper::FontMapper,
    translation::{
        math_request::{MathRequest, ReadOnlyMath},
        pagination::PaginationError,
        passage::{
            AcceptedItem, MARKER_BUDGET, PassageItem, Reassembly, SourceRange, TextScope,
            foreign_marker, passage_text_issue, plan_passage, reassemble_fragment,
        },
    },
};
use pyo3::PyResult;
use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
};

pub(super) struct PassageBatch {
    items: Vec<PassageItem>,
    requests: Vec<MathRequest>,
    accepted: Vec<Option<AcceptedItem>>,
    whole_jobs: HashMap<usize, AppliedJob>,
    pending: Vec<usize>,
    original_prompt: Option<String>,
    remaining_singles: VecDeque<usize>,
    hints: bool,
    joined: bool,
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
        Self {
            cause,
            fragment: item.sources[item.owner(index)].fragment,
            marker_id: Some(item.input.placeholders[index].marker_id()),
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
    pub(super) fn plan(
        jobs: &[ordinary::Job],
        joined: bool,
        min_length: usize,
        hints: bool,
    ) -> Option<Self> {
        let over_budget = |job: &ordinary::Job| {
            stage::is_body(job.layout_label.as_deref())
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
            plan_passage(&inputs)
        } else {
            if !jobs.iter().any(over_budget) {
                return None;
            }
            let mut planned = Vec::new();
            let mut split = false;
            for (fragment, job) in jobs.iter().enumerate() {
                let Some(input) = &job.input else { continue };
                if input.text.chars().count() < min_length {
                    continue;
                }
                if over_budget(job) {
                    let mut groups = plan_passage(&[input]);
                    split |= groups.len() > 1;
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
            whole_jobs: HashMap::new(),
            accepted: (0..items.len()).map(|_| None).collect(),
            pending: (0..items.len()).collect(),
            items,
            requests,
            original_prompt: None,
            remaining_singles: VecDeque::new(),
            hints,
            joined,
        })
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
                let hint = self
                    .hints
                    .then(|| ordinary::formula_hint(&item.input))
                    .flatten();
                let request = &self.requests[index];
                stage::RequestRow {
                    input: request.text.clone(), layout_label: label, hint, math_context: request.context.clone(),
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
            "\nTranslate only the supplied items. Keep tags in order. Copy each placeholder exactly once with its clause in the same item. Do not output page or column separators.",
        );
        for (index, (_, rejection)) in failures.iter().enumerate() {
            if let Some(instruction) = rejection.cause.repair_instruction() {
                correction.push_str(&format!("\nFor id {index}: {instruction}"));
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
            let restored = reply.as_deref().map(|text| {
                read_only.restore_reply(&item.input, text, self.requests[id].context.as_ref())
            }).transpose();
            let output = match &restored {
                Ok(Some(text)) => Ok(text.as_ref()),
                Ok(None) if response.raw.is_none() => Err(BatchFailure::RequestRejected),
                Ok(None) => Err(BatchFailure::Reply(OutputError::Unassigned)),
                Err(issue) => Err(BatchFailure::Reply(*issue)),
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
                if !self.repaired() && let Some(text) = reply {
                    self.requests[id].shorten_copy_errors(&self.items[id].input, text);
                }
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
                .paginate(&self.items, &self.accepted, id)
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
            let fragment = item.sources[owner].fragment;
            let input = item.source_input(owner, context.input(fragment));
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
                            item.sources[owner].markers.start + index,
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
            let mut result = AppliedJob::parse(
                job,
                context.input(fragment),
                Ok(&assembled),
                context.document,
                slot,
                None,
            )?;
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
