//! Native LLM-only batch planner and translator bridge over `StylesAndFormulasIrDocument`.
use super::{
    BodyRequest, BodyResponse,
    ordinary::{self, RegexService},
    paragraph_output::{
        AppliedParagraph, apply_output, materialize_applied_paragraph, sf_char_to_tr_char,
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
        ordinary::{
            self as ordinary_stage, OutputError, build_passthrough_outcome, build_skipped_translation_outcome,
        },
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

const MEASUREMENT_REPAIR: &str = "The previous translation changed numeric data. Copy each literal number, sign, unit and chemical formula exactly as written, with the same number of occurrences. Keep the original formula even if the glossary translates its name. Keep journal volume numbers inside their original style tags. For protected values, copy only the placeholder and never add its expansion.";

enum PassageFlow {
    Separate { resent: bool },
    Joined,
    Repair { original_prompt: String },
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
    Batch(Work, BodyResponse),
    Done(Repair, BodyResponse),
    Authors(Vec<String>),
    Stopped,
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
    InvalidBreak,
    CrossedMarker,
}

impl BatchFailure {
    fn code(&self) -> &'static str {
        match self {
            Self::RequestRejected => "http_400",
            Self::Reply(issue) => issue.code(),
            Self::MissingGlossaryTerm(_) => "missing_glossary_term",
            Self::Measurement { .. } => OutputError::MeasurementMismatch.code(),
            Self::InvalidBreak => "invalid_passage_break",
            Self::CrossedMarker => "crossed_passage_marker",
        }
    }

    fn record(self, selected: &mut Option<Self>) {
        match (&*selected, &self) {
            (None, _)
            | (_, Self::InvalidBreak | Self::CrossedMarker)
            | (Some(Self::Reply(_)), Self::Measurement { .. })
            | (Some(Self::Reply(OutputError::Unchanged { .. })), Self::Reply(_)) => *selected = Some(self),
            _ => {}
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
            Self::Measurement { fragment, difference, .. } => Some(format!("{MEASUREMENT_REPAIR}\nPhysical fragment {fragment}: {difference}. Restore missing literals, omit extra ones. A dash means none. Do not copy this diagnostic.")),
            Self::MissingGlossaryTerm(entry) => Some(format!("Translate the full clause containing \"{}\". Use the complete term \"{}\" exactly as given. Keep any associated quantity with it.", entry.source, entry.target)),
            _ => None,
        }
    }
}

impl BodyResponse {
    fn batch_outputs(&self, count: usize) -> Vec<Option<String>> {
        match &self.raw {
            Some(reply) => stage::interpret_response(reply.trim(), count),
            None => vec![None; count],
        }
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
}

impl TermCheck<'_> {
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

    fn missing_in_passage(&self, jobs: &[ordinary::Job], slots: &[ordinary_stage::ParagraphTracking]) -> Option<&GlossaryEntry> {
        if !jobs.iter().any(|job| self.applies_to(job)) {
            return None;
        }
        let mut source = Vec::with_capacity(jobs.len());
        let mut translated = Vec::with_capacity(jobs.len());
        for (job, slot) in jobs.iter().zip(slots) {
            let input = job.input.as_ref().expect("joined passage input");
            let accepted = slot.output.as_deref().expect("accepted passage fragment");
            source.push(input.unmarked_text(&input.text));
            translated.push(input.unmarked_text(accepted));
        }
        missing_term(self.glossaries, self.auto_name, &source.join(" "), &translated.join(" "), None)
    }
}

struct AppliedJob {
    parts: Vec<((usize, usize), AppliedParagraph)>,
    error: Option<BatchFailure>,
    restored: bool,
}

impl AppliedJob {
    fn parse(
        job: &ordinary::Job,
        input: &ordinary_stage::TranslateInput,
        reply: Result<&str, BatchFailure>,
        document: &StylesAndFormulasIrDocument,
        slot: &mut ordinary_stage::ParagraphTracking,
        terms: Option<&TermCheck<'_>>,
    ) -> PyResult<Self> {
        let mut parts = Vec::new();
        let (output, mut error) = match reply {
            Ok(text) => (Some(text), None),
            Err(failure) => (None, Some(failure)),
        };
        let mut restored = false;
        for (page, paragraph, input, text) in ordinary::expanded_job_output(job, input, output) {
            if output.is_none() {
                parts.push(((page, paragraph), AppliedParagraph::Passthrough(PassthroughReason::NoTranslatedText)));
                continue;
            }
            let src = &document.pages()[page].paragraphs()[paragraph];
            let (mut applied, failure) = apply_output(src, input, text.as_deref(), TranslationPath::LlmOnly, slot)?;
            if let AppliedParagraph::Translated { text: accepted, .. } = &applied {
                restored |= text.as_deref() != Some(accepted);
                if let Some(entry) = terms.and_then(|terms| terms.missing(job, input, accepted)) {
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
        Ok(Self { parts, error, restored })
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

fn append_fragment(left: &mut String, marker: &str, right: &str) {
    left.truncate(left.trim_end().len());
    left.push(' ');
    left.push_str(marker);
    left.push(' ');
    left.push_str(right.trim_start());
}

fn can_join_passage(
    document: &StylesAndFormulasIrDocument,
    facts: &[Vec<stage::ParagraphFacts>],
    batch: &stage::BatchPlan,
    jobs: &[ordinary::Job],
) -> bool {
    if batch.kind == stage::GroupKind::Page || batch.paragraphs.len() != jobs.len() {
        return false;
    }
    let continuous = batch.paragraphs.windows(2).all(|pair| {
        let (a, b) = (pair[0], pair[1]);
        if a.page == b.page {
            babeldoc_pipeline_stages::translation::paragraph_helpers::sentence_continues(
                facts[a.page][a.index].unicode.as_deref().unwrap_or_default(),
                facts[b.page][b.index].unicode.as_deref().unwrap_or_default())
        } else {
            stage::continues_across_pages(facts, a, b)
                && document.pages()[a.page..=b.page].windows(2).all(|pages| {
                    pages[0].page_number().0.checked_add(1) == Some(pages[1].page_number().0)
                })
        }
    });
    continuous && jobs.iter().all(|job| job.eligible && !job.vertical && !job.is_reference()
        && job.input.as_ref().is_some_and(|input| !input.text.contains("<page-break")
            && !input.text.contains("<column-break")))
}

// A joined response owns one cache entry, but each side still has its own
// source glyphs, links, styles and tracking record. Publish the passage atomically.
fn parse_joined_passage(
    work: &Work,
    response: &BodyResponse,
    document: &StylesAndFormulasIrDocument,
    tracking: &mut stage::DocumentTracking,
    write_tracking: bool,
    retry_on_failure: bool,
    terms: &TermCheck<'_>,
) -> PyResult<Result<Vec<AppliedJob>, BatchFailure>> {
    let outputs = response.batch_outputs(1);
    let parts = outputs[0].as_deref().and_then(|s| stage::split_passage_output(s, &work.batch.markers()));
    let mut parsed = Vec::with_capacity(work.jobs.len());
    let mut error = None;
    let slots = match work.batch.kind {
        stage::GroupKind::CrossPage => &mut tracking.cross_page[work.tracker_group].paragraph,
        stage::GroupKind::CrossColumn => &mut tracking.cross_column[work.tracker_group].paragraph,
        stage::GroupKind::Page => unreachable!("ordinary page batches have no joined passage"),
    };
    for (i, (job, slot)) in work.jobs.iter().zip(slots.iter_mut()).enumerate() {
        let input = job.input.as_ref().expect("joined passage input");
        slot.pdf_unicode = Some(job.text.clone());
        slot.input = Some(input.text.clone());
        slot.original_placeholders = input.original_tokens.clone();
        slot.placeholders = ordinary::tracking_placeholders(input);
        slot.multi_paragraph_id = Some(work.batch.id);
        slot.multi_paragraph_index = Some(0);
        if write_tracking {
            slot.llm_translate_trackers.push(response.tracking());
        }
        let Some(parts) = parts.as_ref() else {
            error = Some(if response.raw.is_none() { BatchFailure::RequestRejected } else { BatchFailure::InvalidBreak });
            continue;
        };
        // The ordinary parser sees only the local marker map, so also check
        // for foreign markers that would otherwise be printed as plain text.
        if input.placeholders.iter().any(|marker| {
            let token = match marker {
                ordinary_stage::InputPlaceholder::Formula(f) => &f.token,
                ordinary_stage::InputPlaceholder::Rich(r) => &r.left,
            };
            parts.iter().enumerate().any(|(j, part)| i != j && part.contains(token))
        }) {
            BatchFailure::CrossedMarker.record(&mut error);
            continue;
        }
        let mut result = AppliedJob::parse(job, input, Ok(parts[i]), document, slot, None)?;
        if let Some(mut failure) = result.error.take() {
            if let BatchFailure::Measurement { fragment, .. } = &mut failure {
                *fragment = i + 1;
            }
            failure.record(&mut error);
        }
        parsed.push(result);
    }
    if error.is_none() && let Some(entry) = terms.missing_in_passage(&work.jobs, slots) {
        error = Some(BatchFailure::MissingGlossaryTerm(entry.clone()));
    }
    if let Some(reason) = error {
        for slot in slots {
            slot.output = None;
            if let Some(last) = slot.llm_translate_trackers.last_mut() {
                last.has_error = true;
                last.error_message = reason.code().to_owned();
                last.fallback_to_translate = retry_on_failure;
            }
        }
        return Ok(Err(reason));
    }
    Ok(Ok(parsed))
}

fn pages_and_jobs(
    document: &StylesAndFormulasIrDocument,
    root: &SharedContextRoot,
    translator: &Bound<'_, PyAny>,
    patterns: &ordinary_stage::PlaceholderPatterns,
    allow_rich: bool,
    min_text_length: usize,
    mapper: &FontMapperHandle,
    translate_references: bool,
) -> PyResult<(
    Vec<Vec<stage::ParagraphFacts>>,
    Vec<ordinary::Job>,
    Vec<usize>,
)> {
    let mut regex = RegexService {
        service: translator.clone(),
    };
    let (jobs, page_lengths, _) = ordinary::collect(
        document,
        root,
        translator,
        &mut regex,
        patterns,
        allow_rich,
        min_text_length,
        true,
        mapper,
        translate_references,
    )?;
    let mut pages = page_lengths
        .iter()
        .map(|length| vec![None; *length])
        .collect::<Vec<Vec<Option<stage::ParagraphFacts>>>>();
    for job in &jobs {
        let page = &document.pages()[job.page];
        let paragraph = &page.paragraphs()[job.paragraph];
        let (font_size, has_superscript) = if job.page == 0 {
            stage::byline_typography(paragraph.content(), page.styles())
        } else {
            (None, false)
        };
        pages[job.page][job.paragraph] = Some(stage::ParagraphFacts {
            debug_id: job.debug_id.clone(),
            unicode: job.unicode_present.then(|| job.text.clone()),
            layout_label: job.layout_label.clone(),
            cid: job.cid,
            pure_numeric: job.pure_numeric,
            placeholder_only: job.placeholder_only,
            invisible_metadata: job.invisible_metadata,
            box_x: paragraph.bounding_box().as_ref().map(|bounds| bounds.x),
            box_y2: job.box_y2,
            title: job.title_paragraph,
            font_size,
            has_superscript,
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
    let _native_mapper = &mapper.mapper;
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
    let formula = ordinary::legacy_pattern(&translator, "get_formular_placeholder")?;
    let left = ordinary::legacy_pattern(&translator, "get_rich_text_left_placeholder")?;
    let right = ordinary::legacy_pattern(&translator, "get_rich_text_right_placeholder")?;
    let patterns = ordinary_stage::PlaceholderPatterns {
        formula,
        rich_left: left,
        rich_right: right,
        inline_measurements: true,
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
    let (facts, mut jobs, page_lengths) = pages_and_jobs(
        &document,
        &root,
        &translator,
        &patterns,
        !disable_rich,
        min_length,
        mapper,
        config
            .getattr("translate_references")
            .and_then(|value| value.extract::<bool>())
            .unwrap_or(false),
    )?;
    let first_title = jobs.iter().find(|job| job.title_paragraph).map(|job| {
        (
            job.debug_id.clone().unwrap_or_default(),
            ordinary::title_hint_text(job.unicode_present.then(|| job.text.clone())),
        )
    });
    let cross_title = initial_first.or_else(|| first_title.clone());
    let cross_recent = initial_recent.or(first_title);
    let lang = config.getattr("lang_out")?.extract::<String>()?;
    let retry_unchanged = author_names::chinese(&lang)
        && !config.getattr("disable_same_text_fallback")?.extract::<bool>()?;
    let first_part = config.getattr("_capture_part_index")?.extract::<usize>()? == 0;
    let byline = if first_part
        && document
            .pages()
            .first()
            .is_some_and(|p| p.page_number().0 == 0)
    {
        facts.first().and_then(|page| {
            // Affiliation text is useful byline context even when excluded from requests.
            let mut context = page.clone();
            for (fact, paragraph) in context.iter_mut().zip(document.pages()[0].paragraphs()) {
                fact.unicode = paragraph.unicode().clone();
            }
            author_names::detect(&context, |index| jobs.get(index)?.input.as_ref())
        })
    } else {
        None
    };
    if let Some(group) = &byline {
        for (index, _) in &group.rows {
            jobs[*index].preserved = Some(PassthroughReason::AuthorLine);
        }
    }
    let plans = stage::plan_body_batches(&facts, min_length, byline.as_ref());
    let cross_page_pairs = plans
        .iter()
        .filter(|plan| plan.kind == stage::GroupKind::CrossPage)
        .flat_map(|plan| plan.paragraphs.windows(2))
        .filter(|pair| pair[0].page != pair[1].page)
        .map(|pair| [(pair[0].page, pair[0].index), (pair[1].page, pair[1].index)])
        .collect::<Vec<_>>();
    let mut regex = RegexService {
        service: translator.clone(),
    };
    ordinary::rebuild_cross_page_inputs(
        &document,
        &mut jobs,
        &cross_page_pairs,
        &translator,
        &mut regex,
        &patterns,
        !disable_rich,
        mapper,
    )?;
    let workers = config
        .getattr("pool_max_workers")?
        .extract::<usize>()?
        .max(1);
    let custom = config
        .getattr("custom_system_prompt")
        .ok()
        .and_then(|v| v.extract::<String>().ok());
    let formula_hints = config
        .getattr("add_formula_placehold_hint")
        .and_then(|v| v.extract::<bool>())
        .unwrap_or(false);
    let auto_extract = config
        .getattr("auto_extract_glossary")
        .and_then(|v| v.extract::<bool>())
        .unwrap_or(false);
    let translate_authors = author_names::chinese(&lang)
        && config
            .getattr("translate_author_names")
            .and_then(|value| value.extract::<bool>())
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
    let mut by_id = HashMap::new();
    for job in jobs {
        by_id.insert((job.page, job.paragraph), job);
    }
    let mut works = Vec::new();
    let mut tracking = stage::DocumentTracking::new(&page_lengths);
    let mut kind_offsets = HashMap::<stage::GroupKind, usize>::new();
    for batch in plans {
        let work_jobs = batch
            .paragraphs
            .iter()
            .filter_map(|id| by_id.get(&(id.page, id.index)).cloned())
            .collect::<Vec<_>>();
        let mut json_items = Vec::new();
        let mut glossary_sources = Vec::new();
        let mut skipped_count = 0;
        for job in &work_jobs {
            let Some(input) = &job.input else {
                skipped_count += 1;
                continue;
            };
            if input.text.chars().count() < min_length {
                skipped_count += 1;
                continue;
            }
            let label = job.layout_label.clone();
            let hint = formula_hints
                .then(|| ordinary::formula_hint(input))
                .flatten();
            glossary_sources.push(job.glossary_text(input));
            json_items.push((input.text.clone(), label, hint));
        }
        let joined = json_items.len() >= 2 && json_items.len() == work_jobs.len()
            && can_join_passage(&document, &facts, &batch, &work_jobs);
        let matching_text = glossary_sources.join(if joined { " " } else { "\n" });
        if joined {
            let rest = json_items.split_off(1);
            let (left, label, hint) = &mut json_items[0];
            *label = Some(if rest.len() > 1 {
                "cross_boundary_body"
            } else if batch.kind == stage::GroupKind::CrossPage {
                "cross_page_body"
            } else {
                "cross_column_body"
            }.into());
            for (marker, (right, _, _)) in batch.markers().into_iter().zip(rest) {
                append_fragment(left, &marker, &right);
            }
            if formula_hints {
                *hint = ordinary::formula_hints_for(work_jobs.iter().filter_map(|job| job.input.as_ref())
                    .flat_map(|input| input.placeholders.iter()));
            }
        }
        let has_list_items = json_items.iter().any(|(_, label, _)| is_list_item(label.as_deref()));
        let serialized = stage::batch_json(&json_items);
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
        let title = title_value.map(|(id, text)| (id.as_str(), text.as_str()));
        let local_title = local_title_value.map(|(id, text)| (id.as_str(), text.as_str()));
        let prompt = stage::render_batch_prompt(
            &roles,
            &lang,
            &serialized,
            &matching_text,
            title,
            local_title,
            &glossaries,
            has_list_items,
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
            flow: if joined { PassageFlow::Joined } else { PassageFlow::Separate { resent: false } },
        });
    }
    let planned = works
        .iter()
        .flat_map(|work| work.batch.paragraphs.iter().copied())
        .collect::<HashSet<_>>();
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
        root.clone(),
    ));
    let pool_b = Arc::new(TranslatorPoolPair::new(
        b_service,
        stage::STAGE_NAME,
        workers,
        root,
    ));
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
                let terms = TermCheck { glossaries: &glossaries, auto_name: &auto_name };
                let mut pending = VecDeque::from(works);
                let mut repairing = HashMap::<usize, PendingBatch>::new();
                let page_number = |index: usize| page_offset + u64::from(source_doc.pages()[index].page_number().0) + 1;
                let window = workers.saturating_mul(2);
                let mut batches_in_flight = 0;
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
                    while !requests.stopped() && batches_in_flight < window && tasks.len() < window.saturating_mul(2) {
                        let Some(work) = pending.pop_front() else { break };
                        flag.checkpoint()?;
                        if work.input_count == 0 {
                            if work.skipped_count > 0 {
                                progress
                                    .report(work.skipped_count as u64, None)
                                    .map_err(|e| e.into_python())?;
                            }
                            continue;
                        }
                        let req_flag = flag.clone();
                        let request = BodyRequest {
                            kind: "batch",
                            text: work.prompt.clone(),
                        };
                        let args = request.args(work.batch.token_count)?;
                        let pool = Arc::clone(&pool_a);
                        let requests = requests.clone();
                        batches_in_flight += 1;
                        tasks.spawn(async move {
                            let response = requests
                                .request(
                                    &pool,
                                    format!("llm-only:{}", work.batch.id),
                                    args,
                                    1_048_576 - work.batch.token_count as i64,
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
                            Ok(Completed::Batch(work, response))
                        });
                    }
                    let Some(joined) = tasks.join_next().await else {
                        break;
                    };
                    let (mut work, mut response) = match joined.map_err(py_error)?? {
                        Completed::Stopped => continue,
                        Completed::Batch(work, response) => {
                            batches_in_flight -= 1;
                            (work, response)
                        }
                        Completed::Authors(names) => {
                            *author_result = names;
                            progress
                                .report(author_count as u64, None)
                                .map_err(|e| e.into_python())?;
                            continue;
                        }
                        Completed::Done(repair, response) => {
                            let Repair { job, input, tracker, batch, pos, previous } = repair;
                            let slot = tracker.slot(&mut result_tracking);
                            if write_tracking {
                                slot.llm_translate_trackers.push(response.tracking());
                            }
                            let reply = response.raw.as_deref().ok_or(BatchFailure::RequestRejected);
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
                                for ((key, value), (old_key, old)) in result.parts.iter_mut().zip(previous.parts) {
                                    if *key == old_key && matches!(value, AppliedParagraph::Passthrough(_)) {
                                        *value = old;
                                    }
                                }
                            }
                            result.publish(source_doc, &mut applied, drafts.as_ref())?;
                            if accepted {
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
                    if let PassageFlow::Separate { resent } = &mut work.flow {
                        if response.can_resend && !*resent && !requests.stopped() {
                            log::warn!(target: "babeldoc.translation",
                                "batch={} stage=batch reason=http_400 resend=true", work.batch.id);
                            *resent = true;
                            pending.push_front(work);
                            continue;
                        }
                    } else {
                        let retry = matches!(work.flow, PassageFlow::Joined)
                            && (response.raw.is_some() || response.can_resend) && !requests.stopped();
                        match parse_joined_passage(&work, &response, source_doc, &mut result_tracking, write_tracking, retry, &terms)? {
                            Ok(parts) => {
                                for part in parts { part.publish(source_doc, &mut applied, drafts.as_ref())?; }
                                let repaired = matches!(work.flow, PassageFlow::Repair { .. });
                                if let PassageFlow::Repair { original_prompt } = work.flow {
                                    response.request.text = original_prompt;
                                }
                                if !response.hit || repaired {
                                    if !response.hit { counters_out.0.fetch_add(1, Ordering::Relaxed); }
                                    Python::attach(|py| response.commit(translator_service.bind(py)))?;
                                }
                            }
                            Err(failure) => {
                                let reason = failure.code();
                                log::warn!(target: "babeldoc.translation",
                                    "{} batch={} stage={:?} reason={reason} retry={retry}",
                                    BatchFailure::location(Some(&failure), &work.jobs[0], page_number), work.batch.id, work.batch.kind);
                                if retry {
                                    work.flow = PassageFlow::Repair { original_prompt: response.request.text };
                                    if !matches!(failure, BatchFailure::RequestRejected)
                                        && let Some(pos) = work.prompt.rfind("\n## Here is the input:\n") {
                                        let markers = work.batch.markers().join(" ");
                                        let correction = if let Some(instruction) = failure.repair_instruction() {
                                            format!("\n{instruction}\nCount fragments from 1, splitting at each break. Return one id with each break exactly once in order: {markers}. Translate both sides once, in source order. Keep clauses, markers, measurements and formulas on their source side of each break.")
                                        } else {
                                            format!("\nCorrect the boundary. Return one id with each of these breaks exactly once in order, inside the unfinished sentences: {markers}. Keep all markers and measurements on their source side, with text on both sides. Do not repeat the first clause.")
                                        };
                                        work.prompt.insert_str(pos, &correction);
                                    }
                                    pending.push_front(work);
                                    continue;
                                }
                                for job in &work.jobs {
                                    let key = (job.page, job.paragraph);
                                    let value = AppliedParagraph::Passthrough(PassthroughReason::NoTranslatedText);
                                    value.send_draft(drafts.as_ref(), key.0, key.1, &source_doc.pages()[key.0].paragraphs()[key.1])?;
                                    applied.insert(key, value);
                                }
                            }
                        }
                        progress.report(work.jobs.len() as u64, None).map_err(|e| e.into_python())?;
                        continue;
                    }
                    let mut outputs = response.batch_outputs(work.input_count);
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
                        if input.text.chars().count() < min_length {
                            progress.report(1, None).map_err(|e| e.into_python())?;
                            continue;
                        }
                        let (pos, text) = submitted.next().expect("one response slot per submitted input");
                        slot.multi_paragraph_id = Some(batch);
                        slot.multi_paragraph_index = Some(pos);
                        if write_tracking {
                            slot.llm_translate_trackers.push(response.tracking());
                        }
                        let reply = match &response.raw {
                            None => Err(BatchFailure::RequestRejected),
                            Some(_) => text.as_deref().ok_or(BatchFailure::Reply(OutputError::Unassigned)),
                        };
                        let previous = AppliedJob::parse(&job, &input, reply, source_doc, slot, Some(&terms))?;
                        let Some(issue) = &previous.error else {
                            if previous.restored {
                                log::info!(target: "babeldoc.translation",
                                    "page={} paragraph={} batch={batch} id={pos} stage=batch cache_hit={} repair=local_markers",
                                    page_number(job.page), job.paragraph + 1, response.hit);
                            }
                            previous.publish(source_doc, &mut applied, drafts.as_ref())?;
                            progress.report(1, None).map_err(|e| e.into_python())?;
                            continue;
                        };
                        // Preserve the original batch representation for structural repairs.
                        // The legacy missing-ID fallback can use a different placeholder map.
                        let retry = match issue {
                            _ if requests.stopped() => None,
                            BatchFailure::Reply(OutputError::Unassigned) => {
                                cacheable = false;
                                job.fallback_input.take().filter(|i| i.text.chars().count() >= min_length)
                            }
                            BatchFailure::Reply(OutputError::Unchanged { has_words }) if !retry_unchanged
                                || contains_han(&input.text)
                                || (!job.is_reference() && !has_words) => None,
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
                        *text = None;
                        if let Some(last) = slot.llm_translate_trackers.last_mut() {
                            last.fallback_to_translate = true;
                        }
                        slot.pdf_unicode = Some(job.tracker_unicode.clone());
                        slot.input = Some(input.text.clone());
                        slot.original_placeholders = input.original_tokens.clone();
                        slot.placeholders = ordinary::tracking_placeholders(&input);
                        let mut context = ordinary_stage::context_block(
                            work.title_context
                                .as_ref()
                                .map(|(id, t)| (id.as_str(), t.as_str())),
                            work.local_title_context
                                .as_ref()
                                .map(|(id, t)| (id.as_str(), t.as_str())),
                            formula_hints
                                .then(|| ordinary::formula_hint(&input))
                                .flatten()
                                .as_deref(),
                        );
                        if !matches!(issue, BatchFailure::Reply(OutputError::Unassigned)) {
                            context.push_str("\nPreserve every marker exactly once, including tags around spaces or punctuation and all bibliography fields. Keep quantities and units intact. Translate written-out counts as words.\n");
                        }
                        if let Some(instruction) = issue.repair_instruction() {
                            context.push_str(&instruction);
                            context.push('\n');
                        }
                        let single = BodyRequest {
                            kind: "llm-single",
                            text: ordinary_stage::render_prompt(
                                &roles,
                                &lang,
                                &ordinary_stage::glossary_block(job.glossary_text(&input), &glossaries),
                                &context,
                                &input.text,
                            ),
                        };
                        let pool = Arc::clone(&pool_b);
                        let requests = requests.clone();
                        let flag = flag.clone();
                        let fallback_calls = Arc::clone(&counters_out.1);
                        tasks.spawn(async move {
                            let value = match requests
                                .request(
                                    &pool,
                                    format!("fallback:{}:{}", job.page, job.paragraph),
                                    single.args(job.token_count)?,
                                    1_048_576 - job.token_count as i64,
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
                            Ok(Completed::Done(Repair { job, input, tracker, batch, pos, previous }, response))
                        });
                    }
                    if cacheable {
                        if outputs.iter().any(Option::is_none) {
                            repairing.insert(batch, PendingBatch { response, outputs });
                        } else if !response.hit {
                            counters_out.0.fetch_add(1, Ordering::Relaxed);
                            Python::attach(|py| response.commit(translator_service.bind(py)))?;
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
                let skip_reason = if let Some(err) = job.and_then(|j| {
                    j.missing_font_style
                        .as_ref()
                        .or(j.fallback_missing_font_style.as_ref())
                }) {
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
