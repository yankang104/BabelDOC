//! Native LLM-only batch planner and translator bridge over `StylesAndFormulasIrDocument`.
mod measure;
mod passage;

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
        math_request::{MathRequest, ReadOnlyMath, context_tokens},
        ordinary::{
            self as ordinary_stage, OutputError, build_passthrough_outcome, build_skipped_translation_outcome,
        },
        pagination::PaginationError,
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
    Separate,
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
    allow_resend: bool,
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
            Self::Reply(OutputError::MissingFormula) => Some("The previous reply omitted a protected value. Copy each complete protected span from this item exactly once, preserving its ID and contents. Keep every occurrence even when values match.".into()),
            Self::Reply(OutputError::InvalidDisplayPosition) => Some("Keep each <eq/> between its original clauses. Preserve the text and protected values on each side. A final <eq/> must remain at the end of its item.".into()),
            Self::Reply(OutputError::DuplicateMarker | OutputError::InvalidStyle) => Some("The previous reply repeated or damaged a marker. Use each source ID exactly once. Keep each styled phrase in one complete pair of tags. Leave unstyled text outside those tags.".into()),
            Self::Reply(OutputError::DuplicateInlineValue) => Some("The previous reply repeated a protected value outside its tags. Use only the complete protected span for that occurrence.".into()),
            Self::Reply(OutputError::DuplicateChineseParticle) => Some("The previous reply repeated the same Chinese grammatical particle. Translate the sentence naturally and use each grammatical particle only where needed.".into()),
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
            let (mut applied, failure) = apply_output(src, input, text.as_deref(), TranslationPath::LlmOnly, slot)?;
            if let AppliedParagraph::Translated { text: accepted, .. } = &applied {
                if !job.is_reference() && text.as_deref() != Some(accepted) {
                    corrected = Some(accepted.clone());
                }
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
    )?;
    for (page_index, page) in document.pages().iter().enumerate() {
        let selection_page_number =
            page_offset + u64::from(page.page_number().0) + 1;
        let unselected_page_before = selection_page_number > 1
            && !config
                .call_method1("should_translate_source_page", (selection_page_number - 1,))?
                .extract::<bool>()?;
        let unselected_page_after = !config
            .call_method1("should_translate_source_page", (selection_page_number + 1,))?
            .extract::<bool>()?;
        stage::mark_selection_edges(&mut facts[page_index], unselected_page_before, unselected_page_after);
    }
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
    let translate_authors = author_names::chinese(&lang)
        && config
            .getattr("translate_author_names")
            .and_then(|value| value.extract::<bool>())
            .unwrap_or(false);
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
    let plans = stage::plan_body_batches(&facts, min_length, byline.as_ref());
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
    let mut by_id = HashMap::new();
    for job in jobs {
        by_id.insert((job.page, job.paragraph), job);
    }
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
            if !joined && input.text.chars().count() < min_length {
                skipped_count += 1;
                continue;
            }
            let label = job.layout_label.clone();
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
                    job.input.as_ref().is_some_and(|input| input.text.chars().count() >= min_length)
                }).map(|job| job.token_count).sum();
                PassageFlow::Separate
            }
        };
        let has_list_items = json_items.iter().any(|item| is_list_item(item.layout_label.as_deref()));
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
        // A title already in this batch must not be copied into the hints in
        // unmarked form. The same filtered context is used for local retries.
        let outside_batch = |hint: &&(String, String)| !work_jobs.iter().any(|job| {
            job.input.is_some() && (job.debug_id.as_ref() == Some(&hint.0) || job.text == hint.1)
        });
        let title_value = title_value.filter(outside_batch);
        let local_title_value = local_title_value.filter(outside_batch);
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
            allow_resend: true,
            flow,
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
                        let Some(mut work) = pending.pop_front() else { break };
                        flag.checkpoint()?;
                        if work.input_count == 0 {
                            if let PassageFlow::Planned(plan) = &mut work.flow {
                                let context = passage::PassageContext {
                                    jobs: &work.jobs,
                                    document: source_doc,
                                    batch: &work.batch,
                                    tracker_group: work.tracker_group,
                                    terms: &terms,
                                    write_tracking,
                                    mapper: native_mapper,
                                    lang: &lang,
                                    page_offset,
                                    retry_unchanged,
                                };
                                for result in plan.preserve_unsubmitted(
                                    &context,
                                    &mut result_tracking,
                                )? {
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
                    let (mut work, response) = match joined.map_err(py_error)?? {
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
                        Completed::Done(repair, mut response) => {
                            let Repair { job, input, tracker, batch, pos, previous, request } = repair;
                            let slot = tracker.slot(&mut result_tracking);
                            if write_tracking {
                                slot.llm_translate_trackers.push(response.tracking());
                            }
                            let read_only = ReadOnlyMath::from_contexts(request.context.as_ref());
                            let reply = response.raw.as_deref().ok_or(BatchFailure::RequestRejected)
                                .and_then(|text| read_only.check(&input, text).map(|()| text).map_err(BatchFailure::Reply));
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
                    if response.can_resend && work.allow_resend && !requests.stopped() {
                        log::warn!(target: "babeldoc.translation",
                            "batch={} stage=batch reason=http_400 resend=true module=transport", work.batch.id);
                        work.allow_resend = false;
                        pending.push_front(work);
                        continue;
                    }
                    if let PassageFlow::Planned(plan) = &mut work.flow {
                        let context = passage::PassageContext {
                            jobs: &work.jobs, document: source_doc, batch: &work.batch,
                            tracker_group: work.tracker_group, terms: &terms, write_tracking,
                            mapper: native_mapper, lang: &lang, page_offset, retry_unchanged,
                        };
                        match plan.receive(&context, &mut result_tracking, &response, requests.stopped())? {
                            passage::Decision::Retry(prompt) => {
                                work.prompt = prompt;
                                work.batch.token_count = plan.pending_tokens();
                                work.allow_resend = false;
                                pending.push_front(work);
                                continue;
                            }
                            passage::Decision::Publish { results, accepted } => {
                                let passage_drafts = drafts.as_ref().filter(|_| !plan.moved_formulas());
                                for result in results {
                                    result.publish(source_doc, &mut applied, passage_drafts)?;
                                }
                                if accepted && (!response.hit || plan.repaired()) {
                                    if !response.hit { counters_out.0.fetch_add(1, Ordering::Relaxed); }
                                    plan.cache(response).finish(&translator_service)?;
                                }
                            }
                        }
                        progress.report(work.jobs.len() as u64, None).map_err(|error| error.into_python())?;
                        continue;
                    }
                    let mut outputs = response.batch_outputs(work.input_count);
                    let read_only = ReadOnlyMath::from_contexts(work.jobs.iter().filter_map(|job| job.math_context.as_ref()));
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
                        }.and_then(|output| {
                            read_only.check(&input, output).map_err(BatchFailure::Reply)?;
                            Ok(output)
                        });
                        let mut previous = AppliedJob::parse(&job, &input, reply, source_doc, slot, Some(&terms))?;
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
                                &roles,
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
                            Ok(Completed::Done(Repair { job, input, tracker, batch, pos, previous, request }, response))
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
