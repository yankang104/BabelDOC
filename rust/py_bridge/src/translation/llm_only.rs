//! Native LLM-only batch planner and translator bridge over `StylesAndFormulasIrDocument`.
use super::{
    BodyRequest, BodyResponse,
    ordinary::{self, RegexService},
};
use crate::{
    callbacks::{self, CancelFlag, ProgressError, PythonService, Recorder},
    font_mapper::FontMapperHandle,
    translation_service::TranslatorPoolPair,
};
use babeldoc_ir::{
    IneligibleReason, ParagraphTranslationOutcome, PassthroughReason, SkipTranslationReason,
    StylesAndFormulasIrDocument, StylesAndFormulasParagraph, TranslationIrDocument,
    TranslationParagraph, TranslationParagraphContent, TranslationPath,
};
use babeldoc_pipeline_stages::{
    ProgressReporter,
    runtime::shared_context::SharedContextRoot,
    translation::{
        author_names::{self, Byline},
        glossary::{Glossary, normalize_source},
        llm_only as stage,
        ordinary::{
            self as ordinary_stage, build_passthrough_outcome, build_skipped_translation_outcome,
            build_translated_outcome, classify_passthrough_reason,
        },
        token_count::count_tokens,
    },
};
use pyo3::{prelude::*, types::PyTuple};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

#[derive(Clone)]
struct Work {
    batch: stage::BatchPlan,
    jobs: Vec<ordinary::Job>,
    prompt: String,
    title_context: Option<(String, String)>,
    local_title_context: Option<(String, String)>,
    inputs: Vec<String>,
    tracker_group: usize,
    skipped_count: usize,
}

#[derive(Clone)]
struct Output {
    job: ordinary::Job,
    input: ordinary_stage::TranslateInput,
    text: String,
    fallback: bool,
    fallback_prompt: Option<String>,
    tracker_kind: stage::GroupKind,
    tracker_group: usize,
    tracker_index: usize,
}

struct RequestOutputs {
    response: Option<BodyResponse>,
    items: Vec<Output>,
}

enum Completed {
    Batch(Work, Option<BodyResponse>),
    Invalid(usize, usize),
    Done(Option<RequestOutputs>),
    Authors(Vec<String>),
}

struct FallbackRequest {
    input: ordinary_stage::TranslateInput,
    text: String,
    formula_hint: Option<String>,
    paragraph_token_count: usize,
}

fn py_error(error: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(error.to_string())
}

#[derive(Clone)]
pub(crate) enum AppliedLlmParagraph {
    Translated {
        content: Vec<TranslationParagraphContent>,
        normalized_text: String,
        outcome: ParagraphTranslationOutcome,
    },
    Passthrough(PassthroughReason),
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_llm_output(
    src_para: &StylesAndFormulasParagraph,
    input: &ordinary_stage::TranslateInput,
    output_text: &str,
    fallback: bool,
    fallback_prompt: Option<String>,
    slot: &mut ordinary_stage::ParagraphTracking,
) -> PyResult<AppliedLlmParagraph> {
    let built = ordinary::parse_and_build_llm_output(
        src_para.content(),
        *src_para.style(),
        input,
        output_text,
    )?;
    let translation_unchanged =
        ordinary::response_matches_input(&built.normalized_text, &input.text);
    let placeholder_full_match = built.full_match || translation_unchanged;
    slot.output = Some(built.normalized_text.clone());
    slot.removed_hallucinated_placeholders = built.removed;
    if fallback {
        slot.llm_translate_trackers
            .push(ordinary_stage::LlmTracking {
                input: fallback_prompt.unwrap_or_default(),
                output: output_text.to_owned(),
                placeholder_full_match,
                ..Default::default()
            });
    } else if let Some(last) = slot.llm_translate_trackers.last_mut() {
        last.placeholder_full_match = placeholder_full_match;
    }
    if let Some(reason) = classify_passthrough_reason(
        &built.content,
        translation_unchanged,
        TranslationPath::LlmOnly,
    ) {
        Ok(AppliedLlmParagraph::Passthrough(reason))
    } else {
        let outcome =
            build_translated_outcome(src_para.content(), &built.content, TranslationPath::LlmOnly);
        Ok(AppliedLlmParagraph::Translated {
            content: built.content,
            normalized_text: built.normalized_text,
            outcome,
        })
    }
}

pub(crate) fn materialize_applied_paragraph(
    mut src_para: StylesAndFormulasParagraph,
    applied: AppliedLlmParagraph,
) -> TranslationParagraph {
    match applied {
        AppliedLlmParagraph::Translated {
            content,
            normalized_text,
            outcome,
        } => {
            let source_content =
                ordinary::sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
            let mut tr_para = src_para.into_translation(content, source_content, outcome);
            tr_para.set_unicode(Some(normalized_text));
            tr_para
        }
        AppliedLlmParagraph::Passthrough(reason) => {
            let outcome = build_passthrough_outcome(src_para.content(), reason);
            let content =
                ordinary::sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
            src_para.into_translation(content, Vec::new(), outcome)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_group(
    group: RequestOutputs,
    document: &StylesAndFormulasIrDocument,
    result_tracking: &mut stage::DocumentTracking,
    applied_by_id: &mut HashMap<(usize, usize), AppliedLlmParagraph>,
    drafts: Option<&std::sync::mpsc::SyncSender<(usize, usize, TranslationParagraph)>>,
    translator: &Py<PyAny>,
    accepted_batches: &AtomicUsize,
) -> PyResult<()> {
    let mut accepted = true;
    for output in group.items {
        let slot = match output.tracker_kind {
            stage::GroupKind::Page => {
                &mut result_tracking.page[output.tracker_group].paragraph[output.job.paragraph]
            }
            stage::GroupKind::CrossPage => {
                &mut result_tracking.cross_page[output.tracker_group].paragraph
                    [output.tracker_index]
            }
            stage::GroupKind::CrossColumn => {
                &mut result_tracking.cross_column[output.tracker_group].paragraph
                    [output.tracker_index]
            }
        };
        for (page, paragraph, input, text) in
            ordinary::expanded_job_output(&output.job, &output.input, &output.text)?
        {
            let src_para = &document.pages()[page].paragraphs()[paragraph];
            let applied = apply_llm_output(
                src_para,
                &input,
                &text,
                output.fallback,
                output.fallback_prompt.clone(),
                slot,
            )?;
            if let Some(sender) = drafts
                && matches!(applied, AppliedLlmParagraph::Translated { .. })
            {
                let draft = materialize_applied_paragraph(src_para.clone(), applied.clone());
                sender
                    .send((page, paragraph, draft))
                    .map_err(|_| py_error("Draft typesetting worker stopped"))?;
            }
            accepted &= matches!(applied, AppliedLlmParagraph::Translated { .. });
            applied_by_id.insert((page, paragraph), applied);
        }
    }
    if accepted && let Some(response) = group.response {
        if response.request.kind == "batch" && !response.hit {
            accepted_batches.fetch_add(1, Ordering::Relaxed);
        }
        if !response.hit {
            Python::attach(|py| response.commit(translator.bind(py)))?;
        }
    }
    Ok(())
}

fn fallback_request(
    job: &ordinary::Job,
    include_formula_hint: bool,
    batch_failed: bool,
) -> Option<FallbackRequest> {
    let input = job.fallback_input.clone()?;
    let paragraph_token_text = if batch_failed {
        &job.tracker_unicode
    } else {
        &job.text
    };
    Some(FallbackRequest {
        text: input.text.clone(),
        formula_hint: include_formula_hint
            .then(|| ordinary::formula_hint(&input))
            .flatten(),
        // A batch-level exception restores paragraph.unicode before counting;
        // an item-level response fallback counts it before the restore.
        paragraph_token_count: count_tokens(paragraph_token_text),
        input,
    })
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

fn role_block(custom_prompt: Option<&str>, lang_out: &str) -> String {
    if let Some(prompt) = custom_prompt.filter(|value| !value.trim().is_empty()) {
        let mut value = prompt.trim().to_owned();
        if !value.contains("Follow all rules strictly.") {
            if !value.ends_with('\n') {
                value.push('\n');
            }
            value.push_str("Follow all rules strictly.");
        }
        value
    } else {
        format!(
            "You are a professional {lang_out} native translator who needs to fluently translate text into {lang_out}.\n\nFollow all rules strictly."
        )
    }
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
    drafts: Option<std::sync::mpsc::SyncSender<(usize, usize, TranslationParagraph)>>,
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
    translator.call_method0("probe_il_translator")?;
    let formula = ordinary::legacy_pattern(&translator, "get_formular_placeholder")?;
    let left = ordinary::legacy_pattern(&translator, "get_rich_text_left_placeholder")?;
    let right = ordinary::legacy_pattern(&translator, "get_rich_text_right_placeholder")?;
    let patterns = ordinary_stage::PlaceholderPatterns {
        formula,
        rich_left: left,
        rich_right: right,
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
    let disable_same_text_fallback = config
        .getattr("disable_same_text_fallback")?
        .extract::<bool>()?;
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
        .filter_map(|plan| match plan.paragraphs.as_slice() {
            [left, right] => Some([(left.page, left.index), (right.page, right.index)]),
            _ => None,
        })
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
    let (author_request, keep_original) = byline
        .as_ref()
        .filter(|_| translate_authors)
        .map(|group| author_args(py, group, &lang, &glossaries, &root.unique_name()))
        .transpose()?
        .map(|(args, keep)| (Some(args), keep))
        .unwrap_or_default();
    let author_count = if author_request.is_some() {
        byline.as_ref().map_or(0, |g| g.rows.len())
    } else {
        0
    };
    let roles = role_block(custom.as_deref(), &lang);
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
        let mut inputs = Vec::new();
        let mut json_items = Vec::new();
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
            inputs.push(input.text.clone());
            json_items.push((input.text.clone(), label, hint));
        }
        let serialized = stage::batch_json(&json_items, formula_hints);
        let matching_text = json_items
            .iter()
            .map(|(input, _, _)| input.as_str())
            .collect::<Vec<_>>()
            .join("\n");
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
            inputs,
            tracker_group: group,
            skipped_count,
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
                let mut pending = works.into_iter();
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
                    // One damaged batch can produce several repairs. Give them
                    // a separate window before backpressure reaches new batches.
                    while batches_in_flight < window && tasks.len() < window.saturating_mul(2) {
                        let Some(work) = pending.next() else { break };
                        flag.checkpoint()?;
                        if work.inputs.is_empty() {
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
                        let args = request.args(work.batch.token_count, false)?;
                        let pool = Arc::clone(&pool_a);
                        batches_in_flight += 1;
                        tasks.spawn(async move {
                            let response = pool
                                .request(
                                    "request_body",
                                    format!("llm-only:{}", work.batch.id),
                                    args,
                                    None,
                                    1_048_576 - work.batch.token_count as i64,
                                    move || !req_flag.is_cancelled(),
                                )
                                .await;
                            let response = match response {
                                Ok(Some(value)) => Some(request.response(value)?),
                                Ok(None) => None,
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
                    let (work, response) = match joined.map_err(py_error)?? {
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
                        Completed::Invalid(page, paragraph) => {
                            let reason = PassthroughReason::Failed {
                                failure: babeldoc_ir::TranslationFailureKind::TranslatorError {
                                    path: TranslationPath::LlmOnly,
                                    error:
                                        "Translation failed data or marker validation after repair"
                                            .into(),
                                },
                            };
                            applied.insert(
                                (page, paragraph),
                                AppliedLlmParagraph::Passthrough(reason),
                            );
                            continue;
                        }
                        Completed::Done(group) => {
                            if let Some(group) = group {
                                apply_group(
                                    group,
                                    source_doc,
                                    &mut result_tracking,
                                    &mut applied,
                                    drafts.as_ref(),
                                    &translator_service,
                                    &counters_out.0,
                                )?;
                            }
                            continue;
                        }
                    };
                    let inputs = &work.inputs;
                    let Some(response) = response else { continue };
                    let parsed = stage::interpret_response(
                        response.raw.trim(),
                        inputs,
                        disable_same_text_fallback,
                    );
                    let mut batch_outputs = Vec::new();
                    let group_index = work.tracker_group;
                    let mut item_outputs = Vec::new();
                    for item in parsed.items {
                        item_outputs.push((item.id, item.output));
                    }
                    let llm_error = parsed.error;
                    let fallback_errors = parsed.fallback_errors;
                    let mut fallback_indices = parsed.fallback_indices;
                    let mut input_position = 0usize;
                    for (tracker_index, id) in work.batch.paragraphs.iter().enumerate() {
                        let Some(job) = work
                            .jobs
                            .iter()
                            .find(|job| job.page == id.page && job.paragraph == id.index)
                            .cloned()
                        else {
                            continue;
                        };
                        let Some(input) = job.input.clone() else {
                            progress.report(1, None).map_err(|e| e.into_python())?;
                            continue;
                        };
                        if input.text.chars().count() < min_length {
                            let slot = match work.batch.kind {
                                stage::GroupKind::Page => {
                                    &mut result_tracking.page[id.page].paragraph[id.index]
                                }
                                stage::GroupKind::CrossPage => {
                                    &mut result_tracking.cross_page[work.tracker_group].paragraph
                                        [tracker_index]
                                }
                                stage::GroupKind::CrossColumn => {
                                    &mut result_tracking.cross_column[work.tracker_group].paragraph
                                        [tracker_index]
                                }
                            };
                            slot.pdf_unicode = Some(job.text.clone());
                            slot.input = Some(input.text.clone());
                            slot.original_placeholders = input.original_tokens.clone();
                            slot.placeholders = ordinary::tracking_placeholders(&input);
                            progress.report(1, None).map_err(|e| e.into_python())?;
                            continue;
                        }
                        let pos = input_position;
                        input_position += 1;
                        let (tracker_kind, tracker_group) =
                            if work.batch.kind == stage::GroupKind::Page {
                                (work.batch.kind, id.page)
                            } else {
                                (work.batch.kind, group_index)
                            };
                        let slot = match tracker_kind {
                            stage::GroupKind::Page => {
                                &mut result_tracking.page[tracker_group].paragraph[id.index]
                            }
                            stage::GroupKind::CrossPage => {
                                &mut result_tracking.cross_page[tracker_group].paragraph
                                    [tracker_index]
                            }
                            stage::GroupKind::CrossColumn => {
                                &mut result_tracking.cross_column[tracker_group].paragraph
                                    [tracker_index]
                            }
                        };
                        if slot.input.is_none() {
                            slot.pdf_unicode = Some(job.text.clone());
                            slot.input = Some(input.text.clone());
                            slot.original_placeholders = input.original_tokens.clone();
                            slot.placeholders = ordinary::tracking_placeholders(&input);
                            slot.multi_paragraph_id = Some(work.batch.id);
                            slot.multi_paragraph_index = Some(pos);
                            let mut llm_tracker = ordinary_stage::LlmTracking {
                                input: work.prompt.clone(),
                                output: response.raw.clone(),
                                ..Default::default()
                            };
                            if let Some(error) = &llm_error {
                                llm_tracker.has_error = true;
                                llm_tracker.error_message =
                                    format!("Error {error} during translation. try fallback");
                                llm_tracker.fallback_to_translate = true;
                            } else if let Some((_, error, full_match)) =
                                fallback_errors.iter().find(|(index, _, _)| *index == pos)
                            {
                                llm_tracker.has_error = true;
                                llm_tracker.error_message = error.clone();
                                llm_tracker.placeholder_full_match = *full_match;
                                llm_tracker.fallback_to_translate = true;
                            } else if fallback_indices.contains(&pos) {
                                llm_tracker.fallback_to_translate = true;
                            }
                            slot.llm_translate_trackers.push(llm_tracker);
                        }
                        let matching_outputs = item_outputs
                            .iter()
                            .filter(|(index, _)| *index == pos)
                            .map(|(_, text)| text.clone())
                            .collect::<Vec<_>>();
                        for text in matching_outputs {
                            let normalized = ordinary_stage::normalize_response_punctuation(&text);
                            if ordinary_stage::parse_output(&input, &normalized).is_none()
                                || (job.is_reference()
                                    && ordinary::expanded_job_output(&job, &input, &text).is_err())
                            {
                                if let Some(last) = slot.llm_translate_trackers.last_mut() {
                                    last.has_error = true;
                                    last.error_message =
                                        "Source data or formatting markers changed".into();
                                    last.fallback_to_translate = true;
                                }
                                if !fallback_indices.contains(&pos) {
                                    fallback_indices.push(pos);
                                }
                                continue;
                            }
                            batch_outputs.push(Output {
                                job: job.clone(),
                                input: input.clone(),
                                text,
                                fallback: false,
                                fallback_prompt: None,
                                tracker_kind,
                                tracker_group,
                                tracker_index,
                            });
                            progress.report(1, None).map_err(|e| e.into_python())?;
                        }
                        let fallback_times = fallback_indices
                            .iter()
                            .filter(|index| **index == pos)
                            .count();
                        if fallback_times > 0 {
                            slot.pdf_unicode = Some(job.tracker_unicode.clone());
                            if let Some(fallback_input) = &job.fallback_input {
                                slot.input = Some(fallback_input.text.clone());
                                slot.original_placeholders = fallback_input.original_tokens.clone();
                                slot.placeholders = ordinary::tracking_placeholders(fallback_input);
                            }
                        }
                        for _ in 0..fallback_times {
                            let Some(request) =
                                fallback_request(&job, formula_hints, llm_error.is_some())
                            else {
                                progress.report(1, None).map_err(|e| e.into_python())?;
                                continue;
                            };
                            let text = request.text.clone();
                            if text.chars().count() < min_length {
                                progress.report(1, None).map_err(|e| e.into_python())?;
                                continue;
                            }
                            let (fallback_title, fallback_local) = (
                                work.title_context.as_ref(),
                                work.local_title_context.as_ref(),
                            );
                            let context = ordinary_stage::context_block(
                                fallback_title.map(|(id, t)| (id.as_str(), t.as_str())),
                                fallback_local.map(|(id, t)| (id.as_str(), t.as_str())),
                                request.formula_hint.as_deref(),
                            );
                            let prompt = ordinary_stage::render_prompt(
                                &roles,
                                &lang,
                                &ordinary_stage::glossary_block(&text, &glossaries),
                                &context,
                                &text,
                            );
                            let fallback_token_count = request.paragraph_token_count;
                            let single = BodyRequest {
                                kind: "llm-single",
                                text: prompt,
                            };
                            let pool = Arc::clone(&pool_b);
                            let flag = flag.clone();
                            let p = progress.clone();
                            let job_id = format!("fallback:{}:{}", job.page, job.paragraph);
                            let job_for_task = job.clone();
                            let input_for_task = request.input;
                            let indices = (tracker_kind, tracker_group, tracker_index);
                            let fallback_calls = Arc::clone(&counters_out.1);
                            tasks.spawn(async move {
                                let mut request = single;
                                for repair in [false, true] {
                                    let args = request.args(fallback_token_count, repair)?;
                                    let id = if repair {
                                        format!("{job_id}:repair")
                                    } else {
                                        job_id.clone()
                                    };
                                    let value = match pool
                                        .request(
                                            "request_body",
                                            id,
                                            args,
                                            None,
                                            1_048_576 - fallback_token_count as i64,
                                            || !flag.is_cancelled(),
                                        )
                                        .await
                                    {
                                        Ok(Some(value)) => value,
                                        Ok(None) => return Ok(Completed::Done(None)),
                                        Err(callbacks::CallbackError::Python(error)) => {
                                            return Err(error);
                                        }
                                        Err(callbacks::CallbackError::Bridge(error)) => {
                                            return Err(py_error(error));
                                        }
                                    };
                                    let response = request.response(value)?;
                                    if !repair && !response.hit {
                                        fallback_calls.fetch_add(1, Ordering::Relaxed);
                                    }
                                    let normalized = ordinary_stage::normalize_response_punctuation(
                                        &response.raw,
                                    );
                                    if ordinary_stage::parse_output(&input_for_task, &normalized)
                                        .is_some()
                                        && (!job_for_task.is_reference()
                                            || ordinary::expanded_job_output(
                                                &job_for_task,
                                                &input_for_task,
                                                &normalized,
                                            )
                                            .is_ok())
                                    {
                                        p.report(1, None).map_err(|e| e.into_python())?;
                                        let item = Output {
                                            job: job_for_task,
                                            input: input_for_task,
                                            text: response.raw.clone(),
                                            fallback: true,
                                            fallback_prompt: Some(response.request.text.clone()),
                                            tracker_kind: indices.0,
                                            tracker_group: indices.1,
                                            tracker_index: indices.2,
                                        };
                                        return Ok(Completed::Done(Some(RequestOutputs {
                                            response: Some(response),
                                            items: vec![item],
                                        })));
                                    }
                                    if repair {
                                        p.report(1, None).map_err(|e| e.into_python())?;
                                        return Ok(Completed::Invalid(
                                            job_for_task.page,
                                            job_for_task.paragraph,
                                        ));
                                    }
                                    request = response.request;
                                }
                                unreachable!()
                            });
                        }
                    }
                    if !response.hit {
                        counters_out.2.fetch_add(1, Ordering::Relaxed);
                    }
                    apply_group(
                        RequestOutputs {
                            response: fallback_indices.is_empty().then_some(response),
                            items: batch_outputs,
                        },
                        source_doc,
                        &mut result_tracking,
                        &mut applied,
                        drafts.as_ref(),
                        &translator_service,
                        &counters_out.0,
                    )?;
                }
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
                    AppliedLlmParagraph::Passthrough(PassthroughReason::NoTranslatedText),
                );
                continue;
            };
            slot.pdf_unicode = source.unicode().clone();
            slot.input = Some(input.text.clone());
            slot.placeholders = ordinary::tracking_placeholders(input);
            let mut applied = apply_llm_output(source, input, &row.text, false, None, slot)?;
            if let AppliedLlmParagraph::Translated {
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
                        ordinary::sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                    out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                    continue;
                }
                if job.is_some_and(|j| j.invisible_metadata) {
                    let outcome = build_passthrough_outcome(
                        src_para.content(),
                        PassthroughReason::InvisibleMetadata,
                    );
                    let content =
                        ordinary::sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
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
                    ordinary::sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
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
            .map(ordinary::sf_char_to_tr_char)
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
