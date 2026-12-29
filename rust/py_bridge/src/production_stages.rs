use crate::callbacks::{CancelFlag, ProgressError, ProgressRun, PythonProgress};
use crate::font_mapper::FontMapperHandle;
use babeldoc_ir::{
    AddDebugInformationIrDocument, LayoutParserIrDocument, ParagraphFinderIrDocument,
    StylesAndFormulasIrDocument, TranslationIrDocument, TranslationParagraph, TypesettingIrDocument,
};
use babeldoc_pipeline_stages::font_mapper::SourceFontStyle;
use babeldoc_pipeline_stages::stages::paragraph_finder_inputs::{
    ParagraphFinderConfig, ParagraphFinderInputs, RandomDebugIdSource,
};
use babeldoc_pipeline_stages::stages::styles_and_formulas_config::StylesAndFormulasConfig;
use babeldoc_pipeline_stages::stages::typesetting::Typesetting;
use babeldoc_pipeline_stages::{StageContext, StageError};
use pyo3::prelude::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
use std::time::{Duration, Instant};

struct ProgressAdapter(PythonProgress);
impl babeldoc_pipeline_stages::ProgressReporter for ProgressAdapter {
    type Error = StageError;
    fn report(&self, amount: u64, total: Option<u64>) -> Result<(), Self::Error> {
        self.0.report(amount, total).map_err(progress_error)
    }
    fn checkpoint(&self) -> Result<(), Self::Error> {
        self.0.checkpoint().map_err(progress_error)
    }
}

fn progress_error(error: ProgressError) -> StageError {
    match error {
        ProgressError::Cancelled => StageError::Cancelled,
        other => StageError::Failed(other.into_python().to_string()),
    }
}

fn finish_stage(progress: &PythonProgress, result: Result<(), StageError>) -> PyResult<()> {
    let error = result.err();
    let error = error.map(|error| {
        let python_error = Python::attach(|py| crate::stage_error::to_python(py, &error));
        ProgressError::from(python_error)
    });
    progress.end(error).map_err(ProgressError::into_python)
}

fn finish_pattern_stage<T>(
    progress: &PythonProgress,
    result: Result<T, StageError>,
    matcher: Option<&crate::formula_patterns::PythonFormulaMatcher>,
) -> PyResult<T> {
    if let Some(error) = matcher.and_then(|m| m.take_error()) {
        return match progress.end(Some(ProgressError::from(error))) {
            Ok(()) => unreachable!("progress.end(Some(...)) always propagates error"),
            Err(err) => Err(err.into_python()),
        };
    }
    match result {
        Ok(value) => {
            progress.end(None).map_err(ProgressError::into_python)?;
            Ok(value)
        }
        Err(error) => {
            finish_stage(progress, Err(error))?;
            unreachable!("finish_stage(Err) always returns Err")
        }
    }
}

fn field<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value.get(name)
}
fn original_crops(config: &Value) -> PyResult<HashMap<u32, [f64; 4]>> {
    field(config, "original_crops")
        .map(serde::Deserialize::deserialize)
        .transpose()
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(format!("invalid original_crops: {error}")))
        .map(Option::unwrap_or_default)
}
fn bool_field(value: &Value, name: &str, default: bool) -> bool {
    field(value, name)
        .and_then(Value::as_bool)
        .unwrap_or(default)
}
fn string_set(value: &Value, name: &str) -> PyResult<Option<BTreeSet<String>>> {
    let Some(values) = field(value, name).and_then(Value::as_array) else {
        return Ok(None);
    };
    values
        .iter()
        .map(|value| {
            value.as_str().map(str::to_owned).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("{name} must contain strings"))
            })
        })
        .collect::<PyResult<BTreeSet<_>>>()
        .map(Some)
}

fn start(
    progress: &ProgressRun,
    monitor: &Py<PyAny>,
    name: &str,
    total: u64,
) -> PyResult<(PythonProgress, ProgressAdapter)> {
    let progress = progress
        .start(
            Python::attach(|py| monitor.clone_ref(py)),
            name,
            total,
            Duration::from_millis(100),
        )
        .map_err(ProgressError::into_python)?;
    Ok((progress.clone(), ProgressAdapter(progress)))
}

pub fn paragraph_finder(
    document: LayoutParserIrDocument,
    config: &Value,
    is_ocr_on: bool,
    mapper: &FontMapperHandle,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<ParagraphFinderIrDocument> {
    let total = document.pages().len() as u64;
    let mut run = ProgressRun::new()?;
    let (progress, mut reporter) = start(&run, &monitor, "Parse Paragraphs", total)?;
    let formula_font_pattern_hits = string_set(config, "formula_font_pattern_hits")?;
    let matcher = crate::formula_patterns::PythonFormulaMatcher::from_config(config);
    let cfg = ParagraphFinderConfig {
        page_offset: field(config, "page_offset").and_then(Value::as_u64).unwrap_or(0),
        original_crops: original_crops(config)?,
        outline_titles: field(config, "outline_titles")
            .map(serde::Deserialize::deserialize)
            .transpose()
            .map_err(|error| pyo3::exceptions::PyValueError::new_err(format!("invalid outline_titles: {error}")))?
            .unwrap_or_default(),
        split_byline: field(config, "lang_out").and_then(Value::as_str)
            .is_some_and(babeldoc_pipeline_stages::translation::author_names::chinese),
        preserve_table_text: !bool_field(config, "translate_table_text", true),
        formula_matcher: Some(matcher.clone()),
        debug: bool_field(config, "debug", false),
        merge_alternating_line_numbers: field(config, "merge_alternating_line_numbers")
            .and_then(Value::as_bool),
        split_short_lines: bool_field(config, "split_short_lines", false),
        short_line_split_factor: field(config, "short_line_split_factor")
            .and_then(Value::as_f64)
            .unwrap_or(0.8),
        formula_font_pattern_hits,
        is_ocr_on,
    };
    let mut ids = RandomDebugIdSource;
    let mut inputs = ParagraphFinderInputs {
        config: &cfg,
        font_mapper: &mapper.mapper,
        debug_ids: &mut ids,
    };
    let mut context = StageContext::new(cancellation, &mut reporter);
    let result = babeldoc_pipeline_stages::stages::paragraph_finder::process_with(
        &mut inputs,
        document,
        &mut context,
    );
    let next = finish_pattern_stage(&progress, result, Some(matcher.as_ref()))?;
    run.close()?;
    Ok(next)
}

pub fn styles_and_formulas(
    document: ParagraphFinderIrDocument,
    config: &Value,
    previous_page_body: Option<String>,
    mapper: &FontMapperHandle,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<StylesAndFormulasIrDocument> {
    let total = document.pages().len() as u64;
    let mut run = ProgressRun::new()?;
    let (progress, mut reporter) = start(&run, &monitor, "Parse Formulas and Styles", total)?;
    let config_fields = field(config, "config_fields").unwrap_or(config);
    let font_pattern_hits = string_set(config, "font_pattern_hits")?;
    let character_pattern_hits = field(config, "character_pattern_hits")
        .and_then(Value::as_object)
        .map(|values| {
            values
                .iter()
                .map(|(key, value)| {
                    value
                        .as_bool()
                        .map(|value| (key.clone(), value))
                        .ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(
                                "character_pattern_hits values must be bool",
                            )
                        })
                })
                .collect::<PyResult<BTreeMap<_, _>>>()
        })
        .transpose()?;
    let matcher = crate::formula_patterns::PythonFormulaMatcher::from_config(config_fields);
    let cfg = StylesAndFormulasConfig {
        previous_page_body,
        link_uris: field(config, "link_uris")
            .map(serde::Deserialize::deserialize)
            .transpose()
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
            .unwrap_or_default(),
        formula_matcher: Some(matcher.clone()),
        font_mapper: mapper.mapper.clone(),
        character_pattern_hits,
        font_pattern_hits,
        skip_formula_offset_calculation: bool_field(
            config_fields,
            "skip_formula_offset_calculation",
            false,
        ),
        remove_non_formula_lines: bool_field(config_fields, "remove_non_formula_lines", false),
        figure_table_protection_threshold: field(
            config_fields,
            "figure_table_protection_threshold",
        )
        .and_then(Value::as_f64),
        non_formula_line_iou_threshold: field(config_fields, "non_formula_line_iou_threshold")
            .and_then(Value::as_f64),
    };
    let mut context = StageContext::new(cancellation, &mut reporter);
    let result =
        babeldoc_pipeline_stages::stages::styles_and_formulas::process(&cfg, document, &mut context);
    let next = finish_pattern_stage(&progress, result, Some(matcher.as_ref()))?;
    run.close()?;
    Ok(next)
}

pub fn add_debug_information(
    document: TranslationIrDocument,
    debug: bool,
) -> PyResult<AddDebugInformationIrDocument> {
    babeldoc_pipeline_stages::stages::add_debug_information::process(debug, document)
        .map_err(|error| Python::attach(|py| crate::stage_error::to_python(py, &error)))
}

pub fn build_typesetting_stage(
    config: &Value,
    mapper: &FontMapperHandle,
) -> PyResult<Typesetting> {
    let fields = field(config, "config_fields").unwrap_or(config);
    let mut styles = HashMap::new();
    if let Some(values) = field(config, "font_source_styles").and_then(Value::as_object) {
        for (id, value) in values {
            let read = |key: &str| {
                value.get(key).and_then(Value::as_bool).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "missing font source style {id}.{key}"
                    ))
                })
            };
            styles.insert(
                id.clone(),
                SourceFontStyle {
                    bold: read("bold")?,
                    italic: read("italic")?,
                    monospaced: read("monospaced")?,
                    serif: read("serif")?,
                },
            );
        }
    }
    let lang = field(fields, "lang_out")
        .and_then(Value::as_str)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing lang_out"))?;
    let has_progress = bool_field(config, "progress_monitor_present", true);
    let page_offset = field(fields, "page_offset")
        .map(|value| {
            value.as_u64().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "page_offset must be a nonnegative integer",
                )
            })
        })
        .transpose()?
        .unwrap_or(0);
    Typesetting::new(lang, mapper.mapper.clone(), has_progress, styles)
        .with_original_crops(original_crops(config)?)
        .with_typography(field(fields, "typography"))
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
        .map(|stage| stage.with_page_offset(page_offset))
}

type DraftJob = (usize, usize, TranslationParagraph);
const DRAFT_CAPACITY: usize = 8;

// One producer and one consumer per part. Keep metrics local to this queue.
#[derive(Default)]
struct DraftStats {
    pending: AtomicUsize,
    peak: AtomicUsize,
    stalls: AtomicUsize,
    wait_us: AtomicUsize,
}

pub struct DraftSender {
    tx: SyncSender<DraftJob>,
    stats: Arc<DraftStats>,
}

impl DraftSender {
    pub(crate) fn send(&self, job: DraftJob) -> Result<(), ()> {
        let depth = self.stats.pending.fetch_add(1, Ordering::Relaxed) + 1;
        self.stats.peak.fetch_max(depth.min(DRAFT_CAPACITY), Ordering::Relaxed);
        match self.tx.try_send(job) {
            Ok(()) => Ok(()),
            Err(TrySendError::Disconnected(_)) => Err(()),
            Err(TrySendError::Full(job)) => {
                let started = Instant::now();
                self.stats.stalls.fetch_add(1, Ordering::Relaxed);
                self.tx.send(job).map_err(|_| ())?;
                self.stats.wait_us.fetch_add(started.elapsed().as_micros() as usize, Ordering::Relaxed);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod draft_tests {
    use super::*;
    use babeldoc_ir::{ParagraphId, StyleId};
    use babeldoc_pipeline_stages::translation::ordinary::build_content_filter_hint_paragraph;

    fn draft_job(page: usize) -> DraftJob {
        let paragraph = build_content_filter_hint_paragraph(ParagraphId(3), ParagraphId(2), None, StyleId(0));
        (page, 3, paragraph)
    }

    #[test]
    fn full_queue_preserves_page_order_and_records_one_stall() {
        let (tx, receiver) = sync_channel(DRAFT_CAPACITY);
        let stats = Arc::new(DraftStats::default());
        let sender = DraftSender { tx, stats: stats.clone() };
        for page in 0..DRAFT_CAPACITY {
            sender.send(draft_job(page)).unwrap();
        }
        let producer = std::thread::spawn(move || sender.send(draft_job(DRAFT_CAPACITY)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while stats.stalls.load(Ordering::Relaxed) == 0 {
            assert!(Instant::now() < deadline, "producer never reached the full queue");
            std::thread::yield_now();
        }
        for page in 0..=DRAFT_CAPACITY {
            let (received_page, paragraph_index, _) = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!((received_page, paragraph_index), (page, 3));
        }
        producer.join().unwrap().unwrap();
        assert_eq!(stats.peak.load(Ordering::Relaxed), DRAFT_CAPACITY);
        assert_eq!(stats.stalls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn stopped_draft_worker_reports_send_failure() {
        let (tx, receiver) = sync_channel(DRAFT_CAPACITY);
        let sender = DraftSender { tx, stats: Arc::default() };
        drop(receiver);
        assert!(sender.send(draft_job(0)).is_err());
    }
}

pub fn translate_with_drafts(
    py: Python<'_>,
    stage: Typesetting,
    document: StylesAndFormulasIrDocument,
    cancellation: &CancelFlag,
    translate: impl FnOnce(StylesAndFormulasIrDocument, DraftSender) -> PyResult<TranslationIrDocument>,
) -> PyResult<(TranslationIrDocument, Typesetting)> {
    const TARGET: &str = "babeldoc.format.pdf.document_il.midend.typesetting";
    let (tx, rx) = sync_channel::<DraftJob>(DRAFT_CAPACITY);
    let stats = Arc::new(DraftStats::default());
    let sender = DraftSender { tx, stats: stats.clone() };
    let mut context = py.detach(|| stage.draft_context(&document));
    let flag = cancellation.clone();
    let worker = std::thread::Builder::new().name("babeldoc-draft".into()).spawn(move || {
        let start = Instant::now();
        let mut busy = Duration::ZERO;
        let mut measured = 0;
        for (page, index, paragraph) in rx {
            stats.pending.fetch_sub(1, Ordering::Relaxed);
            if flag.is_cancelled() { break; }
            let before = Instant::now();
            let result = stage.draft_paragraph(&mut context, page, index, paragraph);
            busy += before.elapsed();
            match result {
                Ok(true) => {
                    measured += 1;
                    if measured == 1 {
                        log::info!(target: TARGET, "draft_first page={} paragraph={} elapsed_ms={}",
                            page + 1, index + 1, start.elapsed().as_millis());
                    }
                }
                Ok(false) => {}
                Err(error) => log::warn!(target: TARGET, "草排推迟至定稿，页 {} 段 {}，{error}", page + 1, index + 1),
            }
        }
        log::info!(target: TARGET, "draft_done count={} elapsed_ms={} busy_us={} queue_peak={} full_count={} wait_us={}",
            measured, start.elapsed().as_millis(), busy.as_micros(), stats.peak.load(Ordering::Relaxed),
            stats.stalls.load(Ordering::Relaxed), stats.wait_us.load(Ordering::Relaxed));
        stage.with_drafts(context)
    })?;

    // The last sender drops on both success and error. Always release the GIL and join the worker.
    let translated = translate(document, sender);
    let joined = py.detach(move || worker.join());
    cancellation.checkpoint()?;
    let stage = joined.map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("Draft typesetting worker panicked"))?;
    Ok((translated?, stage))
}

fn run_typesetting_stage(
    total: u64,
    monitor: Py<PyAny>,
    execute: impl FnOnce(&mut ProgressAdapter) -> Result<TypesettingIrDocument, StageError>,
) -> PyResult<TypesettingIrDocument> {
    let mut run = ProgressRun::new()?;
    let (progress, mut reporter) = start(&run, &monitor, "Typesetting", total)?;
    let result = execute(&mut reporter);
    let next = finish_pattern_stage(&progress, result, None)?;
    run.close()?;
    Ok(next)
}

pub fn typesetting(
    document: AddDebugInformationIrDocument,
    stage: Typesetting,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<TypesettingIrDocument> {
    let total = document.pages().len() as u64;
    run_typesetting_stage(total, monitor, |reporter| {
        let mut context = StageContext::new(cancellation, reporter);
        stage.process(document, &mut context)
    })
}

pub fn typesetting_from_translation(
    document: TranslationIrDocument,
    stage: Typesetting,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<TypesettingIrDocument> {
    let total = document.pages().len() as u64;
    run_typesetting_stage(total, monitor, |reporter| {
        let mut context = StageContext::new(cancellation, reporter);
        stage.process_from_translation(document, &mut context)
    })
}

pub fn typesetting_from_styles_and_formulas(
    document: StylesAndFormulasIrDocument,
    stage: Typesetting,
    monitor: Py<PyAny>,
    cancellation: &CancelFlag,
) -> PyResult<TypesettingIrDocument> {
    let total = document.pages().len() as u64;
    run_typesetting_stage(total, monitor, |reporter| {
        let mut context = StageContext::new(cancellation, reporter);
        stage.process_from_styles_and_formulas(document, &mut context)
    })
}

