//! Python bridge for the Rust automatic-term extraction stage (strictly read-only over IR).
use crate::{
    callbacks::{self, CallbackError, CancelFlag, ProgressError, PythonService, Recorder},
    translation_service::TranslatorPoolPair,
};
use babeldoc_ir::StylesAndFormulasIrDocument;
use babeldoc_pipeline_stages::{
    ProgressReporter,
    translation::{
        python_semantics::{PythonJsonValue, json_loads},
        term_extraction as stage,
    },
};
use pyo3::{
    exceptions::PyRuntimeError,
    prelude::*,
    types::{PyDict, PyTuple},
};
use std::{
    future::{Future, poll_fn},
    sync::{Arc, Mutex},
    time::Duration,
};

use tokio::{sync::oneshot, task::JoinSet};

/// Keep at most one queued batch per worker, including completed tasks that
/// have not yet been collected. The translator gate limits actual requests.
struct TermWindow {
    tasks: JoinSet<PyResult<()>>,
    limit: usize,
}

impl TermWindow {
    fn new(workers: usize) -> Self {
        Self {
            tasks: JoinSet::new(),
            limit: workers.max(1).saturating_mul(2),
        }
    }

    async fn join_one(&mut self) -> PyResult<()> {
        self.tasks
            .join_next()
            .await
            .expect("nonempty term window")
            .map_err(io_error)?
    }

    async fn submit(
        &mut self,
        request: impl Future<Output = PyResult<()>> + Send + 'static,
    ) -> PyResult<()> {
        if self.tasks.len() >= self.limit {
            self.join_one().await?;
        }
        // The request synchronously builds its arguments and enters the gate on
        // first poll. Acknowledge *registration*, even if the gate is full, to
        // preserve FIFO ties without polling the gate's entire admission history.
        let (registered, ready) = oneshot::channel();
        self.tasks.spawn(async move {
            let mut request = std::pin::pin!(request);
            let mut registered = Some(registered);
            poll_fn(|cx| {
                let state = request.as_mut().poll(cx);
                if let Some(registered) = registered.take() {
                    let _ = registered.send(());
                }
                state
            })
            .await
        });
        // A panic before registration also wakes the receiver. join_one reports it.
        let _ = ready.await;
        Ok(())
    }

    async fn drain(mut self, mut error: Option<PyErr>) -> Option<PyErr> {
        while !self.tasks.is_empty() {
            if let Err(next) = self.join_one().await {
                error.get_or_insert(next);
            }
        }
        error
    }
}

fn page_checkpoint(flag: &CancelFlag, page_index: usize) -> PyResult<()> {
    if let Err(error) = flag.checkpoint() {
        Python::attach(|py| error.value(py).setattr("_p2_term_page_index", page_index))?;
        return Err(error);
    }
    Ok(())
}

fn io_error(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn usage_counters(service: &Bound<'_, PyAny>) -> PyResult<[i64; 4]> {
    let values = service
        .call_method0("usage_counters")?
        .cast_into::<PyTuple>()?;
    Ok([
        values.get_item(0)?.extract()?,
        values.get_item(1)?.extract()?,
        values.get_item(2)?.extract()?,
        values.get_item(3)?.extract()?,
    ])
}

fn output_path(config: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<String>> {
    if !config.getattr("debug")?.extract::<bool>()? && config.getattr("working_dir")?.is_none() {
        return Ok(None);
    }
    let path = config.call_method1("get_working_file_path", (name,))?;
    Ok(Some(path.str()?.to_str()?.to_owned()))
}

fn python_output_value(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<PythonJsonValue> {
    let json = py.import("json")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("ensure_ascii", false)?;
    let encoded = json
        .call_method("dumps", (value,), Some(&kwargs))?
        .extract::<String>()?;
    json_loads(&encoded).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

fn write_output(path: &str, bytes: &[u8]) -> PyResult<()> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(parent).map_err(io_error)?;
    }
    std::fs::write(path, bytes).map_err(io_error)
}

pub fn process(
    py: Python<'_>,
    document: &StylesAndFormulasIrDocument,
    config: &Bound<'_, PyAny>,
    shared_context: &Bound<'_, PyAny>,
    dispatcher: Py<PyAny>,
    translator_service: Py<PyAny>,
    flag: CancelFlag,
    monitor: Py<PyAny>,
) -> PyResult<()> {
    let root = crate::shared_context::root_from_handle(shared_context)?;
    let page_offset = root.page_offset();
    let selected_page_count = page_offset
        + document
            .pages()
            .iter()
            .map(|page| page.page_number().0 as usize)
            .max()
            .unwrap_or(0)
        + 3;
    let mut selected_pages = vec![false; selected_page_count];
    for page_number in 1..selected_page_count {
        selected_pages[page_number] = config
            .call_method1("should_translate_source_page", (page_number,))?
            .extract::<bool>()?;
    }
    let pages = stage::extract_document_facts(
        document,
        &root.math_index(document),
        page_offset,
        |page_number| selected_pages[page_number],
    );
    let lang_out = config.getattr("lang_out")?.extract::<String>()?;
    let workers = config
        .getattr("term_pool_max_workers")?
        .extract::<usize>()?
        .max(1);
    let paths = [
        output_path(config, "term_extractor_tracking.json")?,
        output_path(config, "term_extractor_freq.json")?,
        output_path(config, "auto_extractor_glossary.csv")?,
    ];
    let start = usage_counters(translator_service.bind(py))?;
    let glossaries = root.user_glossaries();
    let translator = translator_service.clone_ref(py);
    let recorder = Recorder::for_dispatcher(py, dispatcher.bind(py));
    let service = PythonService {
        dispatcher,
        recorder,
    };
    callbacks::run(py, workers, move |runtime, progress_run| {
        let progress = progress_run
            .start(
                monitor,
                stage::STAGE_NAME,
                pages.iter().map(Vec::len).sum::<usize>() as u64,
                Duration::from_millis(30),
            )
            .map_err(ProgressError::into_python)?;
        let tracking = stage::TermTracking {
            page: vec![Default::default(); pages.len()],
        };
        let tracking = Arc::new(Mutex::new(tracking));
        let pool = Arc::new(TranslatorPoolPair::new(
            service,
            stage::STAGE_NAME,
            workers,
            root.clone(),
        ));
        let result = runtime.block_on(async {
            let mut tasks = TermWindow::new(workers);
            let mut task_error = None;
            let mut page_error = None;
            'pages: for (page_index, page) in pages.iter().enumerate() {
                if let Err(error) = page_checkpoint(&flag, page_index) {
                    page_error = Some(error);
                    break 'pages;
                }
                let actions = {
                    let mut tracking = tracking.lock().unwrap_or_else(|error| error.into_inner());
                    stage::plan_page_actions(
                        page_index,
                        page,
                        &lang_out,
                        &glossaries,
                        &mut tracking,
                    )
                };
                for action in actions {
                    if let Err(error) = page_checkpoint(&flag, page_index) {
                        page_error = Some(error);
                        break 'pages;
                    }
                    let stage::PageAction::Batch(batch) = action else {
                        if let Err(error) = progress.report(1, None) {
                            page_error = Some(error.into_python());
                            break 'pages;
                        }
                        continue;
                    };
                    let request_pool = Arc::clone(&pool);
                    let progress = progress.clone();
                    let tracking = Arc::clone(&tracking);
                    let admission_flag = flag.clone();
                    let request = async move {
                        let priority = stage::batch_priority(batch.token_count);
                        let request_args = Python::attach(|py| {
                            let kwargs = PyDict::new(py);
                            kwargs.set_item("paragraph_token_count", batch.token_count)?;
                            kwargs.set_item("request_json_mode", true)?;
                            let args = PyTuple::new(
                                py,
                                [
                                    batch.prompt.clone().into_pyobject(py)?.into_any(),
                                    kwargs.into_any(),
                                ],
                            )?;
                            PyResult::Ok(args.unbind())
                        })?;
                        let response = request_pool
                            .request(
                                "llm_translate",
                                format!("term:{}:{}", batch.page_index, batch.tracking_index),
                                request_args,
                                None,
                                priority,
                                || {
                                    if admission_flag.is_cancelled() {
                                        return false;
                                    }
                                    stage::record_input(
                                        &mut tracking
                                            .lock()
                                            .unwrap_or_else(|error| error.into_inner()),
                                        &batch,
                                    );
                                    true
                                },
                            )
                            .await;
                        let response = match response {
                            Ok(Some(response)) => response,
                            Ok(None) => return Ok::<(), PyErr>(()),
                            Err(CallbackError::Python(_)) => {
                                progress
                                    .report(batch.paragraphs.len() as u64, None)
                                    .map_err(|error| error.into_python())?;
                                return Ok::<(), PyErr>(());
                            }
                            Err(CallbackError::Bridge(error)) => {
                                progress
                                    .report(batch.paragraphs.len() as u64, None)
                                    .map_err(|error| error.into_python())?;
                                return Err(PyRuntimeError::new_err(error));
                            }
                        };
                        let parsed = Python::attach(
                            |py| -> PyResult<
                                Option<(PythonJsonValue, Option<Vec<(String, String)>>)>,
                            > {
                                let value = response.bind(py);
                                let stored = python_output_value(py, value)?;
                                let text = value.extract::<String>().ok();
                                let terms = text
                                    .as_deref()
                                    .and_then(|text| stage::parse_terms(text).ok());
                                Ok(Some((stored, terms)))
                            },
                        );
                        if let Ok(Some((output, terms))) = parsed {
                            stage::record_output(
                                &mut tracking.lock().unwrap_or_else(|error| error.into_inner()),
                                &batch,
                                output,
                            );
                            if let Some(terms) = terms {
                                for (source, target) in terms {
                                    request_pool
                                        .shared_context()
                                        .add_raw_extracted_term_pair(source, target);
                                }
                            }
                        } else if let Err(error) = parsed {
                            progress
                                .report(batch.paragraphs.len() as u64, None)
                                .map_err(|e| e.into_python())?;
                            return Err(error);
                        }
                        progress
                            .report(batch.paragraphs.len() as u64, None)
                            .map_err(|error| error.into_python())?;
                        Ok::<(), PyErr>(())
                    };
                    if let Err(error) = tasks.submit(request).await {
                        task_error = Some(error);
                        break 'pages;
                    }
                }
            }
            let task_error = tasks.drain(task_error).await;
            // Cancellation can arrive during the last page or while draining.
            // In-flight calls have now completed and queued calls never ran.
            if page_error.is_none() && !pages.is_empty() {
                page_error = page_checkpoint(&flag, pages.len() - 1).err();
            }
            if let Some(error) = task_error.or(page_error) {
                let tracking_json = tracking
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .to_json();
                Python::attach(|py| {
                    error
                        .value(py)
                        .setattr("_p2_term_tracking_json", tracking_json)
                })?;
                Err(error)
            } else {
                Ok(())
            }
        });
        if let Err(error) = result {
            let error = ProgressError::from(error);
            let _ = progress.end(Some(error.clone()));
            return Err(error.into_python());
        }
        progress.end(None).map_err(ProgressError::into_python)?;

        root.finalize_auto_extracted_glossary()
            .map_err(PyRuntimeError::new_err)?;
        let end = Python::attach(|py| usage_counters(translator.bind(py)))?;
        let deltas = std::array::from_fn::<_, 4, _>(|index| end[index] - start[index]);
        Python::attach(|py| {
            translator.bind(py).call_method1(
                "record_term_extraction_usage",
                (deltas[0], deltas[1], deltas[2], deltas[3]),
            )?;
            Ok::<(), PyErr>(())
        })?;

        let tracking_json = tracking
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .to_json();
        if let Some(path) = &paths[0] {
            write_output(path, tracking_json.as_bytes())?;
        }
        let raw_terms = root.raw_extracted_terms();
        if let Some(path) = &paths[1] {
            write_output(path, stage::frequency_json(&raw_terms).as_bytes())?;
        }
        let csv = root
            .auto_extracted_glossary()
            .map_or_else(String::new, |glossary| glossary.to_csv());
        if let Some(path) = &paths[2] {
            let mut bytes = Vec::new();
            if !csv.is_empty() {
                bytes.extend_from_slice(&[0xef, 0xbb, 0xbf]);
                bytes.extend_from_slice(csv.as_bytes());
            }
            write_output(path, &bytes)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::priority_gate::PriorityGate;
    use std::task::{Context, Waker};

    fn run_test(test: impl Future<Output = ()>) {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(test);
    }

    #[test]
    fn term_window_waits_for_any_completion_and_preserves_gate_priority_and_fifo() {
        run_test(async {
            let gate = PriorityGate::new(2);
            let mut window = TermWindow::new(2);
            let mut releases = Vec::new();
            for priority in [1, 1, 3, 2] {
                let gate = gate.clone();
                let (release, wait) = oneshot::channel();
                releases.push(release);
                window
                    .submit(async move {
                        let _permit = gate.acquire(priority).await;
                        wait.await.unwrap();
                        Ok(())
                    })
                    .await
                    .unwrap();
            }
            assert_eq!(gate.readings().in_flight, 2);
            assert_eq!(gate.readings().queued, 2);
            assert_eq!(window.tasks.len(), 4);
            {
                let next_gate = gate.clone();
                let mut next = std::pin::pin!(window.submit(async move {
                    let _permit = next_gate.acquire(3).await;
                    Ok(())
                }));
                assert!(
                    next.as_mut()
                        .poll(&mut Context::from_waker(Waker::noop()))
                        .is_pending()
                );
                // Let the second request finish while the first remains in flight.
                releases.remove(1).send(()).unwrap();
                next.await.unwrap();
            }
            assert_eq!(window.tasks.len(), 4);
            assert_eq!(gate.readings().admission_order, [(1, 0), (1, 1), (2, 3)]);
            for release in releases {
                release.send(()).unwrap();
            }
            assert!(window.drain(None).await.is_none());
            let readings = gate.readings();
            assert_eq!(
                readings.admission_order,
                [(1, 0), (1, 1), (2, 3), (3, 2), (3, 4)]
            );
            assert_eq!(readings.peak_in_flight, 2);
            assert_eq!((readings.in_flight, readings.queued), (0, 0));
        });
    }

    #[test]
    fn error_before_registration_never_stalls_and_other_requests_drain() {
        run_test(async {
            let mut window = TermWindow::new(1);
            let (release, wait) = oneshot::channel();
            let (done, finished) = oneshot::channel();
            window
                .submit(async { Err(PyRuntimeError::new_err("request failed")) })
                .await
                .unwrap();
            window
                .submit(async move {
                    wait.await.unwrap();
                    done.send(()).unwrap();
                    Ok(())
                })
                .await
                .unwrap();
            let error = window
                .submit(async { panic!("no slot after a fatal error") })
                .await
                .unwrap_err();
            release.send(()).unwrap();
            assert!(window.drain(Some(error)).await.is_some());
            finished.await.unwrap();
        });
    }
}
