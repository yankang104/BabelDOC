//! Translator requests use the E2 service executor plus an equal-capacity priority gate.
use crate::{
    callbacks::{CallbackError, CallbackService, PythonService, Request},
    priority_gate::PriorityGate,
};
use babeldoc_pipeline_stages::runtime::shared_context::SharedContextRoot;
use pyo3::{
    prelude::*,
    types::{PyDict, PyTuple},
};
use std::sync::{Arc, OnceLock};

/// Batch and repair pools share a stop condition, separate from user cancellation.
/// A failed request closes admission before releasing its permit. Already admitted
/// requests can still return through the normal validation and cache path.
#[derive(Clone, Default)]
pub(crate) struct BodyRequests(Arc<OnceLock<PyErr>>);

impl BodyRequests {
    pub(crate) fn stopped(&self) -> bool {
        self.0.get().is_some()
    }

    pub(crate) fn finish(&self) -> PyResult<()> {
        match self.0.get() {
            Some(error) => Err(Python::attach(|py| error.clone_ref(py))),
            None => Ok(()),
        }
    }

    pub(crate) async fn request(
        &self,
        pool: &TranslatorPoolPair,
        job: String,
        args: Py<PyTuple>,
        priority: i64,
        admitted: impl FnOnce() -> bool + Send,
        handle_content_filter: bool,
    ) -> Result<Option<Py<PyAny>>, CallbackError> {
        let _permit = pool.gate.acquire(priority).await;
        if !admitted() || self.stopped() {
            return Ok(None);
        }
        match pool.dispatch("request_body", job, args, None).await {
            Err(CallbackError::Python(error)) => {
                let fatal = Python::attach(|py| -> PyResult<bool> {
                    // Control-flow exceptions propagate immediately. The ordinary
                    // translator handles content filters as an individual outcome.
                    if !error.is_instance_of::<pyo3::exceptions::PyException>(py) {
                        return Ok(false);
                    }
                    if handle_content_filter {
                        let class = py.import("babeldoc.babeldoc_exception.BabelDOCException")?
                            .getattr("ContentFilterError")?;
                        return Ok(!error.is_instance(py, &class));
                    }
                    Ok(true)
                }).map_err(CallbackError::Python)?;
                if !fatal {
                    return Err(CallbackError::Python(error));
                }
                let _ = self.0.set(error);
                Ok(None)
            }
            result => result.map(Some),
        }
    }
}

pub struct TranslatorPoolPair {
    service: PythonService,
    stage: String,
    gate: PriorityGate,
    shared_context: SharedContextRoot,
}

impl TranslatorPoolPair {
    pub(crate) fn repair_pool(&self, service: PythonService) -> Self {
        Self {
            service,
            stage: self.stage.clone(),
            gate: self.gate.clone(),
            shared_context: self.shared_context.clone(),
        }
    }

    /// `workers` must match the Python `ServiceExecutor` pool size for this service.
    pub fn new(
        service: PythonService,
        stage: impl Into<String>,
        workers: usize,
        shared_context: SharedContextRoot,
    ) -> Self {
        Self {
            service,
            stage: stage.into(),
            gate: PriorityGate::new(workers),
            shared_context,
        }
    }

    pub fn shared_context(&self) -> &SharedContextRoot {
        &self.shared_context
    }

    pub async fn request(
        &self,
        method: &str,
        job: impl Into<String>,
        args: Py<PyTuple>,
        kwargs: Option<Py<PyDict>>,
        priority: i64,
        admitted: impl FnOnce() -> bool + Send,
    ) -> Result<Option<Py<PyAny>>, CallbackError> {
        let _permit = self.gate.acquire(priority).await;
        if !admitted() {
            return Ok(None);
        }
        self.dispatch(method, job.into(), args, kwargs).await.map(Some)
    }

    async fn dispatch(
        &self,
        method: &str,
        job: String,
        args: Py<PyTuple>,
        kwargs: Option<Py<PyDict>>,
    ) -> Result<Py<PyAny>, CallbackError> {
        self.service
            .request(Request {
                stage: self.stage.clone(),
                job,
                service: "translator".into(),
                method: method.into(),
                args,
                kwargs,
            })
            .await
    }

    pub fn readings(&self) -> crate::priority_gate::GateReadings {
        self.gate.readings()
    }
}

pub type SharedTranslatorPoolPair = Arc<TranslatorPoolPair>;
