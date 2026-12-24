pub mod llm_only;
pub mod ordinary;
mod paragraph_output;

use babeldoc_pipeline_stages::translation::{
    glossary::{self, Glossary, GlossaryEntry},
    token_count,
};
use pyo3::{exceptions::PyValueError, prelude::*};

/// Cache the original request and reply after their paragraphs are applied.
struct BodyRequest {
    kind: &'static str,
    text: String,
}

#[derive(FromPyObject)]
enum BodyReply {
    Received(String, bool),
    Rejected { can_resend: bool },
}

impl BodyRequest {
    fn args(&self, count: usize) -> PyResult<Py<pyo3::types::PyTuple>> {
        Python::attach(|py| {
            let params = pyo3::types::PyDict::new(py);
            params.set_item("paragraph_token_count", count)?;
            if self.kind == "batch" {
                params.set_item("request_json_mode", true)?;
            }
            Ok((self.kind, &self.text, params).into_pyobject(py)?.unbind())
        })
    }

    fn response(self, value: Py<PyAny>) -> PyResult<BodyResponse> {
        let reply = Python::attach(|py| value.extract::<BodyReply>(py))?;
        let (raw, hit, can_resend) = match reply {
            BodyReply::Received(text, hit) => (Some(text), hit, false),
            BodyReply::Rejected { can_resend } => (None, false, can_resend),
        };
        Ok(BodyResponse { request: self, raw, hit, can_resend })
    }
}

struct BodyResponse {
    request: BodyRequest,
    raw: Option<String>,
    hit: bool,
    can_resend: bool,
}

impl BodyResponse {
    fn commit(self, service: &Bound<'_, PyAny>) -> PyResult<()> {
        let accepted = self.raw.expect("only accepted replies can be committed");
        service.call_method1("commit_body", (self.request.kind, self.request.text, accepted))?;
        Ok(())
    }
}

#[pyfunction]
fn split_interrupts_sentence(left: &str, right: &str) -> bool {
    use babeldoc_pipeline_stages::translation::{math_context, paragraph_helpers};
    paragraph_helpers::sentence_continues(left, right) || math_context::introduces_equation(left)
        || math_context::explains_equation(right) && !left.ends_with(['.', '!', '?', '。', '！', '？'])
}

#[pyfunction]
fn is_translation_boundary_prose(text: &str) -> bool {
    use babeldoc_pipeline_stages::translation::paragraph_helpers;
    !paragraph_helpers::caption_heading(text) && !paragraph_helpers::preserve_source_text(text)
}

#[pyfunction(signature = (lines, label_ends=None, continuations=None))]
fn resolve_cross_references(
    lines: Vec<String>,
    label_ends: Option<std::collections::HashMap<usize, usize>>,
    continuations: Option<std::collections::HashSet<usize>>,
) -> Vec<(usize, usize, usize, usize, usize)> {
    babeldoc_pipeline_stages::translation::cross_references::resolve_with_layout(
        &lines, &label_ends.unwrap_or_default(), &continuations.unwrap_or_default(),
    )
        .into_iter()
        .map(|r| (r.line, r.source.start, r.source.end, r.target_line, r.target_start))
        .collect()
}

#[pyfunction]
fn translation_count_tokens(text: &str) -> usize {
    token_count::count_tokens(text)
}

#[pyfunction]
fn translation_glossary_entries(
    name: String,
    entries: Vec<(String, String, Option<String>)>,
) -> PyResult<Vec<(String, String, Option<String>)>> {
    let entries = entries
        .into_iter()
        .map(|(source, target, target_language)| GlossaryEntry {
            source,
            target,
            target_language,
        })
        .collect();
    let glossary =
        Glossary::new(name, entries).map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(glossary
        .entries
        .into_iter()
        .map(|entry| (entry.source, entry.target, entry.target_language))
        .collect())
}

#[pyfunction]
fn translation_glossary_matches(
    name: String,
    entries: Vec<(String, String, Option<String>)>,
    text: &str,
) -> PyResult<Vec<(String, String)>> {
    let entries = entries
        .into_iter()
        .map(|(source, target, target_language)| GlossaryEntry {
            source,
            target,
            target_language,
        })
        .collect();
    let glossary =
        Glossary::new(name, entries).map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(glossary.active_entries_for_text(text))
}

#[pyfunction]
fn translation_finalize_terms(
    name: String,
    raw_terms: Vec<(String, String)>,
) -> PyResult<Option<(String, Vec<(String, String, Option<String>)>, String)>> {
    glossary::finalize_terms(name, &raw_terms)
        .map(|glossary| glossary.map(|glossary| as_tuple(glossary)))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

fn as_tuple(glossary: Glossary) -> (String, Vec<(String, String, Option<String>)>, String) {
    let csv = glossary.to_csv();
    let entries = glossary
        .entries
        .into_iter()
        .map(|entry| (entry.source, entry.target, entry.target_language))
        .collect();
    (glossary.name, entries, csv)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(split_interrupts_sentence, module)?)?;
    module.add_function(wrap_pyfunction!(is_translation_boundary_prose, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_cross_references, module)?)?;
    module.add_function(wrap_pyfunction!(translation_count_tokens, module)?)?;
    module.add_function(wrap_pyfunction!(translation_glossary_entries, module)?)?;
    module.add_function(wrap_pyfunction!(translation_glossary_matches, module)?)?;
    module.add_function(wrap_pyfunction!(translation_finalize_terms, module)?)?;
    Ok(())
}
