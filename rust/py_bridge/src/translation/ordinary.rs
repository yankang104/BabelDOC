//! Ordinary paragraph translation over `StylesAndFormulasIrDocument -> TranslationIrDocument`.
use super::{
    BodyRequest, BodyResponse,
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
    BoundingBox, CharacterStyle, FontPool, FormulaPool, GraphicOp, IneligibleReason, ParagraphId,
    ParagraphOrigin, PassthroughReason, RenderScope, SkipTranslationReason, StylesAndFormulasCharacter,
    StylesAndFormulasIrDocument, StylesAndFormulasIrPage, StylesAndFormulasParagraph,
    StylesAndFormulasParagraphContent, TranslationIrDocument, TranslationParagraph, TranslationPath,
    XobjId, push_graphic_ops,
};
use babeldoc_pipeline_stages::shared::layout_helper::{is_same_style_except_font, reference_entry_label};
use babeldoc_pipeline_stages::translation::reference;
use babeldoc_pipeline_stages::translation::math_request::{MathRequest, ReadOnlyMath, context_tokens};
use babeldoc_pipeline_stages::translation::ordinary::{
    self as stage, build_content_filter_hint_paragraph, character_fragments, compose_input_text,
    InputTextPart, raw_character_text, sf_char_text,
    build_passthrough_outcome, build_skipped_translation_outcome,
};
use babeldoc_pipeline_stages::translation::paragraph_helpers::{is_pure_numeric_text, preserve_source_text, preserve_symbol_paragraph};
use babeldoc_pipeline_stages::translation::python_semantics::python_isspace;
use babeldoc_pipeline_stages::{ProgressReporter, font_mapper::SourceFontStyle};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError},
    prelude::*,
    types::PyTuple,
};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};
use tokio::sync::oneshot;

pub(crate) struct RegexService<'py> {
    pub(crate) service: Bound<'py, PyAny>,
}

// Match literal source tags independently of the translator's legacy placeholder syntax.
pub(crate) const LLM_FORMULA_PATTERN: &str = r#"<f id="[1-9][0-9]*">[^<]*</f>"#;

pub(crate) fn title_hint_text(unicode: Option<String>) -> String {
    unicode.unwrap_or_else(|| "None".into())
}

fn initialize_first_title(
    first: &mut Option<(String, String)>,
    recent: &mut Option<(String, String)>,
    snapshot: babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot,
) -> Option<babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot> {
    if first.is_some() {
        return None;
    }
    let title = (
        snapshot.debug_id.clone().unwrap_or_default(),
        title_hint_text(snapshot.unicode.clone()),
    );
    *first = Some(title.clone());
    *recent = Some(title);
    Some(snapshot)
}

impl stage::PlaceholderRegex for RegexService<'_> {
    type Error = PyErr;

    fn compile(&mut self, pattern: &str, ignore_case: bool) -> PyResult<u64> {
        let flags = if ignore_case { 2 } else { 0 };
        self.service
            .call_method1("regex_compile", (pattern, flags))?
            .extract()
    }

    fn find_all(&mut self, pattern: u64, text: &str) -> PyResult<Vec<stage::RegexMatch>> {
        let values = self
            .service
            .call_method1("regex_finditer", (pattern, text))?;
        values
            .try_iter()?
            .map(|item| {
                let item = item?;
                let spans = item
                    .try_iter()?
                    .map(|span| {
                        let span = span?.cast_into::<PyTuple>()?;
                        let start = span.get_item(0)?.extract::<i64>()?;
                        let end = span.get_item(1)?.extract::<i64>()?;
                        Ok(if start < 0 || end < 0 {
                            None
                        } else {
                            Some((start as usize, end as usize))
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                let Some((start, end)) = spans.first().and_then(|span| *span) else {
                    return Err(PyTypeError::new_err(
                        "Python regex returned no group zero span",
                    ));
                };
                let full = text.chars().skip(start).take(end - start).collect();
                Ok(stage::RegexMatch {
                    full,
                    start,
                    end,
                    groups: spans.into_iter().skip(1).collect(),
                })
            })
            .collect()
    }
}

fn placeholder_result(
    service: &Bound<'_, PyAny>,
    method: &str,
    id: &str,
) -> PyResult<(String, String)> {
    let value = service.call_method1(method, (id,))?;
    if let Ok(tuple) = value.cast::<PyTuple>() {
        Ok((tuple.get_item(0)?.extract()?, tuple.get_item(1)?.extract()?))
    } else {
        let token = value.extract::<String>()?;
        let pattern: String = service
            .py()
            .import("re")?
            .call_method1("escape", (&token,))?
            .extract()?;
        Ok((token, pattern))
    }
}

pub(crate) fn legacy_pattern(service: &Bound<'_, PyAny>, method: &str) -> PyResult<String> {
    let value = service.call_method1(method, (r"\d+",))?;
    if let Ok(tuple) = value.cast::<PyTuple>() {
        tuple.get_item(1)?.extract()
    } else {
        let template = value.extract::<String>()?;
        if template.chars().nth(1).is_none() {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "string index out of range",
            ));
        }
        let re = service.py().import("re")?;
        let escaped_template: String = re.call_method1("escape", (&template,))?.extract()?;
        let escaped_id: String = re.call_method1("escape", (r"\d+",))?.extract()?;
        Ok(escaped_template.replacen(&escaped_id, r"\d+", 1))
    }
}

fn paragraph_unicode(paragraph: &StylesAndFormulasParagraph, formulas: &FormulaPool) -> String {
    let mut parts = Vec::new();
    for composition in paragraph.content() {
        match composition {
            StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                parts.extend(character_fragments(value.characters()));
            }
            StylesAndFormulasParagraphContent::Formula { id } => {
                if let Some(formula) = formulas.try_get(*id) {
                    parts.extend(character_fragments(&formula.characters));
                }
            }
        }
    }
    compose_input_text(&parts)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FontStyleLookupError {
    MissingId,
    MissingKey(String),
}

fn require_font_style(
    font_styles: &HashMap<String, SourceFontStyle>,
    font_id: Option<&str>,
) -> Result<SourceFontStyle, FontStyleLookupError> {
    let Some(font_id) = font_id else {
        return Err(FontStyleLookupError::MissingId);
    };
    font_styles
        .get(font_id)
        .copied()
        .ok_or_else(|| FontStyleLookupError::MissingKey(font_id.to_owned()))
}

impl FontStyleLookupError {
    pub(crate) fn key_error_message(&self) -> String {
        match self {
            Self::MissingId => "None".into(),
            Self::MissingKey(font_id) => python_string_repr(font_id),
        }
    }
}

fn assign_source_id(marker: &mut stage::FormulaInput, lookup: impl FnOnce(usize, usize) -> Option<i64>) {
    let range = &marker.composition_range;
    if let Some(id) = lookup(range.start, range.end) {
        marker.assign_inline_id(id);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_input(
    paragraph: &StylesAndFormulasParagraph,
    page: &StylesAndFormulasIrPage,
    absolute_page: usize,
    inline_id: impl Fn(usize, usize) -> Option<i64>,
    document: &StylesAndFormulasIrDocument,
    service: &Bound<'_, PyAny>,
    regex: &mut RegexService<'_>,
    patterns: &stage::PlaceholderPatterns,
    allow_rich: bool,
    font_styles: &HashMap<String, SourceFontStyle>,
    unicode: &str,
    deferred_missing_font_style: &mut Option<FontStyleLookupError>,
    ineligible_reason: &mut Option<IneligibleReason>,
) -> PyResult<Option<stage::TranslateInput>> {
    let content = paragraph.content();
    let composition_len = content.len();
    if composition_len == 0 {
        *ineligible_reason = Some(IneligibleReason::EmptyComposition);
        return Ok(None);
    }
    if is_pure_numeric_text(unicode) {
        *ineligible_reason = Some(IneligibleReason::PureNumeric);
        return Ok(None);
    }
    let formula_only = content
        .iter()
        .all(|item| matches!(item, StylesAndFormulasParagraphContent::Formula { .. }));
    if formula_only || (!unicode.is_empty() && python_isspace(unicode)) {
        *ineligible_reason = Some(if composition_len == 1 && formula_only {
            IneligibleReason::SingleFormulaOrUnicode
        } else {
            IneligibleReason::FormulaOrWhitespaceOnly
        });
        return Ok(None);
    }
    if content.iter().any(|part| match part {
        StylesAndFormulasParagraphContent::StyledSourceText { value } =>
            value.characters().iter().any(|ch| page.styles().get(*ch.style()).font_key.is_none()),
        StylesAndFormulasParagraphContent::Formula { .. } => false,
    }) {
        *deferred_missing_font_style = Some(FontStyleLookupError::MissingId);
        return Ok(None);
    }
    let originals =
        stage::original_placeholder_tokens(regex, patterns, unicode).map_err(access)?;
    let layout = match paragraph.origin() {
        ParagraphOrigin::DocumentText { raw_layout_label, .. } => Some(raw_layout_label.as_str()),
        ParagraphOrigin::ContentFilterHint { .. } => None,
    };
    let is_reference = reference_entry_label(layout).is_some();
    if composition_len == 1 && !is_reference && !matches!(&content[0], StylesAndFormulasParagraphContent::StyledSourceText{value} if *value.literal_reference() || value.characters().iter().any(|ch|ch.link_anchor_id().is_some_and(|id|id>0))) {
        match &content[0] {
            StylesAndFormulasParagraphContent::StyledSourceText { .. } => {
                return Ok(Some(stage::TranslateInput {
                    text: unicode.to_owned(),
                    placeholders: vec![],
                    original_tokens: originals,
                }));
            }
            StylesAndFormulasParagraphContent::Formula { .. } => {
                *ineligible_reason = Some(IneligibleReason::SingleFormulaOrUnicode);
                return Ok(None);
            }
        }
    }

    let mut parts = Vec::new();
    let mut placeholders = Vec::new();
    let (source_parts, first_style_id) = stage::paragraph_parts(paragraph, page.formulas(), absolute_page);
    let mut next_id = if patterns.inline_values {
        first_style_id
    } else {
        stage::first_marker_id(paragraph, absolute_page)
    };
    for part in source_parts {
        match part {
            stage::ParagraphPart::Space => parts.push(InputTextPart::Text(" ".into())),
            stage::ParagraphPart::Protected(mut marker) => {
                if patterns.inline_values {
                    assign_source_id(&mut marker, &inline_id);
                } else {
                    let range = marker.composition_range;
                    marker = stage::formula_placeholder(
                        regex, unicode, next_id, range.start,
                        |id| placeholder_result(service, "get_formular_placeholder", &id.to_string()),
                        marker.source_chars, marker.is_list_marker,
                    ).map_err(access)?;
                    marker.composition_range = range;
                    next_id = marker.id + 1;
                }
                parts.push(InputTextPart::Text(marker.token.clone()));
                placeholders.push(stage::InputPlaceholder::Formula(marker));
            }
            stage::ParagraphPart::Prose(index, value) => {
                let next_index = index + 1;
                let source_text = raw_character_text(value.characters());
                let linked = value.characters().iter().any(|ch| ch.link_anchor_id().is_some_and(|id| id > 0));
                let mut preserve_style = linked;
                if allow_rich && !source_text.trim().is_empty() && let Some(base_id) = *paragraph.style() {
                    let run = page.styles().get(*value.style());
                    let base = page.styles().get(base_id);
                    let source_traits = |style: &CharacterStyle| {
                        require_font_style(font_styles, style.font_key.as_deref())
                    };
                    let traits = source_traits(run).and_then(|run_traits| {
                        source_traits(base).map(|base_traits| (run_traits, base_traits))
                    });
                    let (run_traits, base_traits) = match traits {
                        Ok(pair) => pair,
                        Err(error) => {
                            *deferred_missing_font_style = Some(error);
                            return Ok(None);
                        }
                    };
                    let separator = index > 0
                        && matches!(content[index - 1], StylesAndFormulasParagraphContent::Formula { .. })
                        && matches!(content.get(next_index), Some(StylesAndFormulasParagraphContent::Formula { .. }))
                        && source_text.chars().all(|symbol| symbol.is_whitespace() || matches!(symbol, ',' | ';' | '，' | '；' | '、'));
                    preserve_style |= (!separator && run_traits != base_traits) || !is_same_style_except_font(
                        Some(run),
                        Some(base),
                        document.graphic_states(),
                        document.graphic_ops(),
                    ).map_err(access)?;
                }
                if preserve_style {
                    let _ = placeholder_result(
                        service,
                        "get_rich_text_left_placeholder",
                        &next_id.to_string(),
                    )?;
                    let _ = placeholder_result(
                        service,
                        "get_rich_text_right_placeholder",
                        &next_id.to_string(),
                    )?;
                    let placeholder = stage::rich_placeholder(
                        regex,
                        unicode,
                        next_id,
                        index,
                        |id| {
                            let (left, left_pattern) = placeholder_result(
                                service,
                                "get_rich_text_left_placeholder",
                                &id.to_string(),
                            )?;
                            let (right, right_pattern) = placeholder_result(
                                service,
                                "get_rich_text_right_placeholder",
                                &id.to_string(),
                            )?;
                            Ok((left, right, left_pattern, right_pattern))
                        },
                        source_text,
                    )
                    .map_err(access)?;
                    next_id = placeholder.id + 2;
                    parts.push(InputTextPart::Text(placeholder.left.clone()));
                    parts.extend(character_fragments(value.characters()));
                    parts.push(InputTextPart::Text(placeholder.right.clone()));
                    placeholders.push(stage::InputPlaceholder::Rich(placeholder));
                } else {
                    parts.extend(character_fragments(value.characters()));
                }
            }
        }
    }
    let text=compose_input_text(&parts);
    let text=if is_reference {reference::join_spaced_reference_links_owned(text)} else {text};
    let translated=stage::prepare_translated_text(&[text],placeholders,originals);
    Ok(Some(translated))
}

fn is_cid_placeholder(value: &str) -> bool {
    let Some(digits) = value
        .strip_prefix("(cid:")
        .and_then(|s| s.strip_suffix(')'))
    else {
        return false;
    };
    !digits.is_empty() && digits.chars().all(|ch| ch.to_digit(10).is_some())
}

/// Only bind objects already owned by this paragraph. Diagnostic strings,
/// missing glyphs and unclaimed drawings cannot be replayed from a marker.
fn can_replay_object(
    paragraph: &StylesAndFormulasParagraph,
    formulas: &FormulaPool,
    marker: &stage::FormulaInput,
) -> bool {
    use babeldoc_ir::{FormPayload, ParagraphOcrState, RenderOrder, SourceRenderMode,
        StylesAndFormulasCharacterPayload as Payload, UnicodeDecodeStatus};
    let ParagraphOrigin::DocumentText { raw_layout_label, .. } = paragraph.origin() else { return false };
    if marker.is_list_marker || marker.composition_range.is_empty()
        || paragraph.source_artwork().is_some() || *paragraph.vertical()
        || *paragraph.ocr_state() != ParagraphOcrState::VisibleVector
        || reference_entry_label(Some(raw_layout_label)).is_some()
        || preserve_symbol_paragraph(paragraph)
    {
        return false;
    }
    let Some(parts) = paragraph.content().get(marker.composition_range.clone()) else { return false };
    let scope = paragraph.scope();
    let mut anchored = false;
    for part in parts {
        let StylesAndFormulasParagraphContent::Formula { id } = part else { return false };
        let Some(formula) = formulas.try_get(*id) else { return false };
        if formula.curves.iter().any(|c| c.scope() != scope || c.clip().is_some()) { return false; }
        let mut original = false;
        for form in &formula.forms {
            if form.scope() != scope || form.clip().is_some() || form.text_clip().is_some()
                || !matches!(form.render_order(), RenderOrder::Original { .. })
                || !match form.payload() {
                    FormPayload::StencilRef { name } => !name.is_empty(),
                    FormPayload::InlineImage { data, .. } => !data.is_empty()
                        && babeldoc_pipeline_stages::shared::layout_helper::is_stencil_image(form.payload()),
                    _ => false,
                }
            { return false; }
            original = true;
        }
        for ch in &formula.characters {
            match ch.payload() {
                Payload::SyntheticSpace { .. } => continue,
                Payload::SourceGlyph { cid, decode: UnicodeDecodeStatus::FallbackCid { cid: fallback },
                    scope: source, visual_bbox: b, render_mode, visibility }
                    if *cid == i64::from(*fallback) && source == scope && !*ch.vertical()
                        && matches!(ch.render_order(), RenderOrder::Original { .. })
                        && !matches!(render_mode, SourceRenderMode::Invisible | SourceRenderMode::ClipOnly)
                        && !visibility.clipped && !visibility.ca_zero && !visibility.occluded_by_bg
                        && b.x2 > b.x && b.y2 > b.y => original = true,
                _ => return false,
            }
        }
        if !original && !(formula.continues_previous && !formula.curves.is_empty()) { return false; }
        anchored |= original;
    }
    anchored
}

fn protect_unreadable_input(
    input: &mut Option<stage::TranslateInput>,
    inline_values: bool,
    can_replay: impl Fn(&stage::FormulaInput) -> bool,
    mut report: impl FnMut(&stage::FormulaInput),
) -> Option<PassthroughReason> {
    if !inline_values {
        return None;
    }
    let row = input.as_mut()?;
    let mut unreadable = false;
    for item in &mut row.placeholders {
        if let stage::InputPlaceholder::Formula(marker) = item && !marker.has_readable_value() {
            if can_replay(marker) && let Some(start) = row.text.find(&marker.token) {
                let end = start + marker.token.len();
                marker.bind_source_object();
                row.text.replace_range(start..end, &marker.token);
                continue;
            }
            unreadable = true;
            report(marker);
        }
    }
    if row.text.contains('\u{fffc}') {
        let prose = row.unmarked_text(&row.text);
        unreadable |= prose.contains('\u{fffc}') || prose.contains("(cid:");
    }
    if unreadable {
        // The paragraph is the smallest unit with an independent replay outcome.
        // Remove it before reference joining and cross-page/column batch planning.
        *input = None;
        return Some(PassthroughReason::ProtectedSource);
    }
    None
}

fn single_request_prompt(
    roles: &str,
    lang: &str,
    glossary: &str,
    mut context: String,
    source: &str,
    repair: bool,
) -> String {
    if repair {
        // Keep a rejected cache entry from serving as its own retry. The marked
        // source already carries all IDs and values, so do not repeat them here.
        context.push_str("\nThe previous reply failed validation. Translate the original text again. Copy each protected span exactly once with its original ID and contents. Keep each span with its clause and preserve all style boundaries.\n");
    }
    stage::render_prompt(roles, lang, glossary, &context, source)
}

fn python_string_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut result = String::with_capacity(value.len() + 2);
    result.push(quote);
    for ch in value.chars() {
        match ch {
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            ch if ch == quote => {
                result.push('\\');
                result.push(ch);
            }
            ch if ch.is_control() || ('\u{e000}'..='\u{f8ff}').contains(&ch) => {
                result.push_str(&format!("\\u{:04x}", ch as u32));
            }
            ch => result.push(ch),
        }
    }
    result.push(quote);
    result
}

pub(crate) fn tracking_placeholders(
    input: &stage::TranslateInput,
) -> Vec<stage::PlaceholderRecord> {
    input
        .placeholders
        .iter()
        .map(|placeholder| match placeholder {
            stage::InputPlaceholder::Formula(formula) => stage::PlaceholderRecord::Formula {
                id: formula.id,
                text: formula.token.clone(),
                pattern: formula.pattern.clone(),
                chars: Some(formula.source_chars.clone()),
            },
            stage::InputPlaceholder::Rich(rich) => stage::PlaceholderRecord::RichText {
                id: rich.id,
                left: rich.left.clone(),
                right: rich.right.clone(),
                left_pattern: rich.left_pattern.clone(),
                right_pattern: rich.right_pattern.clone(),
                chars: Some(rich.source_text.clone()),
            },
        })
        .collect()
}

pub(crate) fn access(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

fn add_page_font_styles(
    styles: &mut HashMap<String, SourceFontStyle>,
    font_ids: &[babeldoc_ir::FontId],
    font_pool: &babeldoc_ir::FontPool,
) {
    for fid in font_ids {
        let font = font_pool.get(*fid);
        styles.insert(
            font.source_key.clone(),
            SourceFontStyle {
                bold: font.style_flags.bold.unwrap_or(false),
                italic: font.style_flags.italic.unwrap_or(false),
                monospaced: font.style_flags.monospace.unwrap_or(false),
                serif: font.style_flags.serif.unwrap_or(false),
            },
        );
    }
}

pub(crate) type FontStyles = HashMap<String, SourceFontStyle>;

pub(crate) struct PageFontMaps {
    fonts: FontStyles,
    forms: HashMap<XobjId, FontStyles>,
}

impl PageFontMaps {
    pub(crate) fn new(page: &StylesAndFormulasIrPage, font_pool: &FontPool) -> Self {
        let mut fonts = FontStyles::new();
        add_page_font_styles(&mut fonts, page.fonts(), font_pool);
        let forms = page.xobjects().iter().map(|form| {
            let mut scoped = fonts.clone();
            add_page_font_styles(&mut scoped, form.fonts(), font_pool);
            (*form.xobj_id(), scoped)
        }).collect();
        Self { fonts, forms }
    }

    pub(crate) fn for_scope(&self, scope: &RenderScope) -> &FontStyles {
        match scope {
            RenderScope::PageMainStream => &self.fonts,
            RenderScope::FormXobject { xobj_id } => &self.forms[xobj_id],
        }
    }
}

#[derive(Clone)]
pub(crate) struct Job {
    pub(crate) page: usize,
    pub(crate) paragraph: usize,
    pub(crate) debug_id: Option<String>,
    pub(crate) text: String,
    pub(crate) tracker_unicode: String,
    pub(crate) vertical: bool,
    pub(crate) unicode_present: bool,
    pub(crate) layout_label: Option<String>,
    pub(crate) algorithm_row: bool,
    pub(crate) cid: bool,
    pub(crate) pure_numeric: bool,
    pub(crate) placeholder_only: bool,
    pub(crate) invisible_metadata: bool,
    pub(crate) box_y2: Option<f64>,
    pub(crate) title_paragraph: bool,
    pub(crate) token_count: usize,
    pub(crate) math_context: Option<serde_json::Value>,
    pub(crate) displays: (Option<usize>, Option<usize>),
    pub(crate) title: Option<(String, String)>,
    pub(crate) local_title: Option<(String, String)>,
    pub(crate) eligible: bool,
    pub(crate) preserved: Option<PassthroughReason>,
    pub(crate) input: Option<stage::TranslateInput>,
    pub(crate) missing_font_style: Option<FontStyleLookupError>,
    pub(crate) ineligible_reason: Option<IneligibleReason>,
    reference: Option<Arc<Vec<ReferenceFragment>>>,
}

pub(crate) fn prompt_roles(roles: &str, algorithm_rows: bool) -> Cow<'_, str> {
    if algorithm_rows {
        Cow::Owned(format!("{roles}\nIn pseudocode, treat instructions and control words such as if, then, while, do and end if as translatable prose. Preserve all protected mathematical spans."))
    } else {
        Cow::Borrowed(roles)
    }
}

impl Job {
    pub(crate) fn meets_min_length(&self, text: &str, minimum: usize) -> bool {
        babeldoc_pipeline_stages::translation::llm_only::meets_min_length(text, minimum, self.algorithm_row)
    }

    pub(crate) fn is_reference(&self) -> bool {
        self.reference.is_some()
    }

    pub(crate) fn glossary_text<'job>(&'job self, input: &'job stage::TranslateInput) -> &'job str {
        if self.is_reference() { &input.text } else { &self.tracker_unicode }
    }
}

#[derive(Clone)]
struct ReferenceFragment {
    page: usize,
    paragraph: usize,
    input: stage::TranslateInput,
    title: stage::TranslateInput,
    // Only this byte range in the original encoded paragraph may be replaced.
    replace: std::ops::Range<usize>,
    // A title can start/end inside a styled run. Keep the original tags local
    // and require their temporary copies to enclose the same side of the reply.
    opening: String,
    closing: String,
    before: String,
    after: String,
}

struct ReferenceProjection {
    plain: String,
    // Encoded and visible ranges, in source placeholder order.
    markers: Vec<(std::ops::Range<usize>, std::ops::Range<usize>)>,
}

impl ReferenceProjection {
    fn new(input: &stage::TranslateInput) -> Option<Self> {
        if input.text.contains("<ref-") || input.text.contains("</ref-") {
            return None;
        }
        let (source, ranges) = stage::checked_output(input, &input.text, false).ok()?;
        if source != input.text {
            return None;
        }
        let mut plain = String::new();
        let mut markers = Vec::with_capacity(ranges.len());
        let mut cursor = 0;
        for (encoded, index) in ranges {
            if index != markers.len() {
                return None;
            }
            plain.push_str(&source[cursor..encoded.start]);
            let start = plain.len();
            match &input.placeholders[index] {
                stage::InputPlaceholder::Formula(formula) => {
                    let value = formula.inline_value();
                    let visible = value.as_deref().unwrap_or(&formula.source_chars).trim();
                    if visible.is_empty() {
                        return None;
                    }
                    plain.push_str(visible);
                }
                stage::InputPlaceholder::Rich(style) => {
                    let content = source[encoded.clone()].strip_prefix(&style.left)?.strip_suffix(&style.right)?;
                    plain.push_str(content);
                }
            }
            cursor = encoded.end;
            markers.push((encoded, start..plain.len()));
        }
        plain.push_str(&source[cursor..]);
        Some(Self { plain, markers })
    }

    fn boundary<'a>(
        &self, input: &'a stage::TranslateInput, offset: usize, start: bool,
    ) -> Option<(usize, &'a str)> {
        let (mut raw, mut visible) = (0, 0);
        for ((encoded, plain), placeholder) in self.markers.iter().zip(&input.placeholders) {
            if offset <= plain.start {
                break;
            }
            if offset < plain.end {
                // A closing glyph can share one protected run with the title's
                // final separator (e.g. “... [Invited],”). Keep the entire run
                // anchored at the end and replay it from the original suffix.
                if let stage::InputPlaceholder::Formula(formula) = placeholder {
                    return (!start && matches!(self.plain.get(offset..plain.end)?, "," | "." | "，" | "。"))
                        .then_some((encoded.start, formula.token.as_str()));
                }
                let stage::InputPlaceholder::Rich(style) = placeholder else { return None };
                let position = encoded.start + style.left.len() + (offset - plain.start);
                return Some((position, if start { &style.left } else { &style.right }));
            }
            (raw, visible) = (encoded.end, plain.end);
        }
        Some((raw + (offset - visible), ""))
    }

    fn fragment(
        &self, job: &Job, range: std::ops::Range<usize>, index: usize,
    ) -> Option<ReferenceFragment> {
        let input = job.input.as_ref()?;
        let (start, opening) = self.boundary(input, range.start, true)?;
        let (end, closing) = self.boundary(input, range.end, false)?;
        let mut placeholders = Vec::new();
        for ((_, plain), placeholder) in self.markers.iter().zip(&input.placeholders) {
            let overlap = plain.start.max(range.start)..plain.end.min(range.end);
            if overlap.is_empty() {
                continue;
            }
            let mut placeholder = placeholder.clone();
            if let stage::InputPlaceholder::Rich(style) = &mut placeholder {
                style.source_text = self.plain.get(overlap)?.to_owned();
            }
            placeholders.push(placeholder);
        }
        let title = stage::TranslateInput {
            text: format!("{opening}{}{closing}", input.text.get(start..end)?),
            placeholders,
            original_tokens: Vec::new(),
        };
        Some(ReferenceFragment {
            page: job.page, paragraph: job.paragraph, input: input.clone(), title,
            replace: start..end, opening: opening.to_owned(), closing: closing.to_owned(),
            // Number only dispatched title parts, independently of body paragraphs.
            before: format!("<ref-{}/>", index as u128 * 2),
            after: format!("<ref-{}/>", index as u128 * 2 + 1),
        })
    }
}

fn reference_plan(
    jobs: &[Job], fragments: &[(u64, usize)], first_part: usize,
) -> Option<(String, Vec<(usize, ReferenceFragment)>)> {
    let mut source = String::new();
    let mut projections = Vec::with_capacity(fragments.len());
    for &(ordinal, index) in fragments {
        let job = &jobs[index];
        if ordinal != projections.len() as u64 || job.invisible_metadata || job.missing_font_style.is_some() {
            return None;
        }
        let projection = if let Some(input) = &job.input {
            ReferenceProjection::new(input)?
        } else if matches!(job.ineligible_reason, Some(IneligibleReason::PureNumeric
            | IneligibleReason::SingleFormulaOrUnicode | IneligibleReason::FormulaOrWhitespaceOnly))
            && job.text.chars().any(char::is_numeric)
            && job.text.chars().all(|ch| ch.is_numeric() || ch.is_whitespace()
                || "[]().,–—-".contains(ch))
        {
            // A separate reference number or page/year line has no translation
            // input. It can disambiguate the citation, but must never be sent.
            ReferenceProjection { plain: job.text.clone(), markers: Vec::new() }
        } else {
            return None;
        };
        if !source.is_empty() {
            source.push(' ');
        }
        let start = source.len();
        source.push_str(&projection.plain);
        projections.push((start, projection));
    }
    let title = reference::reference_title_range(&source)?;
    let visible_title = source.get(title.clone())?.to_owned();
    let mut parts = Vec::new();
    for (&(_, index), (start, projection)) in fragments.iter().zip(projections) {
        let from = title.start.saturating_sub(start);
        let to = title.end.saturating_sub(start).min(projection.plain.len());
        if from >= to {
            continue;
        }
        let overlap = projection.plain.get(from..to)?;
        let trimmed = overlap.trim();
        if trimmed.is_empty() {
            continue;
        }
        let from = from + (overlap.len() - overlap.trim_start().len());
        let job = &jobs[index];
        if job.input.is_none() {
            continue; // Standalone numeric line, confirmed above.
        }
        let part = projection.fragment(job, from..from + trimmed.len(), first_part + parts.len())?;
        if !part.title.unmarked_text(&part.title.text).chars().any(char::is_alphabetic) {
            continue;
        }
        if !job.eligible || job.preserved.is_some() {
            return None;
        }
        parts.push((index, part));
    }
    Some((visible_title, parts))
}

fn combine_reference_jobs(jobs: &mut [Job]) {
    let mut entries = std::collections::BTreeMap::<u64, Vec<(u64, usize)>>::new();
    for (index, job) in jobs.iter().enumerate() {
        if let Some((entry, fragment)) = reference_entry_label(job.layout_label.as_deref()) {
            entries.entry(entry).or_default().push((fragment, index));
        }
    }
    let mut next_part = 0;
    for mut fragments in entries.into_values() {
        fragments.sort_unstable();
        let plan = reference_plan(jobs, &fragments, next_part);
        // Missing/ambiguous entries and metadata-only paragraphs stay local.
        for &(_, index) in &fragments {
            let job = &mut jobs[index];
            job.eligible = false;
            job.unicode_present = false;
            if !job.invisible_metadata && job.missing_font_style.is_none() {
                job.preserved.get_or_insert(PassthroughReason::ProtectedSource);
            }
        }
        let Some((source, parts)) = plan else { continue };
        let Some(&(owner, _)) = parts.first() else { continue };
        next_part += parts.len();
        let mut text = String::new();
        let mut placeholders = Vec::new();
        let mut reference = Vec::with_capacity(parts.len());
        for (ordinal, (index, part)) in parts.into_iter().enumerate() {
            jobs[index].preserved = None;
            text.push_str(&format!("<ref-part-{ordinal}>{}{}{}</ref-part-{ordinal}>",
                part.before, part.title.text, part.after));
            placeholders.extend(part.title.placeholders.iter().cloned());
            reference.push(part);
        }
        let lead = &mut jobs[owner];
        lead.eligible = true;
        lead.unicode_present = true;
        lead.pure_numeric = false;
        lead.placeholder_only = false;
        lead.token_count = babeldoc_pipeline_stages::translation::token_count::count_tokens(&text);
        lead.tracker_unicode = source.clone();
        lead.text = source;
        lead.input = Some(stage::TranslateInput { text, placeholders, original_tokens: Vec::new() });
        lead.reference = Some(Arc::new(reference));
    }
}

type ExpandedOutput<'a> = (usize, usize, &'a stage::TranslateInput, Option<Cow<'a, str>>);

fn restore_fields(fragment: &ReferenceFragment, part: &str) -> Option<String> {
    let title = part.strip_prefix(&fragment.before)?.strip_suffix(&fragment.after)?;
    if title.contains("<ref-") || title.contains("</ref-")
        || !fragment.title.unmarked_text(title).chars().any(char::is_alphabetic)
    {
        return None;
    }
    let (checked, markers) = stage::checked_output(&fragment.title, title, fragment.title.has_measurements()).ok()?;
    if checked != title || markers.iter().enumerate().any(|(expected, (_, actual))| expected != *actual) {
        return None;
    }
    let translated = title.strip_prefix(&fragment.opening)?.strip_suffix(&fragment.closing)?;
    let mut restored = fragment.input.text.clone();
    restored.replace_range(fragment.replace.clone(), translated);
    let (checked, _) = stage::checked_output(&fragment.input, &restored, fragment.input.has_measurements()).ok()?;
    (checked == restored).then_some(restored)
}

fn reference_outputs<'a>(
    fragments: &'a [ReferenceFragment],
    output: Option<&'a str>,
) -> Vec<ExpandedOutput<'a>> {
    // Validate the whole entry before allowing any of its title fragments to land.
    let mut restored = output.and_then(reference::reference_parts)
        .filter(|parts| parts.len() == fragments.len())
        .and_then(|parts| fragments.iter().zip(parts)
            .map(|(fragment, part)| restore_fields(fragment, part)).collect::<Option<Vec<_>>>())
        .unwrap_or_default().into_iter();
    fragments.iter().map(|fragment| {
        (fragment.page, fragment.paragraph, &fragment.input, restored.next().map(Cow::Owned))
    }).collect()
}

pub(crate) fn expanded_job_output<'a>(
    job: &'a Job, input: &'a stage::TranslateInput, output: Option<&'a str>,
) -> Vec<ExpandedOutput<'a>> {
    match &job.reference {
        Some(fragments) => reference_outputs(fragments, output),
        None => vec![(job.page, job.paragraph, input, output.map(Cow::Borrowed))],
    }
}

fn origin_fields(origin: &ParagraphOrigin) -> (Option<String>, Option<String>, bool) {
    match origin {
        ParagraphOrigin::DocumentText {
            debug_id,
            raw_layout_label,
            ..
        } => {
            let debug_id = (!debug_id.0.is_empty()).then(|| debug_id.0.clone());
            let label = (!raw_layout_label.is_empty()).then(|| raw_layout_label.clone());
            let is_title = label.as_deref() == Some("title");
            (debug_id, label, is_title)
        }
        ParagraphOrigin::ContentFilterHint { .. } => (None, None, false),
    }
}

fn can_use_title_hint(
    paragraph: &StylesAndFormulasParagraph,
    formulas: &FormulaPool,
    absolute_page: usize,
    inline_values: bool,
) -> bool {
    if !inline_values {
        return true;
    }
    if paragraph.source_artwork().is_some()
        || *paragraph.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip
    {
        return false;
    }
    // Title snapshots are saved before jobs are built and can be reused across parts.
    paragraph.unicode().is_none() || stage::paragraph_parts(paragraph, formulas, absolute_page)
        .0.iter().all(|part| !matches!(part, stage::ParagraphPart::Protected(marker) if !marker.has_readable_value()))
}

/// A repository cover sometimes repeats the article title with different
/// hyphenation. Prefer the matching title above the abstract for all hints,
/// while still translating the visible cover title in its own location.
fn duplicate_cover_title(
    document: &StylesAndFormulasIrDocument,
    math: &babeldoc_pipeline_stages::translation::math_context::MathIndex,
    inline_values: bool,
) -> Option<usize> {
    let [cover, article, ..] = document.pages().as_slice() else { return None };
    if cover.page_number().0 != 0 || article.page_number().0 != 1 { return None; }
    let first_title = |page: &StylesAndFormulasIrPage| {
        page.paragraphs().iter().position(|p| origin_fields(p.origin()).2)
    };
    let abstract_heading = |p: &StylesAndFormulasParagraph| {
        p.unicode().as_deref().is_some_and(|s| {
            let s = s.trim_start();
            s.starts_with("摘要") || s.get(..8).is_some_and(|h| h.eq_ignore_ascii_case("abstract"))
                && !s[8..].starts_with(char::is_alphabetic)
        })
    };
    let i = first_title(cover)?;
    let j = first_title(article)?;
    let title = &article.paragraphs()[j];
    if cover.paragraphs().iter().any(abstract_heading)
        || !article.paragraphs()[j + 1..].iter().take(6).any(abstract_heading)
        || math.is_publication_notice(1, j)
        || *title.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip
        || !can_use_title_hint(title, article.formulas(), 1, inline_values)
    { return None; }
    let key = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect::<String>();
    let cover_key = key(cover.paragraphs()[i].unicode().as_deref()?);
    (cover_key.chars().count() >= 24 && cover_key == key(title.unicode().as_deref()?)).then_some(i)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn collect(
    document: &StylesAndFormulasIrDocument,
    root: &babeldoc_pipeline_stages::runtime::shared_context::SharedContextRoot,
    math_index: &babeldoc_pipeline_stages::translation::math_context::MathIndex,
    service: &Bound<'_, PyAny>,
    regex: &mut RegexService<'_>,
    patterns: &stage::PlaceholderPatterns,
    allow_rich: bool,
    min_text_length: usize,
    llm_only_recent_title_admission: bool,
    translate_references: bool,
) -> PyResult<(Vec<Job>, Vec<usize>, usize)> {
    let page_offset = root.page_offset();
    let cover_title = if page_offset == 0 {
        duplicate_cover_title(document, math_index, patterns.inline_values)
    } else { None };
    let mut jobs = Vec::new();
    let mut count = 0;
    let mut page_lengths = Vec::new();
    let mut first = root.first_paragraph().map(|title| {
        (
            title.debug_id.unwrap_or_default(),
            title_hint_text(title.unicode),
        )
    });
    let mut recent = root.recent_title_paragraph().map(|title| {
        (
            title.debug_id.unwrap_or_default(),
            title_hint_text(title.unicode),
        )
    });
    babeldoc_ir::known_wrong!(
        id = "H15",
        stage = "Translation",
        summary = "Matches literal layout_label == \"title\" in document order and updates SharedContextRoot first/recent title hints differently between ordinary and llm_only",
        stage2_note = "Scope document/local title hints uniformly via ParagraphLayoutRole::Title",
    );
    if first.is_none() {
        'find_first: for page in document.pages() {
            let absolute_page = page_offset + page.page_number().0 as usize;
            for (index, paragraph) in page.paragraphs().iter().enumerate() {
                if (absolute_page == 0 && cover_title == Some(index))
                    || math_index.is_publication_notice(absolute_page, index)
                    || *paragraph.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
                    continue;
                }
                let (debug_id, label, is_title) = origin_fields(paragraph.origin());
                if is_title && can_use_title_hint(paragraph, page.formulas(), absolute_page, patterns.inline_values) {
                    let snapshot =
                        babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot {
                            debug_id,
                            unicode: paragraph.unicode().clone(),
                            layout_label: label,
                        };
                    let title = (
                        snapshot.debug_id.clone().unwrap_or_default(),
                        title_hint_text(snapshot.unicode.clone()),
                    );
                    // The initial title belongs to the document root, not just
                    // this part's job builder. Later parts must retain it.
                    root.set_first_paragraph(Some(snapshot.clone()));
                    root.set_recent_title_paragraph(Some(snapshot));
                    first = Some(title.clone());
                    recent = Some(title);
                    break 'find_first;
                }
            }
        }
    }
    for (page_index, page) in document.pages().iter().enumerate() {
        let absolute_page = page_offset + page.page_number().0 as usize;
        let paragraph_len = page.paragraphs().len();
        page_lengths.push(paragraph_len);
        let font_styles = PageFontMaps::new(page, document.fonts());
        for (paragraph_index, paragraph) in page.paragraphs().iter().enumerate() {
            count += 1;
            let unicode = paragraph.unicode().clone();
            let mut tracker_unicode = if unicode.is_some() {
                paragraph_unicode(paragraph, page.formulas())
            } else {
                String::new()
            };
            let vertical = *paragraph.vertical();
            let (debug_id, label, title_paragraph) = origin_fields(paragraph.origin());
            let algorithm_row = babeldoc_pipeline_stages::shared::layout_helper::is_algorithm_row(paragraph.origin());
            let notice = math_index.is_publication_notice(absolute_page, paragraph_index);
            let title_paragraph = title_paragraph && !notice
                && !(absolute_page == 0 && cover_title == Some(paragraph_index))
                && can_use_title_hint(paragraph, page.formulas(), absolute_page, patterns.inline_values);
            let box_y2 = paragraph.bounding_box().map(|b| b.y2);
            let invisible_metadata = *paragraph.ocr_state()
                == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip;
            let mut cid_count = 0usize;
            let mut cid_total = 0usize;
            let mut placeholder_only = unicode.as_deref().is_some_and(|text| !text.is_empty());
            let mut count_character = |ch: &StylesAndFormulasCharacter| {
                cid_total += 1;
                if is_cid_placeholder(&sf_char_text(ch)) {
                    cid_count += 1;
                }
            };
            for composition in paragraph.content() {
                match composition {
                    StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                        for ch in value.characters() {
                            placeholder_only &= python_isspace(&sf_char_text(ch));
                            count_character(ch);
                        }
                    }
                    StylesAndFormulasParagraphContent::Formula { id } => {
                        for ch in &page.formulas().get(*id).characters {
                            count_character(ch);
                        }
                    }
                }
            }
            let cid = cid_count * 5 > cid_total * 4;
            let pure_numeric = unicode.as_deref().is_some_and(is_pure_numeric_text);
            if invisible_metadata {
                jobs.push(Job {
                    page: page_index,
                    paragraph: paragraph_index,
                    debug_id,
                    token_count: 0,
                    math_context: None,
                    displays: (None, None),
                    unicode_present: unicode.is_some(),
                    layout_label: label,
                    algorithm_row,
                    cid,
                    pure_numeric,
                    placeholder_only,
                    invisible_metadata: true,
                    box_y2,
                    title_paragraph,
                    text: unicode.unwrap_or_default(),
                    tracker_unicode,
                    vertical,
                    title: first.clone(),
                    local_title: recent.clone(),
                    eligible: false,
                    input: None,
                    missing_font_style: None,
                    ineligible_reason: None,
                    preserved: None,
                    reference: None,
                });
                continue;
            }
            let para_allow_rich = allow_rich
                && *paragraph.ocr_state() != babeldoc_ir::ParagraphOcrState::BackgroundOcr;
            let mut deferred_missing_font_style = None;
            let mut ineligible_reason = None;
            if title_paragraph && !llm_only_recent_title_admission {
                let title_id = debug_id.clone().unwrap_or_default();
                recent = Some((title_id.clone(), title_hint_text(unicode.clone())));
                root.set_recent_title_paragraph(Some(
                    babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot {
                        debug_id: Some(title_id),
                        unicode: unicode.clone(),
                        layout_label: label.clone(),
                    },
                ));
            }
            if first.is_none() && title_paragraph {
                let snapshot = babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot {
                    debug_id: debug_id.clone(),
                    unicode: unicode.clone(),
                    layout_label: label.clone(),
                };
                if let Some(first_snapshot) =
                    initialize_first_title(&mut first, &mut recent, snapshot)
                {
                    root.set_first_paragraph(Some(first_snapshot.clone()));
                    root.set_recent_title_paragraph(Some(first_snapshot));
                }
            }
            if let Some(text) = unicode.clone() {
                // Avoid constructing hundreds of Python regex placeholders for a protected
                // bibliography column, even if the layout detector called it plain text.
                // Translate only individually identified entries. An unsegmented
                // column cannot be safely reflowed as one bibliography item.
                let translatable_reference = translate_references && (
                    reference_entry_label(label.as_deref()).is_some()
                    || text.trim().eq_ignore_ascii_case("references")
                    || text.trim().eq_ignore_ascii_case("bibliography")
                );
                let mut preserved = if paragraph.source_artwork().is_some() {
                    Some(PassthroughReason::AmbiguousInlineArtwork)
                } else if notice || math_index.is_display_part(absolute_page, paragraph_index)
                    || (!translatable_reference
                        && (llm_only::preserve_source_layout(label.as_deref()) || preserve_source_text(&text)))
                {
                    Some(PassthroughReason::ProtectedSource)
                } else {
                    None
                };
                let mut input = if preserved.is_some() {
                    None
                } else if vertical {
                    ineligible_reason = Some(IneligibleReason::VerticalText);
                    None
                } else {
                    let paragraph_font_styles = font_styles.for_scope(paragraph.scope());
                    let input = build_input(
                        paragraph,
                        page,
                        absolute_page,
                        |start, end| math_index.inline_id(absolute_page, paragraph_index, start, end),
                        document,
                        service,
                        regex,
                        patterns,
                        para_allow_rich,
                        paragraph_font_styles,
                        &text,
                        &mut deferred_missing_font_style,
                        &mut ineligible_reason,
                    )?;
                    if !translatable_reference && let Some(prepared) = &input {
                        prepared.restore_word_spaces(&mut tracker_unicode);
                    }
                    input
                };
                if let Some(reason) = protect_unreadable_input(&mut input, patterns.inline_values,
                    |marker| can_replay_object(paragraph, page.formulas(), marker), |marker| {
                    log::warn!(target: "babeldoc.translation",
                        "page={} paragraph={} stage=translation reason=unreadable_inline_formula id={} compositions={:?} action=preserve_source",
                        absolute_page + 1, paragraph_index + 1, marker.id, marker.composition_range);
                }) {
                    preserved = Some(reason);
                }
                let displays = math_index.adjacent_displays(absolute_page, paragraph_index);
                let eligible = input.is_some();
                let math_context = if patterns.inline_values && eligible && !translatable_reference {
                    math_index.for_paragraph(absolute_page, paragraph_index)
                } else {
                    None
                };
                let passes_llm_filters = debug_id.is_some()
                    && text.chars().count() >= min_text_length
                    && !cid
                    && !pure_numeric
                    && !placeholder_only;
                let admitted = passes_llm_filters;
                if title_paragraph && llm_only_recent_title_admission && admitted {
                    recent = Some((debug_id.clone().unwrap_or_default(), text.clone()));
                    root.set_recent_title_paragraph(Some(
                        babeldoc_pipeline_stages::runtime::shared_context::TitleContextSnapshot {
                            debug_id: debug_id.clone(),
                            unicode: Some(text.clone()),
                            layout_label: label.clone(),
                        },
                    ));
                }
                // A first request and its retry use the same serialized source.
                let token_source = input.as_ref().filter(|_| patterns.inline_values)
                    .map_or(text.as_str(), |prepared| prepared.text.as_str());
                jobs.push(Job {
                    page: page_index,
                    paragraph: paragraph_index,
                    debug_id,
                    token_count: babeldoc_pipeline_stages::translation::token_count::count_tokens(token_source)
                        + context_tokens(math_context.as_ref()),
                    math_context,
                    displays,
                    unicode_present: preserved.is_none(),
                    layout_label: label,
                    algorithm_row,
                    cid,
                    pure_numeric,
                    placeholder_only,
                    invisible_metadata: false,
                    box_y2,
                    title_paragraph,
                    text,
                    tracker_unicode,
                    vertical,
                    title: first.clone(),
                    local_title: recent.clone(),
                    eligible,
                    input,
                    missing_font_style: deferred_missing_font_style,
                    ineligible_reason,
                    preserved,
                    reference: None,
                });
            } else {
                jobs.push(Job {
                    page: page_index,
                    paragraph: paragraph_index,
                    debug_id,
                    token_count: 0,
                    math_context: None,
                    displays: (None, None),
                    unicode_present: false,
                    layout_label: label,
                    algorithm_row,
                    cid,
                    pure_numeric: false,
                    placeholder_only,
                    invisible_metadata: false,
                    box_y2,
                    title_paragraph,
                    text: String::new(),
                    tracker_unicode: String::new(),
                    vertical,
                    title: first.clone(),
                    local_title: recent.clone(),
                    eligible: false,
                    input: None,
                    missing_font_style: None,
                    ineligible_reason: Some(IneligibleReason::EmptyComposition),
                    preserved: None,
                    reference: None,
                });
            }
        }
    }
    use babeldoc_pipeline_stages::translation::{glossary::normalize_source, llm_only};
    let protected = root.user_glossaries().into_iter()
        .flat_map(|glossary| glossary.entries)
        .filter(|entry| entry.source == entry.target)
        .map(|entry| normalize_source(&entry.source))
        .collect::<HashSet<_>>();
    for job in &mut jobs {
        let source = &document.pages()[job.page].paragraphs()[job.paragraph];
        if job.preserved.is_none() && (preserve_symbol_paragraph(source)
            || (job.eligible && protected.contains(&normalize_source(&job.text))))
        {
            job.preserved = Some(PassthroughReason::ProtectedSource);
            job.eligible = false;
            job.unicode_present = false;
        }
    }
    if translate_references {
        combine_reference_jobs(&mut jobs);
    }
    Ok((jobs, page_lengths, count))
}

#[allow(clippy::too_many_arguments)]
pub fn process(
    py: Python<'_>,
    mut document: StylesAndFormulasIrDocument,
    config: &Bound<'_, PyAny>,
    shared_context: &Bound<'_, PyAny>,
    mapper: &FontMapperHandle,
    dispatcher: Py<PyAny>,
    translator_service: Py<PyAny>,
    flag: CancelFlag,
    monitor: Py<PyAny>,
    drafts: Option<crate::production_stages::DraftSender>,
) -> PyResult<TranslationIrDocument> {
    let _native_font_mapper = &mapper.mapper;
    let root = crate::shared_context::root_from_handle(shared_context)?;
    let translator = translator_service.bind(py).clone();
    let supports_llm = translator
        .call_method0("probe_il_translator")?
        .extract::<bool>()?;
    let disable_rich = config
        .getattr("disable_rich_text_translate")?
        .extract::<bool>()?;
    let allow_rich = supports_llm && !disable_rich;
    let mut regex = RegexService {
        service: translator.clone(),
    };
    let formula_pattern = if supports_llm {
        LLM_FORMULA_PATTERN.to_owned()
    } else {
        legacy_pattern(&translator, "get_formular_placeholder")?
    };
    let left_pattern = legacy_pattern(&translator, "get_rich_text_left_placeholder")?;
    let right_pattern = legacy_pattern(&translator, "get_rich_text_right_placeholder")?;
    let patterns = stage::PlaceholderPatterns {
        formula: formula_pattern,
        rich_left: left_pattern,
        rich_right: right_pattern,
        inline_values: supports_llm,
    };
    let min_length = config.getattr("min_text_length")?.extract::<usize>()?;
    let (mut jobs, page_lengths, total) = collect(
        &document,
        &root,
        &root.math_index(&document),
        &translator,
        &mut regex,
        &patterns,
        allow_rich,
        min_length,
        false,
        config.getattr("translate_references").and_then(|value| value.extract::<bool>()).unwrap_or(false),
    )?;
    if config.getattr("_capture_part_index")?.extract::<usize>()? == 0
        && let Some(page) = document.pages().first().filter(|p| p.page_number().0 == 0)
    {
        use babeldoc_pipeline_stages::translation::{author_names, llm_only};
        let mut facts = llm_only::page_paragraph_facts(page);
        for (row, p) in facts.iter_mut().zip(page.paragraphs()) {
            (row.font_size, row.has_superscript) = llm_only::byline_typography(p.content(), page.styles());
        }
        if let Some(byline) = author_names::reading_byline(&facts, |index| jobs[index].input.as_ref()) {
            for (index, _) in byline.rows {
                jobs[index].eligible = false;
                jobs[index].preserved = Some(PassthroughReason::AuthorLine);
            }
        }
    }
    let workers = config
        .getattr("pool_max_workers")?
        .extract::<usize>()?
        .max(1);
    let lang_out = config.getattr("lang_out")?.extract::<String>()?;
    let custom_prompt = config
        .getattr("custom_system_prompt")
        .ok()
        .and_then(|v| v.extract::<String>().ok());
    let auto_extract = config
        .getattr("auto_extract_glossary")?
        .extract::<bool>()
        .unwrap_or(false);
    let tracking_path = config
        .call_method1("get_working_file_path", ("translate_tracking.json",))?
        .str()?
        .to_str()?
        .to_owned();
    let write_tracking =
        config.getattr("debug")?.extract::<bool>()? || !config.getattr("working_dir")?.is_none();
    let glossaries = root.get_glossaries_for_translation(auto_extract);
    let roles = stage::role_block(custom_prompt.as_deref(), &lang_out);
    let single_prompt = move |job: &Job, input: &stage::TranslateInput, text: &str, math_context: Option<&serde_json::Value>, repair: bool| {
        let context = stage::context_block(
            job.title.as_ref().filter(|(id, text)| Some(id) != job.debug_id.as_ref() && text != &job.text)
                .map(|(id, text)| (id.as_str(), text.as_str())),
            job.local_title.as_ref().filter(|(id, text)| Some(id) != job.debug_id.as_ref() && text != &job.text)
                .map(|(id, text)| (id.as_str(), text.as_str())),
            math_context,
        );
        single_request_prompt(
            &prompt_roles(&roles, job.algorithm_row), &lang_out, &stage::glossary_block(job.glossary_text(input), &glossaries),
            context, text, repair,
        )
    };
    let page_offset = root.page_offset();
    let recorder = Recorder::for_dispatcher(py, dispatcher.bind(py));
    let service = PythonService {
        dispatcher,
        recorder,
    };
    let pool = Arc::new(TranslatorPoolPair::new(
        service,
        stage::STAGE_NAME,
        workers,
        root,
    ));

    let dispatch_jobs = &jobs;

    enum AppliedOutcome {
        ContentFilter,
        Response(AppliedParagraph),
    }
    let source_document = &document;
    let (mut response_by_id, tracking) = callbacks::run(py, workers, move |runtime, progress_run| {
        let progress = progress_run
            .start(
                monitor,
                stage::STAGE_NAME,
                total as u64,
                Duration::from_millis(30),
            )
            .map_err(ProgressError::into_python)?;
        let result = runtime.block_on(async {
            let mut tasks = tokio::task::JoinSet::new();
            let mut tracking = stage::TranslationTracking {
                page: page_lengths
                    .iter()
                    .map(|count| stage::PageTracking {
                        paragraph: vec![stage::ParagraphTracking::default(); *count],
                    })
                    .collect(),
            };
            let mut page_error = None;
            let requests = BodyRequests::default();
            let mut current_page = None;
            let mut submitted = 0usize;
            let mut response_by_id = HashMap::new();
            let mut repairs = HashMap::<(usize, usize), (String, MathRequest)>::new();
            let mut jobs = dispatch_jobs.iter();
            // Keep one waiting request per worker so the gate can immediately refill,
            // without queuing an entire book ahead of completed paragraphs.
            'dispatch: loop {
                while page_error.is_none() && !requests.stopped() && tasks.len() < workers.saturating_mul(2) {
                    let Some(job) = jobs.next() else { break };
                    if current_page != Some(job.page) {
                        current_page = Some(job.page);
                        if let Err(error) = flag.checkpoint() {
                            page_error = Some(error);
                            break;
                        }
                    }
                    let page = job.page;
                    let slot = &mut tracking.page[page].paragraph[job.paragraph];
                    if job.missing_font_style.is_some() || !job.eligible {
                        progress.report(1, None).map_err(|e| e.into_python())?;
                        continue;
                    }
                    let input = job
                        .input
                        .as_ref()
                        .expect("eligible job has a translate input");
                    if !job.meets_min_length(&input.text, min_length) {
                        slot.pdf_unicode = Some(job.text.clone());
                        slot.input = Some(input.text.clone());
                        slot.original_placeholders = input.original_tokens.clone();
                        slot.placeholders = tracking_placeholders(input);
                        progress.report(1, None).map_err(|e| e.into_python())?;
                        continue;
                    }
                    slot.llm_translate_trackers
                        .push(stage::LlmTracking::default());
                    let request_text = if supports_llm {
                        let prompt = single_prompt(job, input, &input.text, job.math_context.as_ref(), false);
                        if let Some(track) = slot.llm_translate_trackers.last_mut() {
                            track.input = prompt.clone();
                        }
                        prompt
                    } else {
                        input.text.clone()
                    };
                    let admitted = spawn_request(
                        &mut tasks, Arc::clone(&pool), requests.clone(), job.clone(), request_text, supports_llm,
                        flag.clone(),
                    );
                    submitted += 1;
                    if submitted <= workers {
                        let _ = admitted.await;
                    }
                    tokio::task::yield_now().await;
                }
                let Some(joined) = tasks.join_next().await else { break };
                let Some((mut job, result)) = joined.map_err(access)?? else { continue };
                let key = (job.page, job.paragraph);
                let slot = &mut tracking.page[job.page].paragraph[job.paragraph];
                let input = job.input.as_ref().expect("admitted input");
                slot.pdf_unicode = Some(job.text.clone());
                slot.input = Some(input.text.clone());
                slot.original_placeholders = input.original_tokens.clone();
                slot.placeholders = tracking_placeholders(input);
                let mut response = match result {
                    RequestOutcome::ContentFilter => {
                        response_by_id.insert(key, AppliedOutcome::ContentFilter);
                        progress.report(1, None).map_err(ProgressError::into_python)?;
                        continue;
                    }
                    RequestOutcome::Response(response) => response,
                };
                let repair = repairs.remove(&key);
                let context = match &repair {
                    Some((_, retry)) => retry.context.as_ref(),
                    None => job.math_context.as_ref(),
                };
                let mut accepted = true;
                let mut corrected = None;
                for (page, paragraph, part, text) in expanded_job_output(&job, input, response.raw.as_deref()) {
                    let src = &source_document.pages()[page].paragraphs()[paragraph];
                    let slot = &mut tracking.page[page].paragraph[paragraph];
                    let restored = text.as_deref().map(|reply| {
                        ReadOnlyMath::from_contexts(context).check(part, reply).map(|()| reply)
                    }).transpose();
                    let (applied, failure) = match restored {
                        Ok(output) => apply_output(src, part, output.as_deref(), TranslationPath::Ordinary, slot)?,
                        Err(issue) => (AppliedParagraph::Passthrough(PassthroughReason::NoTranslatedText), Some((issue, None))),
                    };
                    let protected = context.is_some() || !part.placeholders.is_empty();
                    if supports_llm && !job.is_reference() && protected
                        && let Some((issue, _)) = failure
                        && !matches!(issue, stage::OutputError::Unchanged { .. } | stage::OutputError::NoTranslatedText)
                        && let Some(reply) = text.as_deref()
                    {
                        let can_retry = repair.is_none() && !requests.stopped();
                        let page_number = page_offset + source_document.pages()[page].page_number().0 as usize + 1;
                        log::warn!(target: "babeldoc.translation",
                            "page={page_number} paragraph={} stage=ordinary reason={} retry={can_retry}",
                            job.paragraph + 1, issue.code());
                        let track = slot.llm_translate_trackers.last_mut().unwrap();
                        track.output = reply.to_owned();
                        track.has_error = true;
                        track.error_message = issue.code().into();
                        track.fallback_to_translate = can_retry;
                        if can_retry {
                            let retry = MathRequest::new(input, job.math_context.clone());
                            let prompt = single_prompt(&job, input, &retry.text, retry.context.as_ref(), true);
                            slot.llm_translate_trackers.push(stage::LlmTracking { input: prompt.clone(), ..Default::default() });
                            job.token_count = retry.tokens();
                            repairs.insert(key, (response.request.text, retry));
                            drop(spawn_request(&mut tasks, Arc::clone(&pool), requests.clone(), job.clone(), prompt, true, flag.clone()));
                            continue 'dispatch;
                        }
                    }
                    if !job.is_reference() && let AppliedParagraph::Translated { text: output, .. } = &applied
                        && text.as_deref() != Some(output)
                    {
                        corrected = Some(output.clone());
                    }
                    accepted &= applied.send_draft(drafts.as_ref(), page, paragraph, src)?;
                    response_by_id.insert((page, paragraph), AppliedOutcome::Response(applied));
                }
                if let Some((original, _)) = repair {
                    response.request.text = original;
                    response.hit = false;
                }
                if corrected.is_some() {
                    response.raw = corrected;
                }
                if accepted && !response.hit {
                    Python::attach(|py| response.commit(translator_service.bind(py)))?;
                }
                progress.report(1, None).map_err(ProgressError::into_python)?;
            }
            if let Some(error) = page_error {
                return Err(error);
            }
            flag.checkpoint()?;
            requests.finish()?;
            Ok((response_by_id, tracking))
        });
        match result {
            Ok((response_by_id, tracking)) => {
                progress.end(None).map_err(ProgressError::into_python)?;
                Ok((response_by_id, tracking))
            }
            Err(error) => {
                let report=ProgressError::from(error);let _=progress.end(Some(report.clone()));
                Err(report.into_python())
            }
        }
    })?;

    let mut graphic_ops = std::mem::take(document.graphic_ops_mut());
    let mut graphic_states = std::mem::take(document.graphic_states_mut());
    let sf_pages = std::mem::take(document.pages_mut());
    let mut tr_pages = Vec::with_capacity(sf_pages.len());

    let mut job_meta = jobs.into_iter();
    for (page_idx, mut sf_page) in sf_pages.into_iter().enumerate() {
        let mut next_para_id = sf_page
            .paragraphs()
            .iter()
            .map(|p| p.id().0)
            .max()
            .map_or(0, |m| m + 1);
        let mut styles = sf_page.styles().clone();
        let src_paragraphs = std::mem::take(sf_page.paragraphs_mut());
        let mut out_paragraphs: Vec<TranslationParagraph> = Vec::with_capacity(src_paragraphs.len());
        let mut hint_paragraphs: Vec<TranslationParagraph> = Vec::new();

        for (para_idx, mut src_para) in src_paragraphs.into_iter().enumerate() {
            let key = (page_idx, para_idx);
            // collect emits exactly one job per source paragraph in document order.
            let job = job_meta.next().expect("source paragraph job");
            debug_assert_eq!((job.page, job.paragraph), key);
            match response_by_id.remove(&key) {
                Some(AppliedOutcome::ContentFilter) => {
                    let original_box = src_para.bounding_box().ok_or_else(|| {
                        PyRuntimeError::new_err("content-filtered paragraph has no box")
                    })?;
                    let hint_box = BoundingBox {
                        x: original_box.x,
                        y: original_box.y2,
                        x2: original_box.x2,
                        y2: original_box.y2 + 1.1,
                    };
                    let gs_id = push_graphic_ops(
                        &mut graphic_ops,
                        &mut graphic_states,
                        [GraphicOp::FillGray(0.8), GraphicOp::StrokeGray(0.8)],
                    );
                    let hint_style_id = styles.push(CharacterStyle {
                        graphic_state: gs_id,
                        font_key: Some("base".into()),
                        font_size: Some(1.0),
                    });
                    let hint_id = ParagraphId(next_para_id);
                    next_para_id += 1;
                    hint_paragraphs.push(build_content_filter_hint_paragraph(
                        hint_id,
                        *src_para.id(),
                        Some(hint_box),
                        hint_style_id,
                    ));
                    let outcome = build_passthrough_outcome(
                        src_para.content(),
                        PassthroughReason::Failed {
                            failure: babeldoc_ir::TranslationFailureKind::ContentFilter {
                                hint_paragraph_id: Some(hint_id),
                            },
                        },
                    );
                    let content = sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                    out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                }
                Some(AppliedOutcome::Response(applied)) => {
                    out_paragraphs.push(materialize_applied_paragraph(src_para, applied));
                }
                None => {
                    if let Some(reason) = job.preserved {
                        let outcome = build_passthrough_outcome(src_para.content(), reason);
                        let content = sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                        out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                        continue;
                    }
                    if job.invisible_metadata {
                        let outcome = build_passthrough_outcome(
                            src_para.content(),
                            PassthroughReason::InvisibleMetadata,
                        );
                        let content =
                            sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                        out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                        continue;
                    }
                    let skip_reason = if let Some(err) =
                        job.missing_font_style.as_ref()
                    {
                        SkipTranslationReason::MissingFontStyle {
                            error: err.key_error_message(),
                        }
                    } else if let Some(reason) = job.ineligible_reason {
                        SkipTranslationReason::NotEligible { reason }
                    } else if let Some(input) = job.input.as_ref() {
                        SkipTranslationReason::NotEligible {
                            reason: IneligibleReason::BelowMinLength {
                                chars: input.text.chars().count(),
                                min_length,
                            },
                        }
                    } else {
                        SkipTranslationReason::NotEligible {
                            reason: IneligibleReason::EmptyComposition,
                        }
                    };
                    let outcome =
                        build_skipped_translation_outcome(src_para.content(), skip_reason);
                    let content = sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
                    out_paragraphs.push(src_para.into_translation(content, Vec::new(), outcome));
                }
            }
        }
        out_paragraphs.extend(hint_paragraphs);
        *sf_page.styles_mut() = styles;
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
            std::fs::create_dir_all(parent).map_err(access)?;
        }
        std::fs::write(&tracking_path, tracking.to_json()).map_err(access)?;
    }

    document.set_graphic_ops(graphic_ops);
    document.set_graphic_states(graphic_states);
    Ok(document.into_translation(tr_pages))
}


enum RequestOutcome {
    ContentFilter,
    Response(BodyResponse),
}

fn spawn_request(
    tasks: &mut tokio::task::JoinSet<PyResult<Option<(Job, RequestOutcome)>>>,
    pool: Arc<TranslatorPoolPair>,
    requests: BodyRequests,
    job: Job,
    input: String,
    llm: bool,
    flag: CancelFlag,
) -> oneshot::Receiver<()> {
    let (admitted_tx, admitted_rx) = oneshot::channel();
    tasks.spawn(async move {
        let request = BodyRequest { kind: if llm { "llm-single" } else { "plain" }, text: input };
        let priority = 1_048_576 - job.token_count as i64;
        let request_id = format!("translate:{}:{}", job.page, job.paragraph);
        let args = request.args(job.token_count)?;
        let result = match requests.request(&pool, request_id, args, priority, || {
            let _ = admitted_tx.send(());
            !flag.is_cancelled()
        }, true).await {
            Ok(Some(value)) => RequestOutcome::Response(request.response(value)?),
            Ok(None) => return Ok(None),
            Err(crate::callbacks::CallbackError::Python(error)) => {
                let is_content_filter = Python::attach(|py| -> PyResult<bool> {
                    let class = py.import("babeldoc.babeldoc_exception.BabelDOCException")?
                        .getattr("ContentFilterError")?;
                    Ok(error.is_instance(py, &class))
                })?;
                if !is_content_filter { return Err(error); }
                RequestOutcome::ContentFilter
            }
            Err(crate::callbacks::CallbackError::Bridge(message)) => {
                return Err(crate::callbacks::BridgeError::new_err(message));
            }
        };
        Ok(Some((job, result)))
    });
    admitted_rx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(text: &str) -> stage::TranslateInput {
        stage::prepare_translated_text(&[text.to_owned()], Vec::new(), Vec::new())
    }

    fn with_formula(value: &str) -> stage::TranslateInput {
        let formula = stage::inline_placeholder("", 46, 1, "source glyphs", value);
        let text = format!("Measure {} now.", formula.token);
        stage::prepare_translated_text(&[text], vec![stage::InputPlaceholder::Formula(formula)], vec![])
    }

    #[test]
    fn project_ids_follow_source_ranges_and_reach_tracking_without_changing_the_value() {
        let mut joined = stage::inline_placeholder("", 7_002_001, 1, "RI1", "RI₁");
        joined.composition_range = 1..4;
        let mut repeated = stage::inline_placeholder("", 7_002_002, 4, "RI1", "RI₁");
        let lookup = |start, end| match (start, end) {
            (1, 4) => Some(23),
            (4, 5) => Some(46),
            _ => None,
        };
        let mut fallback = joined.clone();
        assign_source_id(&mut fallback, |_, _| None);
        assert_eq!(fallback, joined);
        assign_source_id(&mut joined, lookup);
        assign_source_id(&mut repeated, lookup);
        assert_eq!(joined.composition_range, 1..4);
        let text = format!("Compare {} with {}.", joined.token, repeated.token);
        assert_eq!(text, r#"Compare <f id="23">RI₁</f> with <f id="46">RI₁</f>."#);
        let row = stage::prepare_translated_text(&[text], vec![
            stage::InputPlaceholder::Formula(joined), stage::InputPlaceholder::Formula(repeated),
        ], vec![]);
        for (record, expected_id) in tracking_placeholders(&row).iter().zip([23, 46]) {
            let stage::PlaceholderRecord::Formula { id, text, pattern, chars } = record else { panic!() };
            assert_eq!(*id, expected_id);
            assert_eq!(text, &format!(r#"<f id="{expected_id}">RI₁</f>"#));
            assert!(pattern.contains(&expected_id.to_string()));
            assert_eq!(chars.as_deref(), Some("RI1"));
        }
    }

    #[test]
    fn unreadable_inline_formula_preserves_only_its_own_paragraph() {
        for value in ["", "  ", "formula image", "x (cid:4096)", "x\u{f03b}0.68", "\u{fffd}", "\u{fffc}"] {
            let mut rows = [Some(with_formula("RI₁")), Some(with_formula(value)), Some(input("Next paragraph."))];
            let mut reported = Vec::new();
            let reasons = rows.each_mut().map(|row| protect_unreadable_input(row, true, |_| false, |marker| {
                reported.push((marker.id, marker.composition_range.clone()));
            }));
            assert!(matches!(reasons, [None, Some(PassthroughReason::ProtectedSource), None]), "{value:?}");
            assert!(rows[0].is_some() && rows[1].is_none() && rows[2].is_some());
            assert_eq!(reported, [(46, 1..2)]);
        }
    }

    #[test]
    fn an_unreadable_title_cannot_enter_later_requests_as_context() {
        use babeldoc_ir::{DebugId, Formula, LayoutId, ParagraphLayoutRole, ParagraphOcrState};
        let bounds = BoundingBox { x: 0., y: 0., x2: 50., y2: 10. };
        let mut formulas = FormulaPool::default();
        let id = formulas.push(Formula {
            expression: None, continues_previous: false, bounding_box: bounds,
            characters: vec![], curves: vec![], forms: vec![], x_offset: 0., y_offset: 0.,
            x_advance: 12., protection_reasons: vec![],
        });
        let title = |content| StylesAndFormulasParagraph::new(
            vec![], ParagraphId(0), ParagraphOrigin::DocumentText {
                debug_id: DebugId("heading".into()), layout_id: LayoutId(0),
                layout_role: ParagraphLayoutRole::Title, raw_layout_label: "title".into(),
            }, Some(bounds), None, content, RenderScope::PageMainStream,
            Some("Introduction".into()), false, false, None, ParagraphOcrState::VisibleVector, None, None,
        );
        let unreadable = title(vec![StylesAndFormulasParagraphContent::Formula { id }]);
        assert!(!can_use_title_hint(&unreadable, &formulas, 0, true));
        assert!(can_use_title_hint(&unreadable, &formulas, 0, false));
        assert!(can_use_title_hint(&title(vec![]), &formulas, 0, true));
    }

    #[test]
    fn plain_custom_translator_keeps_its_opaque_placeholder_even_for_artwork() {
        let mut custom = with_formula("formula image");
        let stage::InputPlaceholder::Formula(marker) = &mut custom.placeholders[0] else { unreachable!() };
        marker.token = "[[asset-46]]".into();
        custom.text = "Measure [[asset-46]] now.".into();
        let mut row = Some(custom.clone());
        assert!(protect_unreadable_input(&mut row, false, |_| false, |_| panic!()).is_none());
        assert_eq!(row, Some(custom));
    }

    #[test]
    fn ordinary_retry_keeps_each_original_id_once_and_does_not_reuse_the_failed_prompt() {
        let source = r#"Compare <f id="23">RI₁</f> with <f id="46">RI₁</f>."#;
        let initial = single_request_prompt("", "zh", "", String::new(), source, false);
        let retry = single_request_prompt("", "zh", "", String::new(), source, true);
        assert_ne!(initial, retry);
        for prompt in [initial, retry] {
            let (rules, body) = prompt.rsplit_once("Now translate the following text:\n\n").unwrap();
            assert_eq!(body, source);
            assert!(!rules.contains("RI₁") && !rules.contains("{1:") && !rules.contains("{id:"));
        }
    }

    fn reference_job(ordinal: u64, input: stage::TranslateInput) -> Job {
        Job {
            page: ordinal as usize, paragraph: 3, debug_id: Some(format!("p{ordinal}")),
            text: input.text.clone(), tracker_unicode: input.text.clone(), vertical: false,
            unicode_present: true, layout_label: Some(format!("reference_entry:7:{ordinal}")), algorithm_row: false,
            cid: false, pure_numeric: false, placeholder_only: false, invisible_metadata: false,
            box_y2: None, title_paragraph: false, token_count: 0, math_context: None,
            displays: (None, None), title: None, local_title: None, eligible: true, preserved: None,
            input: Some(input), missing_font_style: None, ineligible_reason: None, reference: None,
        }
    }

    fn reference_style(id: i64, source: &str) -> stage::RichInput {
        stage::RichInput {
            id, composition_index: id as usize, left: format!(r#"<style id="{id}">"#),
            right: "</style>".into(), left_pattern: String::new(), right_pattern: String::new(),
            source_text: source.into(),
        }
    }

    #[test]
    fn bibliography_restores_metadata_and_only_dispatches_translatable_fragments() {
        let mut jobs = [
            reference_job(0, input("[1] A. Chen,")),
            reference_job(1, input("“Optical fibers")),
            reference_job(2, input("and sensors,”")),
            reference_job(3, input("Optics 12 (2022), pp. 11–20. doi:10.1234/abc")),
        ];
        combine_reference_jobs(&mut jobs);
        assert_eq!(jobs.each_ref().map(|j| j.eligible), [false, true, false, false]);
        for i in [0, 3] {
            assert!(matches!(jobs[i].preserved, Some(PassthroughReason::ProtectedSource)));
        }
        let owner = &jobs[1];
        let wire = owner.input.as_ref().unwrap();
        assert_eq!(owner.text, "Optical fibers and sensors");
        assert_eq!(wire.text, concat!(
            "<ref-part-0><ref-0/>Optical fibers<ref-1/></ref-part-0>",
            "<ref-part-1><ref-2/>and sensors<ref-3/></ref-part-1>"));
        let reply = wire.text.replace("Optical fibers", "光纤").replace("and sensors", "和传感器");
        let parts = expanded_job_output(owner, wire, Some(&reply));
        assert_eq!(parts.len(), 2);
        assert_eq!((parts[0].0, parts[0].1, parts[0].3.as_deref()), (1, 3, Some("“光纤")));
        assert_eq!((parts[1].0, parts[1].1, parts[1].3.as_deref()), (2, 3, Some("和传感器,”")));
        for invalid in [
            reply.replace("<ref-3/>", ""), reply.replace("<ref-3/>", "<ref-3/><ref-3/>"),
            reply.replace("<ref-3/>", "<ref-1/>"), reply.replace("<ref-2/>", "<ref-0/>"),
            reply.replace("和传感器<ref-3/>", "和<ref-3/>传感器"), reply.replace("和传感器", ""),
            reply.replace("<ref-part-1>", "<ref-part-0>"), String::new(),
        ] {
            let parts = expanded_job_output(owner, wire, Some(&invalid));
            assert_eq!(parts.len(), 2);
            assert!(parts.iter().all(|part| part.3.is_none()), "{invalid}");
        }
    }

    #[test]
    fn bibliography_can_read_but_never_dispatch_a_separate_number_or_year() {
        let mut jobs = [
            reference_job(0, input("[1]")),
            reference_job(1, input("A. Chen, Optical fibers, Optics")),
            reference_job(2, input("2022")),
        ];
        for i in [0, 2] {
            jobs[i].eligible = false;
            jobs[i].input = None;
            jobs[i].ineligible_reason = Some(if i == 0 {
                IneligibleReason::SingleFormulaOrUnicode
            } else {
                IneligibleReason::PureNumeric
            });
        }
        combine_reference_jobs(&mut jobs);
        assert_eq!(jobs.each_ref().map(|job| job.eligible), [false, true, false]);
        assert_eq!(jobs[1].input.as_ref().unwrap().text,
            "<ref-part-0><ref-0/>Optical fibers<ref-1/></ref-part-0>");
        for i in [0, 2] {
            assert!(matches!(jobs[i].preserved, Some(PassthroughReason::ProtectedSource)));
        }
    }

    #[test]
    fn bibliography_keeps_a_link_spanning_authors_title_and_venue() {
        let source = "[1] A. Chen, High-repetition-rate lasers, Optics 12 (2022).";
        let style = reference_style(7, source);
        let encoded = format!("{}{source}{}", style.left, style.right);
        let mut row = input(&encoded);
        row.placeholders.push(stage::InputPlaceholder::Rich(style));
        let mut jobs = [reference_job(0, row)];
        combine_reference_jobs(&mut jobs);
        let wire = jobs[0].input.as_ref().unwrap();
        assert_eq!(wire.text, r#"<ref-part-0><ref-0/><style id="7">High-repetition-rate lasers</style><ref-1/></ref-part-0>"#);
        let reply = wire.text.replace("High-repetition-rate lasers", "高重复频率激光器");
        let restored = expanded_job_output(&jobs[0], wire, Some(&reply));
        let expected = encoded.replace("High-repetition-rate lasers", "高重复频率激光器");
        assert_eq!(restored[0].3.as_deref(), Some(expected.as_str()));
        for invalid in [reply.replace("</style>", "</style>extra"),
                        reply.replace("<style", "extra<style"), reply.replace("</style>", "")] {
            assert!(expanded_job_output(&jobs[0], wire, Some(&invalid))[0].3.is_none());
        }
    }

    #[test]
    fn bibliography_preserves_protected_values_and_repeated_style_closings() {
        let number = stage::inline_placeholder("", 12, 0, "[1]", "[1]");
        let first = reference_style(1, "A. García, “Measuring ");
        let formula = stage::inline_placeholder("", 46, 2, "RI1", "RI₁ & λ");
        let last = reference_style(3, " accurately,” Optics ");
        let year = stage::inline_placeholder("", 78, 4, "2022", "2022");
        let encoded = format!("{} {}{}{}{}{}{}{}{}.", number.token,
            first.left, first.source_text, first.right, formula.token,
            last.left, last.source_text, last.right, year.token);
        let mut row = input(&encoded);
        use stage::InputPlaceholder::{Formula, Rich};
        row.placeholders = vec![Formula(number), Rich(first), Formula(formula.clone()), Rich(last), Formula(year)];
        let projection = ReferenceProjection::new(&row).unwrap();
        assert_eq!(projection.plain, "[1] A. García, “Measuring RI₁ & λ accurately,” Optics 2022.");
        let inside = projection.plain.find("RI₁").unwrap() + 1;
        assert!(projection.boundary(&row, inside, true).is_none());
        let mut jobs = [reference_job(0, row)];
        combine_reference_jobs(&mut jobs);
        let wire = jobs[0].input.as_ref().unwrap();
        assert_eq!(wire.placeholders.len(), 3);
        assert_eq!(wire.text, format!(r#"<ref-part-0><ref-0/><style id="1">Measuring </style>{}<style id="3"> accurately</style><ref-1/></ref-part-0>"#, formula.token));
        let translate = |text: &str| text.replace("Measuring ", "测量").replace(" accurately", "的精度");
        let reply = translate(&wire.text);
        let restored = expanded_job_output(&jobs[0], wire, Some(&reply));
        assert_eq!(restored[0].3.as_deref(), Some(translate(&encoded).as_str()));
        assert_eq!(restored[0].2.placeholders.len(), 5);
        for invalid in [reply.replace(&formula.token, ""), reply.replace("RI₁", "RI₂"),
                        reply.replace(&formula.token, &formula.token.repeat(2)), reply.replace("46", "78")] {
            assert!(expanded_job_output(&jobs[0], wire, Some(&invalid))[0].3.is_none());
        }
    }

    #[test]
    fn bibliography_anchors_a_protected_closing_bracket_with_its_separator() {
        let number = stage::inline_placeholder("", 44, 0, "1", "1");
        let open = stage::inline_placeholder("", 45, 2, "[", "[");
        let close = stage::inline_placeholder("", 46, 4, "],", "],");
        let title = "Ultrafast nonlinear optics in gas-filled hollow-core photonic crystal fibers";
        let authors = "7. : J. C. Travers, W. Chang, J. Nold, N. Y. Joly, and P. St. J. Russell,";
        let publication = "” J. Opt. Soc. Am. B 28(12), A11 (2011).";
        let encoded = format!("{}{authors} “{title} {}Invited{}{publication}", number.token, open.token, close.token);
        let mut row = input(&encoded);
        use stage::InputPlaceholder::Formula;
        row.placeholders = vec![Formula(number), Formula(open.clone()), Formula(close.clone())];
        let mut jobs = [reference_job(0, row)];
        combine_reference_jobs(&mut jobs);
        let wire = jobs[0].input.as_ref().unwrap();
        assert_eq!(wire.text, format!("<ref-part-0><ref-0/>{title} {}Invited{}<ref-1/></ref-part-0>",
            open.token, close.token));
        assert_eq!(wire.placeholders.len(), 2);
        let translated = |text: &str| text.replace(title, "充气空芯光子晶体光纤中的超快非线性光学").replace("Invited", "特邀");
        let reply = translated(&wire.text);
        let restored = expanded_job_output(&jobs[0], wire, Some(&reply));
        assert_eq!(restored[0].3.as_deref(), Some(translated(&encoded).as_str()));
        for invalid in [reply.replace("],", "]"), reply.replace(&close.token, ""),
                        reply.replace(&close.token, &format!("{}extra", close.token))] {
            assert!(expanded_job_output(&jobs[0], wire, Some(&invalid))[0].3.is_none());
        }
    }

    #[test]
    fn bibliography_never_extends_a_formula_boundary_into_metadata() {
        for suffix in [",” J. Opt. Soc. Am. B", ", 2022", ", doi:10.1234/abc", ",,", ",–"] {
            let value = format!("]{suffix}");
            let marker = stage::inline_placeholder("", 46, 2, &value, &value);
            let mut row = input(&marker.token);
            row.placeholders.push(stage::InputPlaceholder::Formula(marker));
            let projection = ReferenceProjection::new(&row).unwrap();
            assert!(projection.boundary(&row, 1, false).is_none(), "{suffix}");
            assert!(projection.boundary(&row, 1, true).is_none(), "{suffix}");
        }
    }

    #[test]
    fn bibliography_preserves_ambiguous_or_incomplete_entries_without_affecting_body_text() {
        let mut body = reference_job(0, input("Ordinary prose."));
        body.layout_label = Some("text".into());
        let mut jobs = [reference_job(0, input("[1] A. Chen, Optics 12 (2022).")), body];
        combine_reference_jobs(&mut jobs);
        assert!(!jobs[0].eligible && !jobs[0].unicode_present);
        assert!(jobs[1].eligible && !jobs[1].is_reference());
        let complete = "[1] A. Chen, “Optical fibers,” Optics 12 (2022).";
        for ordinal in [0, 1, 2] {
            let mut jobs = [reference_job(0, input(complete)), reference_job(ordinal, input("More"))];
            if ordinal == 1 {
                jobs[1].input = None;
                jobs[1].eligible = false;
                jobs[1].preserved = Some(PassthroughReason::AmbiguousInlineArtwork);
            }
            combine_reference_jobs(&mut jobs);
            assert!(jobs.iter().all(|j| !j.eligible && !j.is_reference()));
            if ordinal == 1 {
                assert!(matches!(jobs[1].preserved, Some(PassthroughReason::AmbiguousInlineArtwork)));
            }
        }
    }
}
