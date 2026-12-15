//! Pure ordinary-translation planning and tracking values.
//!
//! Translator calls and translator-supplied regular expressions remain in the
//! bridge's I/O-bound adapter; the data shape and deterministic request policy
//! live here so the LLM-only fallback can reuse them.

use std::num::NonZeroUsize;

use babeldoc_ir::{
    AddDebugInformationIrDocument, AddDebugInformationParagraphContent, FormulaDisposition,
    FormulaId, FormulaReport, ParagraphId, ParagraphOcrState, ParagraphOrigin,
    ParagraphTranslationOutcome, ParagraphTypesettingOutcome, PassthroughReason, RenderScope,
    SkipTranslationReason, StyleId, StylesAndFormulasIrDocument, StylesAndFormulasParagraphContent,
    TranslationFailureKind, TranslationIrDocument, TranslationParagraph,
    TranslationParagraphContent, TranslationPath, TranslationStyledUnicodeText,
    TypesettingIrDocument, TypesettingParagraphContent,
};

use super::python_semantics::{PythonJsonValue, json_dumps};
use super::token_count::count_tokens;

pub const CONTENT_FILTER_HINT: &str =
    "翻译服务检测到内容可能包含不安全或敏感内容，请您避免翻译敏感内容，感谢您的配合。";

/// Narrow surface for translator-owned Python regular expressions. The caller
/// invokes this only from a translation job after it has entered the I/O pool.
pub trait PlaceholderRegex {
    type Error;
    fn compile(&mut self, pattern: &str, ignore_case: bool) -> Result<u64, Self::Error>;
    fn find_all(&mut self, pattern: u64, text: &str) -> Result<Vec<RegexMatch>, Self::Error>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegexMatch {
    pub full: String,
    pub start: usize,
    pub end: usize,
    pub groups: Vec<Option<(usize, usize)>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaceholderPatterns {
    pub formula: String,
    pub rich_left: String,
    pub rich_right: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormulaInput {
    pub id: i64,
    pub composition_index: usize,
    pub token: String,
    pub pattern: String,
    pub source_chars: String,
    pub hint_source: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RichInput {
    pub id: i64,
    pub composition_index: usize,
    pub left: String,
    pub right: String,
    pub left_pattern: String,
    pub right_pattern: String,
    pub source_text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputPlaceholder {
    Formula(FormulaInput),
    Rich(RichInput),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranslateInput {
    pub text: String,
    pub placeholders: Vec<InputPlaceholder>,
    pub original_tokens: Vec<(String, usize)>,
}

/// Choose a token that does not occur anywhere in the source paragraph.
pub fn formula_placeholder<R: PlaceholderRegex>(
    regex: &mut R,
    paragraph: &str,
    mut id: i64,
    composition_index: usize,
    mut make: impl FnMut(i64) -> Result<(String, String), R::Error>,
    source_chars: String,
    hint_source: bool,
) -> Result<FormulaInput, R::Error> {
    loop {
        let (token, pattern) = make(id)?;
        let compiled = regex.compile(&pattern, true)?;
        if regex.find_all(compiled, paragraph)?.is_empty() {
            return Ok(FormulaInput {
                id,
                composition_index,
                token,
                pattern,
                source_chars,
                hint_source,
            });
        }
        id += 1;
    }
}

pub fn rich_placeholder<R: PlaceholderRegex>(
    regex: &mut R,
    paragraph: &str,
    mut id: i64,
    composition_index: usize,
    mut make: impl FnMut(i64) -> Result<(String, String, String, String), R::Error>,
    source_text: String,
) -> Result<RichInput, R::Error> {
    loop {
        let (left, right, left_pattern, right_pattern) = make(id)?;
        let combined = format!("{left_pattern}|{right_pattern}");
        let compiled = regex.compile(&combined, true)?;
        if regex.find_all(compiled, paragraph)?.is_empty() {
            return Ok(RichInput {
                id,
                composition_index,
                left,
                right,
                left_pattern,
                right_pattern,
                source_text,
            });
        }
        id += 1;
    }
}

pub fn original_placeholder_tokens<R: PlaceholderRegex>(
    regex: &mut R,
    patterns: &PlaceholderPatterns,
    text: &str,
) -> Result<Vec<(String, usize)>, R::Error> {
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for pattern in [&patterns.formula, &patterns.rich_left, &patterns.rich_right] {
        let id = regex.compile(pattern, true)?;
        for found in regex.find_all(id, text)? {
            *counts.entry(found.full).or_default() += 1;
        }
    }
    Ok(counts.into_iter().collect())
}

pub fn prepare_translated_text(
    parts: &[String],
    placeholders: Vec<InputPlaceholder>,
    original_tokens: Vec<(String, usize)>,
) -> TranslateInput {
    TranslateInput {
        text: parts.concat(),
        placeholders,
        original_tokens,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedPart {
    Text(String),
    Formula {
        composition_index: usize,
    },
    Rich {
        composition_index: usize,
        text: String,
        matches_source: bool,
    },
}

/// Grammar shared by the response validator and source glyph grouping.
pub(crate) const LITERAL_TAG_PATTERN: &str = r#"(?is:<!--.*?-->|</?[a-z][a-z0-9:_-]*(?:\s+[a-z_:][a-z0-9:_.-]*\s*=\s*(?:"[^"<>]*"|'[^'<>]*'|[^\s"'=<>]+))*\s*/?>)"#;
const FORMULA_PLACEHOLDER_PATTERN: &str = r"(?i:\{\s*v\s*[0-9]+\s*\})";

fn marker_pattern(input: &TranslateInput) -> regex::Regex {
    static STANDARD: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(&format!(
            "{LITERAL_TAG_PATTERN}|{FORMULA_PLACEHOLDER_PATTERN}"
        ))
        .expect("literal regex")
    });
    let custom = input
        .placeholders
        .iter()
        .flat_map(|placeholder| match placeholder {
            InputPlaceholder::Formula(formula) => [Some(formula.token.as_str()), None],
            InputPlaceholder::Rich(rich) => [Some(rich.left.as_str()), Some(rich.right.as_str())],
        })
        .flatten()
        .filter(|token| STANDARD.find(token).is_none_or(|m| m.as_str() != *token))
        .map(regex::escape)
        .collect::<Vec<_>>();
    let custom_pattern = (!custom.is_empty()).then(|| {
        regex::Regex::new(&format!("{}|{}", custom.join("|"), STANDARD.as_str()))
            .expect("escaped placeholders")
    });
    custom_pattern.unwrap_or_else(|| STANDARD.clone())
}

// Share boundaries with the glyph protector. In particular a slash in nm/RIU
// belongs to the measurement, but a following English word does not.
pub(crate) fn measurement_unit_pattern() -> String {
    let symbol = r"(?:[fpnµμumckMGT]?Ω|(?:[fpnµμumckMGT]?(?:mol|Hz|Pa|eV|[smWVAFgJKBL])|dB[mW]?|rad|rpm|ppm|RIU)(?-u:\b))(?:[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\^[+−-]?\d+)?";
    format!(r"(?:mol\.?\s*%|[%％‰]|°\s*[CF]?|{symbol})(?:\s*/\s*{symbol})*")
}

// Strip markup before comparison so tag IDs are ignored and split decimals stay intact.
fn scientific_values(text: &str) -> Vec<String> {
    use std::sync::LazyLock;
    static MARKERS: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(&format!(
            "{LITERAL_TAG_PATTERN}|{FORMULA_PLACEHOLDER_PATTERN}"
        ))
        .unwrap()
    });
    static VALUES: LazyLock<regex::Regex> = LazyLock::new(|| {
        let citation = r"\[\s*\d+(?:\s*[,–—-]\s*\d+)*\s*\]";
        let number =
            r"[+±−-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+−-]?\d+|\s*×\s*10\s*\^?\s*[+−-]?\d+)?";
        let unit = measurement_unit_pattern();
        regex::Regex::new(&format!(
            r"{citation}|{number}(?:\s*{unit})?|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+"
        ))
        .unwrap()
    });
    let clean = MARKERS.replace_all(
        text,
        |m: &regex::Captures<'_>| if m[0].starts_with('{') { " " } else { "" },
    );
    VALUES
        .find_iter(&clean)
        .map(|m| {
            m.as_str()
                .replace(char::is_whitespace, "")
                .replace('−', "-")
                .replace('％', "%")
        })
        .collect()
}

pub(crate) fn preserves_values(source: &str, translated: &str) -> bool {
    scientific_values(source) == scientific_values(translated)
}

fn preserves_structure(input: &TranslateInput, output: &str, pattern: &regex::Regex) -> bool {
    // Unlike algebraic expressions, measurements with the same unit and citation
    // ranges must keep their relative order. Different kinds can move with a clause.
    static MEASURE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        let number = r"[+±−-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[Ee][+−-]?\d+)?";
        let unit = measurement_unit_pattern();
        regex::Regex::new(&format!(
            r"^\s*{number}(?:\s*±\s*{number})?\s*({unit})?\s*$"
        ))
        .unwrap()
    });
    let formulas: std::collections::HashMap<_, _> = input
        .placeholders
        .iter()
        .filter_map(|p| match p {
            InputPlaceholder::Formula(f) => {
                let value = f.source_chars.trim();
                let kind = if value.starts_with('[')
                    && value.ends_with(']')
                    && value.contains(char::is_numeric)
                {
                    Some("citation".to_owned())
                } else if value.len() > 1 {
                    MEASURE.captures(value).map(|captures| {
                        captures
                            .get(1)
                            .map_or("number", |m| m.as_str())
                            .replace(char::is_whitespace, "")
                    })
                } else {
                    None
                };
                Some((f.token.as_str(), kind))
            }
            InputPlaceholder::Rich(_) => None,
        })
        .collect();
    let reference = input.text.starts_with("<ref-part-0>");
    let structure = |text: &str| {
        let mut ordered = std::collections::HashMap::<_, Vec<String>>::new();
        let (mut movable, fixed): (Vec<_>, Vec<_>) = pattern
            .find_iter(text)
            .map(|m| m.as_str().to_owned())
            .partition(|token| {
                if let Some(Some(kind)) = formulas.get(token.as_str()) {
                    ordered
                        .entry(kind.as_str())
                        .or_default()
                        .push(token.clone());
                }
                !reference && formulas.contains_key(token.as_str())
            });
        movable.sort_unstable();
        (movable, fixed, ordered)
    };
    let valid_tokens = structure(&input.text) == structure(output);
    if !valid_tokens || !reference {
        return valid_tokens;
    }
    let Some(source) = super::reference::reference_parts(&input.text) else {
        return false;
    };
    let Some(target) = super::reference::reference_parts(output) else {
        return false;
    };
    source.len() == target.len()
        && source.iter().zip(target).all(|(source, target)| {
            let has_source_text = pattern
                .replace_all(source, "")
                .chars()
                .any(char::is_alphabetic);
            (!has_source_text
                || pattern
                    .replace_all(target, "")
                    .chars()
                    .any(char::is_alphabetic))
                && pattern
                    .split(source)
                    .zip(pattern.split(target))
                    .all(|(source, target)| {
                        !source.chars().any(char::is_alphabetic) || !target.trim().is_empty()
                    })
        })
}

/// Resolve protected source compositions in translated reading order.
pub fn parse_output(input: &TranslateInput, output: &str) -> Option<Vec<ParsedPart>> {
    if output.trim().is_empty() && !input.text.trim().is_empty() {
        return None;
    }
    let pattern = marker_pattern(input);
    if !preserves_structure(input, output, &pattern) || !preserves_values(&input.text, output) {
        return None;
    }
    let mut pending: std::collections::HashMap<_, _> = input
        .placeholders
        .iter()
        .map(|p| {
            let start = match p {
                InputPlaceholder::Formula(f) => f.token.as_str(),
                InputPlaceholder::Rich(r) => r.left.as_str(),
            };
            (start, p)
        })
        .collect();
    let mut parts = Vec::new();
    let mut cursor = 0;
    for marker in pattern.find_iter(output) {
        let Some(placeholder) = pending.remove(marker.as_str()) else {
            continue;
        };
        // A source formula is a separate composition and cannot be embedded
        // in the translated text of a rich span.
        if marker.start() < cursor {
            return None;
        }
        if marker.start() > cursor {
            parts.push(ParsedPart::Text(output[cursor..marker.start()].to_owned()));
        }
        cursor = marker.end();
        parts.push(match placeholder {
            InputPlaceholder::Formula(f) => ParsedPart::Formula {
                composition_index: f.composition_index,
            },
            InputPlaceholder::Rich(r) => {
                let (text, _) = output[cursor..].split_once(&r.right)?;
                if !r.source_text.trim().is_empty() && text.trim().is_empty() {
                    return None;
                }
                cursor += text.len() + r.right.len();
                ParsedPart::Rich {
                    composition_index: r.composition_index,
                    text: text.to_owned(),
                    matches_source: text.replace(' ', "") == r.source_text.replace(' ', ""),
                }
            }
        });
    }
    if !pending.is_empty() {
        return None;
    }
    if cursor < output.len() {
        parts.push(ParsedPart::Text(output[cursor..].to_owned()));
    }
    Some(parts)
}

/// Render the exact glossary table format used by ILTranslator.
pub fn glossary_block(text: &str, glossaries: &[super::glossary::Glossary]) -> String {
    let active = glossaries
        .iter()
        .filter_map(|glossary| {
            let mut entries = glossary.active_entries_for_text(text);
            entries.sort();
            (!entries.is_empty()).then_some((glossary.name.clone(), entries))
        })
        .collect::<Vec<_>>();
    if active.is_empty() {
        return String::new();
    }
    let mut lines = vec![
        "## Glossary".to_owned(), String::new(),
        "Always use the glossary's **Target Term** for any occurrence of its **Source Term** (including variants, inside tags, or broken across lines).".to_owned(),
        String::new(), "Unlisted terms are translated naturally.".to_owned(), String::new(),
    ];
    for (name, entries) in active {
        lines.push(format!("### Glossary: {name}"));
        lines.push(String::new());
        lines.push("| Source Term | Target Term |\n|-------------|-------------|".to_owned());
        for (source, target) in entries {
            lines.push(format!("| {source} | {target} |"));
        }
        lines.push(String::new());
    }
    lines.join("\n")
}

pub fn role_block(custom: Option<&str>, language: &str) -> String {
    if let Some(custom) = custom.filter(|prompt| !prompt.is_empty()) {
        let mut role = custom.trim().to_owned();
        if !role.contains("Follow all rules strictly.") {
            if !role.ends_with('\n') {
                role.push('\n');
            }
            role.push_str("Follow all rules strictly.");
        }
        role
    } else {
        format!(
            "You are a professional {language} native translator who needs to fluently translate text into {language}.\n\nFollow all rules strictly."
        )
    }
}

pub fn context_block(
    first: Option<(&str, &str)>,
    recent: Option<(&str, &str)>,
    formula_hint: Option<&str>,
) -> String {
    let mut lines = Vec::new();
    if let Some((_, text)) = first {
        lines.push(format!(
            "{}. First title in the full text: {text}",
            lines.len() + 1
        ));
    }
    if let Some((recent_id, text)) = recent {
        if first.is_none_or(|(first_id, _)| first_id != recent_id) {
            lines.push(format!(
                "{}. The most recent title is: {text}",
                lines.len() + 1
            ));
        }
    }
    if let Some(hint) = formula_hint {
        lines.push(format!(
            "{}. Formula placeholder hint:\n{hint}",
            lines.len() + 1
        ));
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("## Context / Hints\n{}\n", lines.join("\n"))
    }
}

pub const STAGE_NAME: &str = "Translate Paragraphs";
pub const PROMPT_TEMPLATE: &str = "$role_block\n\n## Rules\n\n1. Keep the structure exactly unchanged: do NOT add/remove/reorder any tags, placeholders, or tokens.\n2. Keep every formula and citation marker attached to the same clause. Keep all tags unchanged (e.g., <style>, <b>, </style>).\n   - Translate human-readable text inside tags.\n   - Do NOT translate text inside <code>…</code>.\n3. Do NOT translate or alter placeholders: {v1}, {name}, %s, %d, [[...]], %%...%%.\n4. If the entire input is pure code/identifiers, return it unchanged.\n5. Translate ALL human-readable content into $lang_out.\n6. If the input contains <ref-part-N>…</ref-part-N> spans, they form one bibliography entry. Translate the titles and publication venues using the complete entry for context. Keep every <ref-N/> field and each span boundary exactly as supplied, and write nothing outside the spans.\n\n$glossary_block\n\n$context_block\n\n## Output\n\nOutput ONLY the translated $lang_out text. No explanations, no backticks, no extra text.\n\nNow translate the following text:\n\n$text_to_translate";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlaceholderRecord {
    Formula {
        id: i64,
        text: String,
        pattern: String,
        chars: Option<String>,
    },
    RichText {
        id: i64,
        left: String,
        right: String,
        left_pattern: String,
        right_pattern: String,
        chars: Option<String>,
    },
}

impl PlaceholderRecord {
    pub fn to_json_value(&self) -> PythonJsonValue {
        let mut fields = vec![(
            "type".into(),
            PythonJsonValue::String(
                match self {
                    Self::Formula { .. } => "formula",
                    Self::RichText { .. } => "rich_text",
                }
                .into(),
            ),
        )];
        match self {
            Self::Formula {
                id,
                text,
                pattern,
                chars,
            } => {
                fields.extend([
                    ("id".into(), PythonJsonValue::Integer(id.to_string())),
                    ("placeholder".into(), PythonJsonValue::String(text.clone())),
                    (
                        "regex_pattern".into(),
                        PythonJsonValue::String(pattern.clone()),
                    ),
                    (
                        "formula_chars".into(),
                        chars
                            .clone()
                            .map_or(PythonJsonValue::Null, PythonJsonValue::String),
                    ),
                ]);
            }
            Self::RichText {
                id,
                left,
                right,
                left_pattern,
                right_pattern,
                chars,
            } => {
                fields.extend([
                    ("id".into(), PythonJsonValue::Integer(id.to_string())),
                    (
                        "left_placeholder".into(),
                        PythonJsonValue::String(left.clone()),
                    ),
                    (
                        "right_placeholder".into(),
                        PythonJsonValue::String(right.clone()),
                    ),
                    (
                        "left_regex_pattern".into(),
                        PythonJsonValue::String(left_pattern.clone()),
                    ),
                    (
                        "right_regex_pattern".into(),
                        PythonJsonValue::String(right_pattern.clone()),
                    ),
                    (
                        "composition_chars".into(),
                        chars
                            .clone()
                            .map_or(PythonJsonValue::Null, PythonJsonValue::String),
                    ),
                ]);
            }
        }
        PythonJsonValue::Object(fields)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParagraphTracking {
    pub input: Option<String>,
    pub output: Option<String>,
    pub pdf_unicode: Option<String>,
    pub placeholders: Vec<PlaceholderRecord>,
    pub original_placeholders: Vec<(String, usize)>,
    pub removed_hallucinated_placeholders: Vec<(String, usize)>,
    pub llm_translate_trackers: Vec<LlmTracking>,
    pub multi_paragraph_id: Option<usize>,
    pub multi_paragraph_index: Option<usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LlmTracking {
    pub input: String,
    pub output: String,
    pub has_error: bool,
    pub error_message: String,
    pub placeholder_full_match: bool,
    pub fallback_to_translate: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PageTracking {
    pub paragraph: Vec<ParagraphTracking>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TranslationTracking {
    pub page: Vec<PageTracking>,
}

impl TranslationTracking {
    pub fn to_json(&self) -> String {
        let pages = self
            .page
            .iter()
            .map(|page| {
                let paragraphs = page
                    .paragraph
                    .iter()
                    .filter_map(|item| {
                        let (Some(input), Some(pdf_unicode)) = (&item.input, &item.pdf_unicode)
                        else {
                            return None;
                        };
                        Some(PythonJsonValue::Object(vec![
                            ("input".into(), PythonJsonValue::String(input.clone())),
                            (
                                "output".into(),
                                item.output
                                    .clone()
                                    .map_or(PythonJsonValue::Null, PythonJsonValue::String),
                            ),
                            (
                                "pdf_unicode".into(),
                                PythonJsonValue::String(pdf_unicode.clone()),
                            ),
                            (
                                "llm_translate_trackers".into(),
                                PythonJsonValue::Array(
                                    item.llm_translate_trackers
                                        .iter()
                                        .map(LlmTracking::to_json_value)
                                        .collect(),
                                ),
                            ),
                            (
                                "placeholders".into(),
                                PythonJsonValue::Array(
                                    item.placeholders
                                        .iter()
                                        .map(PlaceholderRecord::to_json_value)
                                        .collect(),
                                ),
                            ),
                            (
                                "multi_paragraph_id".into(),
                                item.multi_paragraph_id
                                    .map(|value| PythonJsonValue::Integer(value.to_string()))
                                    .unwrap_or(PythonJsonValue::Null),
                            ),
                            (
                                "multi_paragraph_index".into(),
                                item.multi_paragraph_index
                                    .map(|value| PythonJsonValue::Integer(value.to_string()))
                                    .unwrap_or(PythonJsonValue::Null),
                            ),
                            (
                                "original_placeholders".into(),
                                pairs_to_object(&item.original_placeholders),
                            ),
                            (
                                "removed_hallucinated_placeholders".into(),
                                pairs_to_object(&item.removed_hallucinated_placeholders),
                            ),
                        ]))
                    })
                    .collect();
                PythonJsonValue::Object(vec![(
                    "paragraph".into(),
                    PythonJsonValue::Array(paragraphs),
                )])
            })
            .collect();
        json_dumps(&PythonJsonValue::Object(vec![
            ("cross_page".into(), PythonJsonValue::Array(vec![])),
            ("cross_column".into(), PythonJsonValue::Array(vec![])),
            ("page".into(), PythonJsonValue::Array(pages)),
        ]))
    }
}

impl LlmTracking {
    pub(crate) fn to_json_value(&self) -> PythonJsonValue {
        PythonJsonValue::Object(vec![
            ("input".into(), PythonJsonValue::String(self.input.clone())),
            (
                "output".into(),
                PythonJsonValue::String(self.output.clone()),
            ),
            ("has_error".into(), PythonJsonValue::Bool(self.has_error)),
            (
                "error_message".into(),
                PythonJsonValue::String(self.error_message.clone()),
            ),
            (
                "placeholder_full_match".into(),
                PythonJsonValue::Bool(self.placeholder_full_match),
            ),
            (
                "fallback_to_translate".into(),
                PythonJsonValue::Bool(self.fallback_to_translate),
            ),
        ])
    }
}

fn pairs_to_object(values: &[(String, usize)]) -> PythonJsonValue {
    PythonJsonValue::Object(
        values
            .iter()
            .map(|(key, count)| (key.clone(), PythonJsonValue::Integer(count.to_string())))
            .collect(),
    )
}

pub fn request_priority(text: &str) -> i64 {
    1_048_576 - count_tokens(text) as i64
}

pub fn normalize_response_punctuation(text: &str) -> String {
    static RUN: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"[. 。…，]{20,}").expect("literal regex"));
    RUN.replace_all(text, ".").into_owned()
}

pub fn render_prompt(
    role_block: &str,
    lang_out: &str,
    glossary_block: &str,
    context_block: &str,
    text: &str,
) -> String {
    let values = [
        ("role_block", role_block),
        ("lang_out", lang_out),
        ("glossary_block", glossary_block),
        ("context_block", context_block),
        ("text_to_translate", text),
    ];
    let mut output = String::with_capacity(PROMPT_TEMPLATE.len() + text.len());
    let mut rest = PROMPT_TEMPLATE;
    while let Some(index) = rest.find('$') {
        output.push_str(&rest[..index]);
        let after_dollar = &rest[index + 1..];
        let key_len = after_dollar
            .bytes()
            .take_while(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
            .count();
        if key_len == 0 {
            output.push('$');
            rest = after_dollar;
            continue;
        }
        let key = &after_dollar[..key_len];
        let value = values
            .iter()
            .find_map(|(name, value)| (*name == key).then_some(*value))
            .expect("all prompt variables are known");
        output.push_str(value);
        rest = &after_dollar[key_len..];
    }
    output.push_str(rest);
    output
}

pub fn source_formula_ids(content: &[StylesAndFormulasParagraphContent]) -> Vec<FormulaId> {
    content
        .iter()
        .filter_map(|item| match item {
            StylesAndFormulasParagraphContent::Formula { id } => Some(*id),
            StylesAndFormulasParagraphContent::StyledSourceText { .. } => None,
        })
        .collect()
}

pub fn build_passthrough_formula_report(
    formula_ids: impl IntoIterator<Item = FormulaId>,
) -> FormulaReport {
    let mut counts: Vec<(FormulaId, usize)> = Vec::new();
    for id in formula_ids {
        if let Some((_, count)) = counts.iter_mut().find(|(existing, _)| *existing == id) {
            *count += 1;
        } else {
            counts.push((id, 1));
        }
    }
    let expected = counts.iter().map(|(id, _)| *id);
    let entries = counts
        .iter()
        .map(|(id, count)| {
            (
                *id,
                FormulaDisposition::Retained {
                    occurrences: NonZeroUsize::new(*count).expect("count >= 1"),
                },
            )
        })
        .collect();
    FormulaReport::try_new(expected, entries)
        .expect("deduplicated source formula IDs form a valid 1-to-1 FormulaReport")
}

pub fn build_translated_formula_report(
    source_ids: &[FormulaId],
    output_ids: &[FormulaId],
) -> FormulaReport {
    let mut unique_sources = Vec::new();
    for &id in source_ids {
        if !unique_sources.contains(&id) {
            unique_sources.push(id);
        }
    }
    let entries = unique_sources
        .iter()
        .map(|&id| {
            let count = output_ids.iter().filter(|&&out_id| out_id == id).count();
            let disposition = match NonZeroUsize::new(count) {
                Some(occurrences) => FormulaDisposition::Retained { occurrences },
                None => FormulaDisposition::Lost {
                    reason: "formula placeholder missing in translation output".into(),
                },
            };
            (id, disposition)
        })
        .collect();
    FormulaReport::try_new(unique_sources, entries)
        .expect("deduplicated source formula IDs form a valid 1-to-1 FormulaReport")
}

pub fn build_skipped_translation_outcome(
    content: &[StylesAndFormulasParagraphContent],
    reason: SkipTranslationReason,
) -> ParagraphTranslationOutcome {
    ParagraphTranslationOutcome::Passthrough {
        reason: PassthroughReason::Skipped { reason },
        formulas: build_passthrough_formula_report(source_formula_ids(content)),
    }
}

pub fn build_passthrough_outcome(
    content: &[StylesAndFormulasParagraphContent],
    reason: PassthroughReason,
) -> ParagraphTranslationOutcome {
    ParagraphTranslationOutcome::Passthrough {
        reason,
        formulas: build_passthrough_formula_report(source_formula_ids(content)),
    }
}

pub fn build_translated_outcome(
    source_content: &[StylesAndFormulasParagraphContent],
    output_content: &[TranslationParagraphContent],
    path: TranslationPath,
) -> ParagraphTranslationOutcome {
    let source_ids = source_formula_ids(source_content);
    let output_ids: Vec<FormulaId> = output_content
        .iter()
        .filter_map(|item| match item {
            TranslationParagraphContent::Formula { id } => Some(*id),
            TranslationParagraphContent::StyledSourceText { .. }
            | TranslationParagraphContent::TranslatedText { .. } => None,
        })
        .collect();
    ParagraphTranslationOutcome::Translated {
        path,
        formulas: build_translated_formula_report(&source_ids, &output_ids),
    }
}

/// Classify whether a post-processed translation response must passthrough instead of replacing source content.
pub fn classify_passthrough_reason(
    built_content: &[TranslationParagraphContent],
    translation_unchanged: bool,
    path: TranslationPath,
) -> Option<PassthroughReason> {
    if translation_unchanged {
        return Some(PassthroughReason::ReturnedUnchanged);
    }
    let mut has_effective = false;
    let mut has_non_text = false;
    for item in built_content {
        match item {
            TranslationParagraphContent::TranslatedText { value } => {
                if !super::python_semantics::python_strip(value.unicode()).is_empty() {
                    has_effective = true;
                    break;
                }
            }
            TranslationParagraphContent::Formula { .. }
            | TranslationParagraphContent::StyledSourceText { .. } => {
                has_non_text = true;
            }
        }
    }
    if has_effective {
        None
    } else if has_non_text {
        Some(PassthroughReason::NoTranslatedText)
    } else {
        Some(PassthroughReason::Failed {
            failure: TranslationFailureKind::EmptyResponse { path },
        })
    }
}

pub fn tr_content_to_adi_content(
    content: Vec<TranslationParagraphContent>,
) -> Vec<AddDebugInformationParagraphContent> {
    content
        .into_iter()
        .map(|c| match c {
            TranslationParagraphContent::Formula { id } => {
                AddDebugInformationParagraphContent::Formula { id }
            }
            TranslationParagraphContent::TranslatedText { value } => {
                AddDebugInformationParagraphContent::TranslatedText {
                    value: value.into_add_debug_information(),
                }
            }
            TranslationParagraphContent::StyledSourceText { value } => {
                let cs = value
                    .characters()
                    .iter()
                    .cloned()
                    .map(|ch| {
                        let payload = ch.payload().clone().into_add_debug_information();
                        ch.into_add_debug_information(payload)
                    })
                    .collect();
                AddDebugInformationParagraphContent::StyledSourceText {
                    value: value.into_add_debug_information(cs),
                }
            }
        })
        .collect()
}

pub fn build_content_filter_hint_paragraph(
    id: ParagraphId,
    source_paragraph_id: ParagraphId,
    bounding_box: Option<babeldoc_ir::BoundingBox>,
    style_id: StyleId,
) -> TranslationParagraph {
    TranslationParagraph::new(
        Vec::new(),
        id,
        ParagraphOrigin::ContentFilterHint {
            source_paragraph_id,
        },
        bounding_box,
        Some(style_id),
        vec![TranslationParagraphContent::TranslatedText {
            value: TranslationStyledUnicodeText::new(
                None,
                Some(style_id),
                CONTENT_FILTER_HINT.to_owned(),
            ),
        }],
        Vec::new(),
        RenderScope::PageMainStream,
        Some(CONTENT_FILTER_HINT.to_owned()),
        false,
        false,
        None,
        ParagraphOcrState::VisibleVector,
        None,
        ParagraphTranslationOutcome::Translated {
            path: TranslationPath::Ordinary,
            formulas: FormulaReport::empty(),
        },
    )
}

pub fn skip_translation_to_translation(
    mut doc: StylesAndFormulasIrDocument,
) -> TranslationIrDocument {
    let pages = std::mem::take(doc.pages_mut())
        .into_iter()
        .map(|mut page| {
            let xobjects = page
                .xobjects()
                .iter()
                .cloned()
                .map(|x| x.into_translation())
                .collect();
            let layouts = page
                .layouts()
                .iter()
                .cloned()
                .map(|l| l.into_translation())
                .collect();
            let rects = page
                .debug_rectangles()
                .iter()
                .cloned()
                .map(|r| r.into_translation())
                .collect();
            let labels = page
                .debug_labels()
                .iter()
                .cloned()
                .map(|l| l.into_translation())
                .collect();
            let chars = page
                .ungrouped_characters()
                .iter()
                .cloned()
                .map(|c| {
                    let payload = c.payload().clone().into_translation();
                    c.into_translation(payload)
                })
                .collect();
            let curves = page
                .curves()
                .iter()
                .cloned()
                .map(|c| c.into_translation())
                .collect();
            let forms = page
                .forms()
                .iter()
                .cloned()
                .map(|f| f.into_translation())
                .collect();
            let paragraphs = std::mem::take(page.paragraphs_mut())
                .into_iter()
                .map(|mut para| {
                    let outcome = if *para.ocr_state() == ParagraphOcrState::InvisibleMetadataSkip {
                        build_passthrough_outcome(
                            para.content(),
                            PassthroughReason::InvisibleMetadata,
                        )
                    } else {
                        build_skipped_translation_outcome(
                            para.content(),
                            SkipTranslationReason::SkipTranslationFlag,
                        )
                    };
                    let content = std::mem::take(para.content_mut())
                        .into_iter()
                        .map(|c| match c {
                            StylesAndFormulasParagraphContent::Formula { id } => {
                                TranslationParagraphContent::Formula { id }
                            }
                            StylesAndFormulasParagraphContent::StyledSourceText { mut value } => {
                                let cs = std::mem::take(value.characters_mut())
                                    .into_iter()
                                    .map(|ch| {
                                        let payload = ch.payload().clone().into_translation();
                                        ch.into_translation(payload)
                                    })
                                    .collect();
                                TranslationParagraphContent::StyledSourceText {
                                    value: value.into_translation(cs),
                                }
                            }
                        })
                        .collect();
                    para.into_translation(content, Vec::new(), outcome)
                })
                .collect();
            page.into_translation(
                xobjects, layouts, rects, labels, paragraphs, chars, curves, forms,
            )
        })
        .collect();
    doc.into_translation(pages)
}

pub fn skip_translation_to_add_debug_information(
    mut doc: StylesAndFormulasIrDocument,
) -> AddDebugInformationIrDocument {
    let pages = std::mem::take(doc.pages_mut())
        .into_iter()
        .map(|mut page| {
            let xobjects = page
                .xobjects()
                .iter()
                .cloned()
                .map(|x| x.into_add_debug_information())
                .collect();
            let layouts = page
                .layouts()
                .iter()
                .cloned()
                .map(|l| l.into_add_debug_information())
                .collect();
            let rects = page
                .debug_rectangles()
                .iter()
                .cloned()
                .map(|r| r.into_add_debug_information())
                .collect();
            let labels = page
                .debug_labels()
                .iter()
                .cloned()
                .map(|l| l.into_add_debug_information())
                .collect();
            let chars = page
                .ungrouped_characters()
                .iter()
                .cloned()
                .map(|c| {
                    let payload = c.payload().clone().into_add_debug_information();
                    c.into_add_debug_information(payload)
                })
                .collect();
            let curves = page
                .curves()
                .iter()
                .cloned()
                .map(|c| c.into_add_debug_information())
                .collect();
            let forms = page
                .forms()
                .iter()
                .cloned()
                .map(|f| f.into_add_debug_information())
                .collect();
            let paragraphs = std::mem::take(page.paragraphs_mut())
                .into_iter()
                .map(|mut para| {
                    let outcome = if *para.ocr_state() == ParagraphOcrState::InvisibleMetadataSkip {
                        build_passthrough_outcome(
                            para.content(),
                            PassthroughReason::InvisibleMetadata,
                        )
                    } else {
                        build_skipped_translation_outcome(
                            para.content(),
                            SkipTranslationReason::SkipTranslationFlag,
                        )
                    };
                    let content = std::mem::take(para.content_mut())
                        .into_iter()
                        .map(|c| match c {
                            StylesAndFormulasParagraphContent::Formula { id } => {
                                AddDebugInformationParagraphContent::Formula { id }
                            }
                            StylesAndFormulasParagraphContent::StyledSourceText { mut value } => {
                                let cs = std::mem::take(value.characters_mut())
                                    .into_iter()
                                    .map(|ch| {
                                        let payload =
                                            ch.payload().clone().into_add_debug_information();
                                        ch.into_add_debug_information(payload)
                                    })
                                    .collect();
                                AddDebugInformationParagraphContent::StyledSourceText {
                                    value: value.into_add_debug_information(cs),
                                }
                            }
                        })
                        .collect();
                    para.into_add_debug_information(content, Vec::new(), outcome)
                })
                .collect();
            page.into_add_debug_information(
                xobjects, layouts, rects, labels, paragraphs, chars, curves, forms,
            )
        })
        .collect();
    doc.into_add_debug_information(pages)
}

pub fn skip_translation_to_typesetting(
    mut doc: StylesAndFormulasIrDocument,
) -> TypesettingIrDocument {
    let pages = std::mem::take(doc.pages_mut())
        .into_iter()
        .map(|mut page| {
            let xobjects = page
                .xobjects()
                .iter()
                .cloned()
                .map(|x| x.into_typesetting())
                .collect();
            let layouts = page
                .layouts()
                .iter()
                .cloned()
                .map(|l| l.into_typesetting())
                .collect();
            let rects = page
                .debug_rectangles()
                .iter()
                .cloned()
                .map(|r| r.into_typesetting())
                .collect();
            let labels = page
                .debug_labels()
                .iter()
                .cloned()
                .map(|l| l.into_typesetting(None, Vec::new()))
                .collect();
            let chars = page
                .ungrouped_characters()
                .iter()
                .cloned()
                .map(|c| {
                    let payload = c.payload().clone().into_typesetting();
                    c.into_typesetting(payload)
                })
                .collect();
            let curves = page
                .curves()
                .iter()
                .cloned()
                .map(|c| c.into_typesetting(None))
                .collect();
            let forms = page
                .forms()
                .iter()
                .cloned()
                .map(|f| f.into_typesetting(None))
                .collect();
            let paragraphs = std::mem::take(page.paragraphs_mut())
                .into_iter()
                .map(|mut para| {
                    let outcome = if *para.ocr_state() == ParagraphOcrState::InvisibleMetadataSkip {
                        build_passthrough_outcome(
                            para.content(),
                            PassthroughReason::InvisibleMetadata,
                        )
                    } else {
                        build_skipped_translation_outcome(
                            para.content(),
                            SkipTranslationReason::SkipTranslationFlag,
                        )
                    };
                    let mut content = Vec::new();
                    for comp in std::mem::take(para.content_mut()) {
                        match comp {
                            StylesAndFormulasParagraphContent::Formula { id } => {
                                content.push(TypesettingParagraphContent::Formula { id });
                            }
                            StylesAndFormulasParagraphContent::StyledSourceText { mut value } => {
                                for ch in std::mem::take(value.characters_mut()) {
                                    let payload = ch.payload().clone().into_typesetting();
                                    content.push(TypesettingParagraphContent::RenderedCharacter {
                                        value: ch.into_typesetting(payload),
                                    });
                                }
                            }
                        }
                    }
                    let source_bounding_box = *para.bounding_box();
                    para.into_typesetting(
                        source_bounding_box,
                        content,
                        None,
                        outcome,
                        ParagraphTypesettingOutcome::PassthroughPreserved,
                    )
                })
                .collect();
            page.into_typesetting(
                xobjects, layouts, rects, labels, paragraphs, chars, curves, forms,
            )
        })
        .collect();
    doc.into_typesetting(pages)
}
