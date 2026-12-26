//! Pure ordinary-translation planning and tracking values.
//!
//! Translator calls and translator-supplied regular expressions remain in the
//! bridge's I/O-bound adapter; the data shape and deterministic request policy
//! live here so the LLM-only fallback can reuse them.

use std::{borrow::Cow, num::NonZeroUsize};

use babeldoc_ir::{
    AddDebugInformationIrDocument, AddDebugInformationParagraphContent, FormulaDisposition,
    FormulaPool, FormulaProtectionReason, StylesAndFormulasCharacter, StylesAndFormulasParagraph,
    FormulaId, FormulaReport, ParagraphId, ParagraphOcrState, ParagraphOrigin,
    ParagraphTranslationOutcome, ParagraphTypesettingOutcome, PassthroughReason, RenderScope,
    SkipTranslationReason, StyleId, StylesAndFormulasIrDocument, StylesAndFormulasParagraphContent,
    TranslationFailureKind, TranslationIrDocument, TranslationParagraph,
    TranslationParagraphContent, TranslationPath, TranslationStyledUnicodeText,
    TypesettingIrDocument, TypesettingParagraphContent,
};

use super::python_semantics::{PythonJsonValue, json_dumps};
use super::token_count::count_tokens;
use crate::shared::layout_helper::CharacterLike;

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
    pub inline_values: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormulaInput {
    pub id: i64,
    pub composition_range: std::ops::Range<usize>,
    pub token: String,
    pub pattern: String,
    pub source_chars: String,
    pub is_list_marker: bool,
}

impl FormulaInput {
    /// Only tokens created for the LLM have an inline, readable value.
    pub(super) fn encoded_inline_value(&self) -> Option<&str> {
        self.token.strip_prefix(&format!(r#"<f id="{}">"#, self.id))?.strip_suffix("</f>")
    }

    pub fn inline_value(&self) -> Option<Cow<'_, str>> {
        let value = self.encoded_inline_value()?;
        // Decode ampersands last so a literal `&lt;` survives exactly one pass.
        Some(if value.contains('&') {
            Cow::Owned(value.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))
        } else {
            Cow::Borrowed(value)
        })
    }

    pub fn has_readable_value(&self) -> bool {
        static UNREADABLE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(r"(?i:\(cid:\s*\d+\)|\bformula image\b)").unwrap()
        });
        self.inline_value().is_some_and(|value| {
            !value.trim().is_empty() && !UNREADABLE.is_match(&value)
                && !value.chars().any(|ch| ch.is_control() || matches!(ch,
                    '\u{fffc}' | '\u{fffd}' | '\u{e000}'..='\u{f8ff}' | '\u{f0000}'..='\u{ffffd}'
                    | '\u{100000}'..='\u{10fffd}'))
        })
    }

    /// U+FFFC is an object reference, never a transcription of the formula.
    pub fn is_source_object(&self) -> bool {
        self.encoded_inline_value() == Some("\u{fffc}")
    }

    pub fn bind_source_object(&mut self) {
        self.token = format!("<f id=\"{}\">\u{fffc}</f>", self.id);
        self.pattern = regex::escape(&self.token);
    }

    /// Bind a source occurrence before any request splitting or retries.
    pub fn assign_inline_id(&mut self, id: i64) {
        let value = self.encoded_inline_value().expect("only inline objects have registered ids");
        self.token = format!(r#"<f id="{id}">{value}</f>"#);
        self.pattern = regex::escape(&self.token);
        self.id = id;
    }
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

impl RichInput {
    pub fn matches_source(&self, text: &str) -> bool {
        text.replace(' ', "") == self.source_text.replace(' ', "")
    }

    pub fn content_after_opening<'text>(&self, tail: &'text str) -> Option<&'text str> {
        let literal_closings = self.source_text.matches(&self.right).count();
        let (closing, _) = tail.match_indices(&self.right).nth(literal_closings)?;
        let content = &tail[..closing];
        if !self.source_text.trim().is_empty() && content.trim().is_empty() {
            return None;
        }
        Some(content)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputPlaceholder {
    Formula(FormulaInput),
    Rich(RichInput),
}

impl InputPlaceholder {
    /// A displayed equation is replayed in its own PDF region. Its marker
    /// terminates the introducing paragraph and owns no inline glyphs.
    pub fn is_display(&self) -> bool {
        matches!(self, Self::Formula(f) if f.composition_range.is_empty() && f.token == "<eq/>")
    }

    pub fn opening(&self) -> &str {
        match self {
            Self::Formula(formula) => &formula.token,
            Self::Rich(style) => &style.left,
        }
    }

    pub fn marker_id(&self) -> i64 {
        match self {
            Self::Formula(formula) => formula.id,
            Self::Rich(style) => style.id,
        }
    }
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
    is_list_marker: bool,
) -> Result<FormulaInput, R::Error> {
    loop {
        let (token, pattern) = make(id)?;
        let compiled = regex.compile(&pattern, true)?;
        if regex.find_all(compiled, paragraph)?.is_empty() {
            return Ok(FormulaInput {
                id,
                composition_range: composition_index..composition_index + 1,
                token,
                pattern,
                source_chars,
                is_list_marker,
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
        let compiled = regex.compile(&left_pattern, true)?;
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

// The source glyph protector keeps compound units such as nm/RIU together.
pub(crate) fn measurement_unit_pattern() -> String {
    let symbol = r"(?:[fpnµμumckMGT]?Ω|(?:[fpnµμumckMGT]?(?:mol|Hz|Pa|eV|bit|b/s|[smWVAFgJKBL])|dB[mW]?|rad|rpm|ppm|RIU)(?-u:\b))(?:[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\^[+−-]?\d+)?";
    format!(r"(?:mol\.?\s*%|[%％‰]|°\s*[CF]?|{symbol})(?:\s*/\s*{symbol})*")
}

fn measurements(input: &TranslateInput) -> impl Iterator<Item = &FormulaInput> {
    input.placeholders.iter().filter_map(|placeholder| match placeholder {
        InputPlaceholder::Formula(formula) if !formula.is_list_marker && is_measurement_source(&formula.source_chars) => Some(formula),
        _ => None,
    })
}

fn is_measurement_source(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.chars().any(char::is_numeric) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if ["fig.", "eq.", "table", "ref.", "sec."]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        return false;
    }
    trimmed.chars().any(char::is_numeric)
}

fn normalize_measurement(value: &str) -> String {
    value
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .map(|ch| match ch {
            '−' => '-',
            '％' => '%',
            '０'..='９' => char::from_u32(ch as u32 - '０' as u32 + '0' as u32).unwrap(),
            _ => ch,
        })
        .collect()
}

// A bare integer before a Chinese classifier can be the translation of a
// spelled-out count. Never spend such a count on a unit, decimal, or sign.
fn count_words(prose: &str) -> [usize; 21] {
    const WORDS: [&str; 21] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen", "twenty",
    ];
    let mut counts = [0; 21];
    for word in prose.split(|c: char| !c.is_alphanumeric() && !matches!(c, '-' | '‐' | '‑' | '_')) {
        if let Some(i) = WORDS.iter().position(|w| word.eq_ignore_ascii_case(w)) {
            counts[i] += 1;
        }
    }
    counts
}

pub(crate) fn quantity_pattern() -> &'static regex::Regex {
    static QUANTITY: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        let unit = measurement_unit_pattern();
        let number = r"[+−-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:\s*[×x]\s*10\s*\^?\s*[+−-]?\d+)?";
        regex::Regex::new(&format!(r"{number}(?:\s*(?P<unit>{unit}))?")).expect("measurement pattern is valid")
    });
    &QUANTITY
}

pub fn measurement_offset(text: &str, normalized: &str) -> Option<usize> {
    static PROTECTED: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r#"<f id="[1-9][0-9]*">[^<>]*</f>|\{(?:v\d+|\d+:[^{}\r\n]*)\}|</?[a-zA-Z][^>]*>|\[[\d\s,–—-]+\]"#).unwrap()
    });
    let mut start = 0;
    let protected = PROTECTED.find_iter(text).map(|marker| marker.range());
    for excluded in protected.chain([text.len()..text.len()]) {
        if let Some(quantity) = quantity_pattern().find_iter(&text[start..excluded.start])
            .find(|quantity| normalize_measurement(quantity.as_str()) == normalized)
        {
            return Some(start + quantity.start());
        }
        start = excluded.end;
    }
    None
}

pub fn measurement_placeholder(
    paragraph: &str,
    id: i64,
    composition_index: usize,
    source_chars: &str,
) -> Option<FormulaInput> {
    let value = source_chars.trim();
    if value.contains(['\r', '\n']) || quantity_pattern().find(value)?.as_str() != value {
        return None;
    }
    Some(inline_placeholder(paragraph, id, composition_index, source_chars, value))
}

pub fn sf_char_text(character: &StylesAndFormulasCharacter) -> Cow<'_, str> {
    character.char_unicode_cow().unwrap()
}

fn character_text(values: &[StylesAndFormulasCharacter]) -> String {
    let parts = character_fragments(values);
    compose_input_text(&parts)
}

pub fn raw_character_text(characters: &[StylesAndFormulasCharacter]) -> String {
    characters.iter().map(sf_char_text).collect()
}

#[derive(Clone)]
pub enum InputTextPart {
    Character {
        text: String,
        coords: Option<(f64, f64, f64, f64)>,
    },
    Text(String),
}

pub fn character_fragments(characters: &[StylesAndFormulasCharacter]) -> Vec<InputTextPart> {
    characters
        .iter()
        .map(|character| {
            let bounds = character.bounding_box();
            InputTextPart::Character {
                text: sf_char_text(character).into_owned(),
                coords: Some((bounds.x, bounds.y, bounds.x2, bounds.y2)),
            }
        })
        .collect()
}

/// Only for prose after formula classification. Never apply this to a whole
/// prompt, formula value, linked run, or the glyphs retained for PDF replay.
pub fn readable_prose(text: &str) -> Cow<'_, str> {
    if !text.contains('_') { return Cow::Borrowed(text); }
    static WORDS: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\b[A-Za-z]{2,}(?:_[A-Za-z]{2,})+\b").unwrap()
    });
    let mut out = Cow::Borrowed(text);
    for name in WORDS.find_iter(text) {
        let left = &text[..name.start()];
        let right = &text[name.end()..];
        if left.ends_with(['/', '\\', '@', '.', '`']) || left.ends_with("--") || right.starts_with(['/', '\\', '@', '`', '('])
            || right.strip_prefix('.').is_some_and(|tail| tail.starts_with(char::is_alphanumeric))
            || right.trim_start().starts_with(['=', '≔']) || right.trim_start().starts_with(":=") { continue; }
        for (pos, _) in name.as_str().match_indices('_') {
            let i = name.start() + pos;
            out.to_mut().replace_range(i..i+1, " ");
        }
    }
    out
}

pub fn prose_fragments(characters: &[StylesAndFormulasCharacter], before_number: bool) -> Vec<InputTextPart> {
    let mut parts = character_fragments(characters);
    if !parts.iter().any(|p| matches!(p, InputTextPart::Character { text, .. } if text == "_"))
        || characters.iter().any(|c| c.link_anchor_id().is_some_and(|link| link > 0)) { return parts; }
    let source = raw_character_text(characters);
    let mut readable = readable_prose(&source);
    // The number already belongs to the following object. Only a word's final
    // delimiter may turn into a space here, never a protected name or script.
    if before_number && let Some(left) = source.strip_suffix('_') {
        let word = left.rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_').next().unwrap_or_default();
        if word.len() >= 2 && word.bytes().all(|c| c.is_ascii_alphabetic()) {
            readable.to_mut().replace_range(left.len().., " ");
        }
    }
    let mut offset = 0;
    for part in &mut parts {
        if let InputTextPart::Character { text, .. } = part {
            if text == "_" && readable.as_bytes()[offset] == b' ' { *text = " ".into(); }
            offset += text.len();
        }
    }
    parts
}

fn python_whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

fn append_character_text(output: &mut String, text: &str) {
    let normalized = crate::shared::layout_helper::normalize_unicode_nfkc(text);
    for glyph in normalized.chars() {
        if python_whitespace(glyph) {
            if !output.ends_with(' ') {
                output.push(' ');
            }
        } else {
            output.push(glyph);
        }
    }
}

pub fn compose_input_text(parts: &[InputTextPart]) -> String {
    let mut distances = parts
        .windows(2)
        .filter_map(|pair| match (&pair[0], &pair[1]) {
            (
                InputTextPart::Character {
                    coords: Some((_, _, first_x2, _)),
                    ..
                },
                InputTextPart::Character {
                    coords: Some((second_x, _, _, _)),
                    ..
                },
            ) => {
                let distance = second_x - first_x2;
                (distance > 1.0).then_some(distance)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    distances.sort_by(f64::total_cmp);
    distances.dedup_by(|left, right| left == right);
    let median = match distances.as_slice() {
        [] => 1.0,
        [only] => *only,
        many => many[1],
    };
    let mut output = String::new();
    for (index, part) in parts.iter().enumerate() {
        match part {
            InputTextPart::Text(text) if text == " " && output.ends_with(' ') => continue,
            InputTextPart::Text(text) => output.push_str(text),
            InputTextPart::Character { text, coords } => {
                append_character_text(&mut output, text);
                if text == " " {
                    continue;
                }
                if let (
                    Some((x, y, x2, _)),
                    Some(InputTextPart::Character {
                        coords: Some((next_x, _, next_x2, next_y2)),
                        text: next_text,
                    }),
                ) = (coords, parts.get(index + 1))
                {
                    let distance = next_x - x2;
                    let char_width = (x2 - x).max(next_x2 - next_x);
                    let newline = *next_y2 < *y || *next_x2 < *x - char_width * 10.0;
                    if newline && output.strip_suffix(text).is_some_and(|left| {
                        crate::shared::layout_helper::split_word_at_line_end(left, text, next_text)
                    }) {
                        if crate::shared::layout_helper::is_discretionary_hyphen(text) {
                            output.pop();
                        }
                    } else if (distance >= median || newline) && !output.ends_with(' ') {
                        output.push(' ');
                    }
                }
            }
        }
    }
    crate::translation::python_semantics::python_strip(&output).to_owned()
}

pub enum ParagraphPart<'source> {
    Space,
    Protected(FormulaInput),
    Prose(usize, &'source babeldoc_ir::StylesAndFormulasStyledSourceText, bool),
}

pub fn first_marker_id(paragraph: &StylesAndFormulasParagraph, absolute_page: usize) -> i64 {
    (paragraph.id().0 as i64) * 1000 + (absolute_page as i64) * 1_000_000 + 1
}

// A DOI can wrap exactly at the slash, leaving only its prefix in the protected
// URL. Check the actual glyphs before adding a synthetic word boundary.
fn wrapped_reference_doi(
    origin: &ParagraphOrigin,
    prefix: &[StylesAndFormulasCharacter],
    suffix: &[StylesAndFormulasCharacter],
) -> bool {
    let ParagraphOrigin::DocumentText { raw_layout_label, .. } = origin else { return false };
    if crate::shared::layout_helper::reference_entry_label(Some(raw_layout_label)).is_none() {
        return false;
    }
    static PREFIX: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)^(?:(?:https?://)?(?:dx\.)?doi\.org/)?10\.[0-9]{4,9}/$").unwrap()
    });
    if !PREFIX.is_match(&raw_character_text(prefix)) { return false; }
    let tail = raw_character_text(suffix);
    tail.starts_with(|c: char| c.is_ascii_alphanumeric())
        && tail.bytes().any(|b| b.is_ascii_digit())
        && tail.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._;()/:".contains(&b))
}

pub fn paragraph_parts<'source>(
    paragraph: &'source StylesAndFormulasParagraph,
    formulas: &FormulaPool,
    absolute_page: usize,
) -> (Vec<ParagraphPart<'source>>, i64) {
    use StylesAndFormulasParagraphContent::{Formula, StyledSourceText};
    let content = paragraph.content();
    let text = paragraph.unicode().as_deref().unwrap();
    let mut next_id = first_marker_id(paragraph, absolute_page);
    let glyphs = |index: usize| match &content[index] {
        Formula { id } => formulas.get(*id).characters.as_slice(),
        StyledSourceText { value } => value.characters().as_slice(),
    };
    let mut parts = Vec::with_capacity(content.len());
    let mut next_index = 0;
    for group in content.chunk_by(|_, current| matches!(current,
        Formula { id } if formulas.get(*id).continues_previous)) {
        let index = next_index;
        next_index += group.len();
        // A graphic has no leading text glyph to carry the space. Scripted
        // variables can also start after a real gap with no encoded space.
        if index > 0 && let (StyledSourceText { value }, Formula { id }) = (&content[index - 1], &group[0])
            && !*value.literal_reference()
            && let Some(last) = value.characters().last()
            && last.link_anchor_id().is_none()
            && sf_char_text(last).ends_with(|c: char| c.is_ascii_alphabetic())
        {
            let left = last.bounding_box();
            let right = &formulas.get(*id).bounding_box;
            let em = left.y2 - left.y;
            if em > 0. && right.x - left.x2 >= (em * 0.18).max(1.0)
                && left.y < right.y2 && left.y2 > right.y
            {
                parts.push(ParagraphPart::Space);
            }
        }
        if index > 0
            && let Some(previous) = glyphs(index - 1).last()
            && let Some(current) = glyphs(index).first()
            && current.bounding_box().x < previous.bounding_box().x
            && current.bounding_box().y2 < previous.bounding_box().y
            && !sf_char_text(previous).ends_with(['-', '‐', '‑'])
            && !sf_char_text(current).starts_with([',', '.', ';', ')', ']'])
            && !(sf_char_text(previous).ends_with('/')
                && matches!((&content[index - 1], &group[0]), (Formula { .. }, StyledSourceText { .. }))
                && wrapped_reference_doi(paragraph.origin(), glyphs(index - 1), glyphs(index)))
        {
            parts.push(ParagraphPart::Space);
        }
        let mut marker = match &group[0] {
            StyledSourceText { value } if !*value.literal_reference() => {
                // A superscript can touch the conjunction after a quantity.
                // Separate the words in the request only, never edit the PDF glyphs.
                if index > 0 && let Formula { id } = &content[index - 1]
                    && formulas.get(*id).expression.as_deref().is_some_and(|s| s.contains(|c: char| c.is_ascii_digit()))
                    && value.characters().first().is_some_and(|ch| ch.link_anchor_id().is_none())
                    && matches!(raw_character_text(&value.characters()[..value.characters().len().min(4)])
                        .split_whitespace().next(), Some("and" | "or"))
                {
                    parts.push(ParagraphPart::Space);
                }
                let before_number = value.characters().last().is_some_and(|c| sf_char_text(c) == "_")
                    && matches!(content.get(next_index), Some(Formula { .. }))
                    && glyphs(next_index).first().is_some_and(|c| sf_char_text(c).starts_with(|v: char| v.is_ascii_digit()));
                parts.push(ParagraphPart::Prose(index, value, before_number));
                continue;
            }
            StyledSourceText { value } => {
                let literal = raw_character_text(value.characters());
                if literal.trim().is_empty() {
                    parts.push(ParagraphPart::Space);
                    continue;
                }
                inline_placeholder(text, next_id, index, &literal, literal.trim())
            }
            Formula { id } => {
                let first = formulas.get(*id);
                let list_marker = first.protection_reasons.contains(&FormulaProtectionReason::ListMarker);
                let mut source = String::new();
                let mut values = Vec::with_capacity(group.len());
                for part in group {
                    let Formula { id } = part else { unreachable!() };
                    let formula = formulas.get(*id);
                    let original = if formula.protection_reasons.contains(&FormulaProtectionReason::SpacedDecimal) {
                        raw_character_text(&formula.characters).replacen(". ", ".", 1)
                    } else if list_marker || formula.expression.is_none() {
                        raw_character_text(&formula.characters)
                    } else {
                        character_text(&formula.characters)
                    };
                    if !formula.continues_previous || !formula.characters.is_empty() {
                        values.push(super::formula_text::inline_value(formula, &original));
                    }
                    source.push_str(&original);
                }
                let mut marker = inline_placeholder(text, next_id, index, &source, &values.join(" "));
                marker.is_list_marker = list_marker;
                marker
            }
        };
        marker.composition_range.end = next_index;
        next_id = marker.id + 1;
        if glyphs(index).first().is_some_and(|glyph| sf_char_text(glyph).trim().is_empty()) {
            parts.push(ParagraphPart::Space);
        }
        parts.push(ParagraphPart::Protected(marker));
        if glyphs(next_index - 1).last().is_some_and(|glyph| sf_char_text(glyph).trim().is_empty()) {
            parts.push(ParagraphPart::Space);
        }
    }
    (parts, next_id)
}

pub fn inline_placeholder(
    paragraph: &str,
    mut id: i64,
    composition_index: usize,
    source_chars: &str,
    value: &str,
) -> FormulaInput {
    id = id.max(1);
    while paragraph.contains(&format!(r#"<f id="{id}">"#)) {
        id += 1;
    }
    let escaped = value.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    let token = format!(r#"<f id="{id}">{escaped}</f>"#);
    FormulaInput {
        id,
        composition_range: composition_index..composition_index + 1,
        pattern: regex::escape(&token),
        token,
        source_chars: source_chars.to_owned(),
        is_list_marker: false,
    }
}

pub(crate) fn starts_with_measurement(text: &str) -> bool {
    quantity_pattern().captures(text).is_some_and(|quantity| {
        quantity.get(0).unwrap().start() == 0 && quantity.name("unit").is_some()
    })
}

fn normalize_symbol_indices<'a>(source: &'a str, target: &'a str) -> Option<(Cow<'a, str>, Cow<'a, str>)> {
    let has_subscript = |ch: char| matches!(ch, '₀'..='₉');
    if !source.contains(has_subscript) && !target.contains(has_subscript) {
        return Some((Cow::Borrowed(source), Cow::Borrowed(target)));
    }
    static INDEXED: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?:[A-Z][a-z]?)+[0-9₀-₉]+(?:[A-Z][a-z]?[0-9₀-₉]*)*").unwrap()
    });
    let mut symbols = std::collections::HashMap::<String, (i64, bool)>::new();
    let mut normalize = |text: &'a str, delta: i64| {
        INDEXED.replace_all(text, |caps: &regex::Captures<'_>| {
            let key: String = caps[0].chars().map(|ch| match ch {
                '₀'..='₉' => char::from_u32(ch as u32 - '₀' as u32 + '0' as u32).unwrap(),
                _ => ch,
            }).collect();
            let (count, subscript) = symbols.entry(key.clone()).or_default();
            *count += delta;
            *subscript |= caps[0].contains(has_subscript);
            key
        })
    };
    let prose = (normalize(source, 1), normalize(target, -1));
    symbols.values().all(|&(n, subscript)| !subscript || n == 0).then_some(prose)
}

#[derive(Debug)]
pub enum MeasurementDifference {
    FormulaIndices,
    Values { missing: Vec<String>, extra: Vec<String> },
}

impl std::fmt::Display for MeasurementDifference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn limited(values: &[String]) -> String {
            if values.is_empty() { return "-".into(); }
            let mut tokens = values.iter().take(3).map(|s| {
                if s.chars().count() > 24 { "[long]" } else { s.as_str() }
            }).collect::<Vec<_>>();
            if values.len() > 3 { tokens.push("..."); }
            tokens.join("|")
        }
        match self {
            Self::FormulaIndices => f.write_str("detail=formula_indices"),
            Self::Values { missing, extra } => write!(f, "missing={} extra={}", limited(missing), limited(extra)),
        }
    }
}

impl TranslateInput {
    #[cfg(test)]
    fn append_display(&mut self) {
        self.text.push_str(" <eq/>");
        self.placeholders.push(InputPlaceholder::Formula(FormulaInput {
            id: self.placeholders.last().map_or(1, |marker| marker.marker_id() + 1),
            composition_range: 0..0,
            token: "<eq/>".into(),
            pattern: "<eq/>".into(),
            source_chars: String::new(),
            is_list_marker: false,
        }));
    }

    pub fn has_measurements(&self) -> bool {
        measurements(self).next().is_some()
    }

    pub fn unmarked_text(&self, text: &str) -> String {
        self.remove_markers(text, |_| " ")
    }

    pub(super) fn visible_text(&self) -> String {
        self.remove_markers(&self.text, |formula| &formula.source_chars)
    }

    fn remove_markers(&self, text: &str, formula_text: impl Fn(&FormulaInput) -> &str) -> String {
        let mut prose = text.to_owned();
        for placeholder in &self.placeholders {
            match placeholder {
                InputPlaceholder::Formula(formula) => {
                    prose = prose.replacen(&formula.token, formula_text(formula), 1);
                }
                InputPlaceholder::Rich(rich) => {
                    prose = prose.replace(&rich.left, "").replace(&rich.right, "");
                }
            }
        }
        prose
    }

    pub fn restore_word_spaces(&self, source: &mut String) {
        if self.placeholders.is_empty() {
            return;
        }
        let expanded = self.visible_text();
        let mut original = source.char_indices().filter(|(_, character)| !character.is_whitespace());
        let mut spaces = Vec::new();
        let mut previous = ' ';
        let mut separated = false;
        for character in expanded.chars() {
            if character.is_whitespace() {
                separated = true;
                continue;
            }
            let Some((position, actual)) = original.next() else { return };
            if actual != character {
                return;
            }
            if separated && previous.is_ascii_alphabetic() && character.is_ascii_alphabetic()
                && !source[..position].ends_with(char::is_whitespace) {
                spaces.push(position);
            }
            previous = character;
            separated = false;
        }
        if original.next().is_none() {
            for position in spaces.into_iter().rev() {
                source.insert(position, ' ');
            }
        }
    }
}

fn unity_comparisons(source: &str) -> usize {
    static COMPARISON: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)\b(?:approximately|nearly|almost|close to|equal to|approach(?:es|ed|ing)?|less than|greater than)\s+unity\b").unwrap()
    });
    COMPARISON.find_iter(source).count()
}

fn is_unity_translation(before: &str, after: &str) -> bool {
    let before = before.trim_end();
    ["约为", "約為", "近似为", "近似為", "接近", "等于", "等於", "趋于", "趨於", "小于", "小於", "大于", "大於", "约", "約", "≈"]
        .iter().any(|phrase| before.ends_with(phrase))
        && !after.trim_start().starts_with(|symbol: char| {
            symbol.is_ascii_alphanumeric() || "+−-±×*/^·%％‰°μµΩ".contains(symbol)
        })
}

fn resolve_measurements(input: &TranslateInput, output: &str) -> Result<Option<std::ops::Range<usize>>, MeasurementDifference> {
    // parse_output binds each marker to its immutable source glyphs. Compare
    // only literal numbers outside those markers on both sides. Re-parsing
    // their contents as prose miscounts Fig. 7., [12] and stacked indices.
    let literal_prose = |text: &str| {
        static ABBREVIATION: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(r"(\p{L}[.,])((?:</?[a-zA-Z][^>]*>)+\d)").unwrap()
        });
        static VOLUME_PAGES: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(r"(\p{Latin}{2,}\.)(\d+(?:\(\d+\))?[,，:]\s*\d+)").unwrap()
        });
        static VENUE_YEAR: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(r"(\p{Latin}{2,}),(\d{4})\b").unwrap()
        });
        let prose = input.unmarked_text(&ABBREVIATION.replace_all(text, "$1 $2"));
        static TAGS: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(r"</?[a-zA-Z][^>]*>|\[[\d\s,–—-]+\]").expect("tag and citation pattern is valid")
        });
        let prose = TAGS.replace_all(&prose, " ");
        let prose = VENUE_YEAR.replace_all(&prose, "$1, $2");
        VOLUME_PAGES.replace_all(&prose, "$1 $2").into_owned()
    };
    let source = literal_prose(&input.text);
    let target = literal_prose(output);
    let Some((source, target)) = normalize_symbol_indices(&source, &target) else {
        return Err(MeasurementDifference::FormulaIndices);
    };
    let mut expected = std::collections::HashMap::<String, usize>::new();
    for value in quantity_pattern().find_iter(&source) {
        *expected.entry(normalize_measurement(value.as_str())).or_default() += 1;
    }
    let mut words = None;
    let mut extra = Vec::new();
    // Match mandatory literals first, then allow one extra count per source word.
    let mut counts = Vec::new();
    let mut remaining_unity = unity_comparisons(&source);
    for found in quantity_pattern().find_iter(&target) {
        let value = normalize_measurement(found.as_str());
        if target[found.end()..].trim_start().starts_with(['个', '個', '种', '種', '组', '組', '项', '項', '类', '類', '条', '條', '次', '对', '對']) {
            counts.push(value);
        } else if let Some(n) = expected.get_mut(&value).filter(|n| **n > 0) {
            *n -= 1;
        } else if value == "1" && is_unity_translation(&target[..found.start()], &target[found.end()..])
            && remaining_unity > 0
        {
            remaining_unity -= 1;
        } else {
            extra.push(value);
        }
    }
    for value in counts {
        if let Some(n) = expected.get_mut(&value).filter(|n| **n > 0) {
            *n -= 1;
        } else if let Ok(i) = value.parse::<usize>()
            && i.to_string() == value
            && let Some(n) = words.get_or_insert_with(|| count_words(&source)).get_mut(i).filter(|n| **n > 0)
        {
            *n -= 1;
        } else {
            extra.push(value);
        }
    }
    if expected.values().all(|&remaining| remaining == 0) {
        if extra.is_empty() { return Ok(None); }
        if let [value] = extra.as_slice() && !expected.contains_key(value)
            && let Some(range) = adjacent_expansion(input, output, value)
        {
            return Ok(Some(range));
        }
    }
    let mut missing = Vec::new();
    for (value, count) in expected {
        missing.extend(std::iter::repeat_n(value, count));
    }
    missing.sort_unstable();
    Err(MeasurementDifference::Values { missing, extra })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputError {
    Empty,
    MissingFormula,
    InvalidStyle,
    DuplicateMarker,
    DuplicateInlineValue,
    DuplicateChineseParticle,
    CopiedMathContext,
    UnknownMarker,
    InvalidBreak,
    InvalidDisplayPosition,
    InvalidObjectOrder,
    MeasurementMismatch,
    InvalidReference,
    Unassigned,
    Unchanged { has_words: bool },
    NoTranslatedText,
}

impl OutputError {
    pub fn code(self) -> &'static str {
        match self {
            Self::Empty => "empty_output",
            Self::MissingFormula => "missing_formula",
            Self::InvalidStyle => "invalid_style",
            Self::DuplicateMarker => "duplicate_marker",
            Self::DuplicateInlineValue => "duplicate_inline_value",
            Self::DuplicateChineseParticle => "duplicate_chinese_particle",
            Self::CopiedMathContext => "copied_math_context",
            Self::UnknownMarker => "unknown_marker",
            Self::InvalidBreak => "invalid_passage_break",
            Self::InvalidDisplayPosition => "invalid_display_position",
            Self::InvalidObjectOrder => "invalid_object_order",
            Self::MeasurementMismatch => "measurement_mismatch",
            Self::InvalidReference => "invalid_reference",
            Self::Unassigned => "unassigned_id",
            Self::Unchanged { .. } => "unchanged",
            Self::NoTranslatedText => "no_translated_text",
        }
    }
}

// A styled separator is a real source object (sometimes even linked). Restore
// it at its original boundary, never discard the style or guess a prose offset.
fn after_marker(text: &str, marker: &InputPlaceholder) -> Option<usize> {
    let left = marker.opening();
    let (prefix, tail) = text.split_once(left)?;
    if tail.contains(left) {
        return None;
    }
    let end = prefix.len() + left.len();
    Some(match marker {
        InputPlaceholder::Formula(_) => end,
        InputPlaceholder::Rich(style) => {
            end + style.content_after_opening(tail)?.len() + style.right.len()
        }
    })
}

/// Only recover objects whose identity and position are both known. The
/// result still goes through the full marker, quantity and echo checks.
fn restore_output_markers<'a>(input: &TranslateInput, output: &'a str) -> Cow<'a, str> {
    let mut text = Cow::Borrowed(output);
    if let Some(InputPlaceholder::Formula(marker)) = input.placeholders.first()
        && marker.is_list_marker
        && let Some((before, after)) = output.split_once(&marker.token)
        && !before.trim().is_empty()
    {
        let (_, body) = input.text.split_once(&marker.token).unwrap();
        let gap = &body[..body.len() - body.trim_start().len()];
        let prose = format!("{before}{after}");
        text = Cow::Owned(format!("{}{gap}{}", marker.token, prose.trim()));
    }
    for pair in input.placeholders.windows(2) {
        let InputPlaceholder::Rich(space) = &pair[1] else { continue };
        if space.source_text.is_empty() || !space.source_text.chars().all(|c| c == ' ')
            || text.contains(&space.left) {
            continue;
        }
        let Some(source_end) = after_marker(&input.text, &pair[0]) else { continue };
        let separator = format!("{} {}", space.left, space.right);
        if !input.text[source_end..].starts_with(&separator) {
            continue;
        }
        let Some(end) = after_marker(&text, &pair[0]) else { continue };
        let skip = text[end..].starts_with(' ') as usize;
        text.to_mut().replace_range(end..end + skip, &separator);
    }

    let mut formulas = input.placeholders.iter().filter_map(|item| match item {
        InputPlaceholder::Formula(formula) if !formula.is_list_marker => Some(formula),
        _ => None,
    });
    if let (Some(f), None) = (formulas.next(), formulas.next())
        && f.encoded_inline_value().is_none()
        && !text.contains(&f.token) && !text.contains("{v")
        && let Some((a, b)) = f.source_chars.split_once('.')
        && !a.is_empty() && !b.is_empty() && a.bytes().chain(b.bytes()).all(|c| c.is_ascii_digit())
        && !input.text.contains(&f.source_chars)
        && let Some((before, after)) = text.split_once(&f.source_chars)
        && !after.contains(&f.source_chars)
        && !before.ends_with(|c: char| c.is_alphanumeric() || ".+-−".contains(c))
        && !before.trim_end().ends_with(['+', '-', '−', '±'])
        && !after.starts_with(|c: char| c.is_ascii_alphanumeric() || ".%％‰°".contains(c))
        && !after.trim_start().starts_with(|c: char| c.is_ascii_alphabetic() || "%％‰°μµΩ".contains(c))
        && quantity_pattern().find_at(&text, before.len()).is_some_and(|m| m.as_str() == f.source_chars)
    {
        text = Cow::Owned(format!("{before}{}{after}", f.token));
    }
    text
}

pub fn parse_output(input: &TranslateInput, output: &str) -> Option<Vec<ParsedPart>> {
    try_parse_output(input, output).ok().map(|(_, parts)| parts)
}

/// Resolve local objects before comparing values so a dropped marker is
/// distinguishable from a changed quantity in the response diagnostics.
pub fn try_parse_output<'a>(
    input: &TranslateInput,
    output: &'a str,
) -> Result<(Cow<'a, str>, Vec<ParsedPart>), OutputError> {
    try_parse_output_detailed(input, output).map_err(|(issue, _)| issue)
}

fn adjacent_expansion(input: &TranslateInput, output: &str, extra: &str) -> Option<std::ops::Range<usize>> {
    let standalone = |left: &str, right: &str| {
        let before = left.trim_end().chars().next_back();
        let after = right.trim_start().chars().next();
        let operator = |c: char| c.is_numeric() || "+-−±∓×*/^·⁻⁺%％‰°μµΩ".contains(c);
        !before.is_some_and(operator) && !after.is_some_and(operator)
            && !left.ends_with(|c: char| c.is_ascii_alphanumeric() || ".,".contains(c))
            && !after.is_some_and(|c| c.is_ascii_alphabetic())
    };
    let mut candidate = None;
    for formula in measurements(input) {
        let value = formula.source_chars.trim();
        if normalize_measurement(value) != extra { continue; }
        let captures = quantity_pattern().captures(value)?;
        if captures.get(0)?.as_str() != value || captures.name("unit").is_none() { continue; }
        let (before, after) = output.split_once(&formula.token)?;
        if let Some(rest) = after.trim_start_matches(' ').strip_prefix(value)
            && standalone(before, rest)
        {
            if candidate.is_some() { return None; }
            candidate = Some(before.len() + formula.token.len()..output.len() - rest.len());
        }
        if let Some(rest) = before.trim_end_matches(' ').strip_suffix(value)
            && standalone(rest, after)
        {
            if candidate.is_some() { return None; }
            candidate = Some(rest.len()..before.len());
        }
    }
    candidate
}

pub fn try_parse_output_detailed<'a>(
    input: &TranslateInput,
    output: &'a str,
) -> Result<(Cow<'a, str>, Vec<ParsedPart>), (OutputError, Option<MeasurementDifference>)> {
    let (output, markers) = checked_output(input, output, input.has_measurements()).map_err(|failure| match failure {
        OutputFailure::Reply(issue) | OutputFailure::Marker { issue, .. } => (issue, None),
        OutputFailure::Measurement(difference) => (OutputError::MeasurementMismatch, Some(difference)),
    })?;
    let parts = parse_parts(input, &output, markers);
    Ok((output, parts))
}

pub type MarkerRanges = Vec<(std::ops::Range<usize>, usize)>;

#[derive(Debug)]
pub enum OutputFailure {
    Reply(OutputError),
    Marker { issue: OutputError, index: usize },
    Measurement(MeasurementDifference),
}

pub fn checked_output<'a>(
    input: &TranslateInput,
    output: &'a str,
    check_measurements: bool,
) -> Result<(Cow<'a, str>, MarkerRanges), OutputFailure> {
    if output.trim().is_empty() {
        return Err(OutputFailure::Reply(OutputError::Empty));
    }
    let mut output = restore_output_markers(input, output);
    if output.contains("<r>") && !input.text.contains("<r>") {
        // Removing a spurious term wrapper must never repair a modified formula.
        marker_ranges(input, &output)?;
        static TERM: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
            regex::Regex::new(r"<r>(\p{Han}+)</r>").unwrap()
        });
        output = Cow::Owned(TERM.replace_all(&output, "$1").into_owned());
    }
    let resolution = if check_measurements { resolve_measurements(input, &output) } else { Ok(None) };
    if let Ok(Some(range)) = &resolution {
        output.to_mut().replace_range(range.clone(), "");
    }
    let markers = marker_ranges(input, &output)?;
    check_display_positions(input, &output, &markers)?;
    resolution.map_err(OutputFailure::Measurement)?;
    if !has_repeated_chinese_particle(&input.unmarked_text(&input.text))
        && has_repeated_chinese_particle(&input.unmarked_text(&output))
    {
        return Err(OutputFailure::Reply(OutputError::DuplicateChineseParticle));
    }
    for (range, index) in &markers {
        let InputPlaceholder::Formula(formula) = &input.placeholders[*index] else { continue };
        if let Some(value) = formula.inline_value()
            && (repeated_inline_value(&input.text, &output, range, &value)
                || formula.encoded_inline_value().is_some_and(|encoded| {
                    encoded != value && repeated_inline_value(&input.text, &output, range, encoded)
                }))
        {
            return Err(OutputFailure::Marker { issue: OutputError::DuplicateInlineValue, index: *index });
        }
    }
    Ok((output, markers))
}

/// Keep each display between the same source clauses. Markers may be reordered
/// within a clause, but may not trade places across a displayed equation.
fn check_display_positions(
    input: &TranslateInput,
    output: &str,
    markers: &MarkerRanges,
) -> Result<(), OutputFailure> {
    let mut source = input.text.as_str();
    let mut start = 0;
    let mut first_marker = 0;
    for (index, marker) in input.placeholders.iter().enumerate() {
        if !marker.is_display() {
            continue;
        }
        let invalid = || OutputFailure::Marker { issue: OutputError::InvalidDisplayPosition, index };
        let (before, after) = source.split_once(marker.opening()).ok_or_else(invalid)?;
        let (range, actual) = &markers[index];
        if *actual != index
            || markers[first_marker..index].iter().any(|(_, id)| *id > index)
            || before.trim().is_empty() != output[start..range.start].trim().is_empty()
        {
            return Err(invalid());
        }
        source = after;
        start = range.end;
        first_marker = index + 1;
    }
    if first_marker > 0 && source.trim().is_empty() != output[start..].trim().is_empty() {
        return Err(OutputFailure::Marker {
            issue: OutputError::InvalidDisplayPosition,
            index: first_marker - 1,
        });
    }
    Ok(())
}

fn has_repeated_chinese_particle(text: &str) -> bool {
    text.chars().collect::<Vec<_>>().windows(4).any(|window| {
        matches!(window[0], '\u{3400}'..='\u{9fff}')
            && matches!(window[1], '的' | '地' | '得')
            && window[1] == window[2]
            && matches!(window[3], '\u{3400}'..='\u{9fff}')
    })
}

fn repeated_inline_value(source: &str, output: &str, marker: &std::ops::Range<usize>, value: &str) -> bool {
    static CONTINUATION: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"[\p{Latin}\p{Greek}\p{Cyrillic}\p{N}\p{M}_/∕·^′″⁺⁻]").unwrap()
    });
    let joins_word = |glyph: char| CONTINUATION.is_match(glyph.encode_utf8(&mut [0; 4]));
    let before = output[..marker.start].trim_end().strip_suffix(value);
    let after = output[marker.end..].trim_start().strip_prefix(value);
    if !before.is_some_and(|text| !text.ends_with(joins_word))
        && !after.is_some_and(|text| !text.starts_with(joins_word))
    {
        return false;
    }
    let occurrences = |text: &str| text.match_indices(value).filter(|(start, _)| {
        !text[..*start].ends_with(joins_word) && !text[start + value.len()..].starts_with(joins_word)
    }).count();
    value.chars().any(char::is_alphabetic) && occurrences(output) > occurrences(source)
}

fn marker_ranges(input: &TranslateInput, output: &str) -> Result<MarkerRanges, OutputFailure> {
    let mut markers = Vec::with_capacity(input.placeholders.len());
    let mut token_offsets = std::collections::HashMap::<&str, (usize, usize)>::new();
    let mut closings = std::collections::HashSet::<&str>::new();
    for (index, placeholder) in input.placeholders.iter().enumerate() {
        let (token, missing) = match placeholder {
            InputPlaceholder::Formula(f) => (&f.token, OutputError::MissingFormula),
            InputPlaceholder::Rich(r) => {
                closings.insert(&r.right);
                (&r.left, OutputError::InvalidStyle)
            }
        };
        let (from, _) = token_offsets.entry(token).or_insert((0, index));
        let start = *from + output[*from..].find(token)
            .ok_or(OutputFailure::Marker { issue: missing, index })?;
        *from = start + token.len();
        markers.push((start..*from, index));
    }
    if let Some(index) = token_offsets.iter().filter_map(|(token, &(end, index))| {
        output[end..].contains(*token).then_some(index)
    }).min() {
        return Err(OutputFailure::Marker { issue: OutputError::DuplicateMarker, index });
    }
    static MARKER: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r#"<f id="[1-9][0-9]*">[^<>]*</f>|(?i:<\s*/?\s*f(?:[\s/][^<>]*>?|>|$))|\{(?:v\d+|\d+:[^{}\r\n]*)\}|(?i:<\s*/?\s*(?:eq\b\s*/?\s*|style\b[^<>]*|b\d+\s*|ref-(?:part-)?\d+\s*/?\s*)>|<(?P<boundary>page|column)-break\b[^<>\r\n]*>?)"#).unwrap()
    });
    let mut literal_counts = std::collections::HashMap::<&str, usize>::new();
    for token in MARKER.find_iter(&input.text).map(|matched| matched.as_str()) {
        if !token_offsets.contains_key(token) && !closings.contains(token) {
            *literal_counts.entry(token).or_default() += 1;
        }
    }
    for matched in MARKER.captures_iter(output) {
        let token = &matched[0];
        if token_offsets.contains_key(token) || closings.contains(token) {
            continue;
        }
        if let Some(count) = literal_counts.get_mut(token).filter(|count| **count > 0) {
            *count -= 1;
        } else {
            let issue = if matched.name("boundary").is_some() {
                OutputError::InvalidBreak
            } else {
                OutputError::UnknownMarker
            };
            return Err(OutputFailure::Reply(issue));
        }
    }
    if literal_counts.iter().any(|(token, count)| (token.starts_with('{') || token.starts_with("<f id=")) && *count > 0) {
        return Err(OutputFailure::Reply(OutputError::UnknownMarker));
    }
    markers.sort_unstable_by_key(|(range, _)| range.start);
    let mut cursor = 0;
    let mut previous_style = None;
    let mut previous_object = None;
    if output.matches('\u{fffc}').count() != input.text.matches('\u{fffc}').count() {
        return Err(OutputFailure::Reply(OutputError::UnknownMarker));
    }
    for (range, index) in &mut markers {
        if range.start < cursor {
            return Err(OutputFailure::Marker { issue: OutputError::InvalidStyle, index: *index });
        }
        if let InputPlaceholder::Formula(f) = &input.placeholders[*index] && f.is_source_object() {
            if previous_object.is_some_and(|previous| previous > *index) {
                return Err(OutputFailure::Marker { issue: OutputError::InvalidObjectOrder, index: *index });
            }
            previous_object = Some(*index);
        }
        if let InputPlaceholder::Rich(style) = &input.placeholders[*index] {
            if previous_style.is_some_and(|previous| previous > *index) {
                return Err(OutputFailure::Marker { issue: OutputError::InvalidStyle, index: *index });
            }
            previous_style = Some(*index);
            let content = style.content_after_opening(&output[range.end..])
                .ok_or(OutputFailure::Marker { issue: OutputError::InvalidStyle, index: *index })?;
            range.end += content.len() + style.right.len();
        }
        cursor = range.end;
    }
    if closings.iter().any(|token| {
        output.matches(*token).count() != input.text.matches(*token).count()
    }) {
        return Err(OutputFailure::Reply(OutputError::InvalidStyle));
    }
    Ok(markers)
}

fn parse_parts(input: &TranslateInput, output: &str, markers: MarkerRanges) -> Vec<ParsedPart> {
    let mut parts = Vec::new();
    let mut cursor = 0;
    for (range, index) in markers {
        let preceding = &output[cursor..range.start];
        if !preceding.is_empty() {
            parts.push(ParsedPart::Text(preceding.to_owned()));
        }
        cursor = range.end;
        match &input.placeholders[index] {
            InputPlaceholder::Formula(formula) => {
                parts.extend(formula.composition_range.clone().map(|composition_index| {
                    ParsedPart::Formula { composition_index }
                }));
            }
            InputPlaceholder::Rich(style) => {
                let text = &output[range.start + style.left.len()..range.end - style.right.len()];
                parts.push(ParsedPart::Rich {
                    composition_index: style.composition_index,
                    text: text.to_owned(),
                    matches_source: style.matches_source(text),
                });
            }
        }
    }
    if cursor < output.len() {
        parts.push(ParsedPart::Text(output[cursor..].to_owned()));
    }
    parts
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
        "Use the glossary's **Target Term** for the **Source Term**. Protected markers take priority. When a term contains a marker, copy it unchanged and translate only the remaining words. Do not repeat its meaning in words.".to_owned(),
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
    if let Some(custom) = custom.filter(|prompt| !prompt.trim().is_empty()) {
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
            "Use natural {language} phrasing and academic style for scholarly text. Choose terms by field and context. Preserve logical relationships, negation and degrees of certainty."
        )
    }
}

pub fn context_block(
    first: Option<(&str, &str)>,
    recent: Option<(&str, &str)>,
    math_context: Option<&serde_json::Value>,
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
    if let Some(context) = super::math_request::model_context(math_context) {
        lines.push(format!("math_context = {context}"));
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("## Context / Hints\n{}\n", lines.join("\n"))
    }
}

pub const STAGE_NAME: &str = "Translate Paragraphs";
pub(super) fn translation_rules(text: &str, input: &str, has_context: bool) -> String {
    let mut rules = vec!["Translate each complete sentence in context."];
    if input.contains("<f id=") {
        // Only real occurrences in the source should carry an id in the prompt.
        rules.push("Read each inline <f> block for meaning. Translate only the text outside it.");
        rules.push("Copy each complete formula block exactly once with its original id, text, spaces and entities. Equal values with different ids are separate occurrences. Never merge them or repeat their values outside the blocks.");
        rules.push("Move whole blocks with their clauses when reordering. Keep each in the same input item and style span.");
        if input.contains('\u{fffc}') || input.contains("\\ufffc") {
            rules.push("A block containing the object replacement character (U+FFFC) points to a formula stored in the PDF. Preserve these blocks in their original relative order. Do not infer or spell out their contents.");
        }
    }
    if has_context {
        rules.push("Use math_context for meaning only. Do not copy its contents.");
    }
    if super::glossary::abbreviations(text).next().is_some() {
        rules.push("Keep each parenthesized abbreviation unchanged immediately after its translated full name, even when reordering clauses. If glossary entries overlap, use only the longest matching source term at each occurrence.");
    }
    rules.join(" ")
}

pub const PROMPT_TEMPLATE: &str = "$role_block\n\n## Rules\n\n1. $marker_rule\n2. Use each style pair exactly once around its translated text. Do not split, nest or repeat style spans. Keep bibliography boundaries in order. Translate the prose inside style pairs and preserve code verbatim.\n3. Preserve protected objects, citations and placeholders such as {name}, %s, %d, [[...]], %%...%%.\n4. If the entire input is pure code/identifiers, return it unchanged.\n5. Translate all unprotected prose into $lang_out.\n6. If the input contains <ref-part-N>…</ref-part-N> spans, they form one bibliography entry. Translate only the work title inside these spans. Never translate or add authors, publication venues, years, volumes, pages or identifiers. Keep every <ref-N/> field and each span boundary exactly as supplied, and write nothing outside the spans.\n\n$glossary_block\n\n$context_block\n\n## Output\n\nOutput ONLY the translated $lang_out text. No explanations, no backticks, no extra text.\n\nNow translate the following text:\n\n$text_to_translate";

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

pub fn render_prompt(
    role_block: &str,
    lang_out: &str,
    glossary_block: &str,
    context_block: &str,
    text: &str,
) -> String {
    let rules = translation_rules(text, text, context_block.contains("math_context = "));
    let values = [
        ("role_block", role_block),
        ("marker_rule", rules.as_str()),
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

fn prose_words(text: &str) -> impl Iterator<Item = &str> {
    static WORDS: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r#"<f id="[1-9][0-9]*">[^<>]*</f>|</?[a-zA-Z][^>]*>|\{(?:v\d+|\d+:[^{}\r\n]*)\}|([\p{L}\p{N}]+)"#).unwrap()
    });
    WORDS.captures_iter(text).filter_map(|matched| matched.get(1).map(|word| word.as_str()))
}

fn has_translatable_words(text: &str) -> bool {
    let mut has_uppercase_word = false;
    for word in prose_words(text) {
        if word.chars().count() < 2 || !word.chars().all(char::is_alphabetic) { continue; }
        if word.chars().any(char::is_lowercase) { return true; }
        if word.chars().all(char::is_uppercase) {
            if has_uppercase_word { return true; }
            has_uppercase_word = true;
        }
    }
    false
}

pub fn unchanged_output(source: &str, output: &str) -> Option<OutputError> {
    let identical = source.trim() == output.trim();
    if !identical && !prose_words(source).eq(prose_words(output)) {
        return None;
    }
    let has_words = has_translatable_words(source);
    (identical || has_words).then_some(OutputError::Unchanged { has_words })
}

/// Classify whether a post-processed translation response must passthrough instead of replacing source content.
pub fn classify_passthrough_reason(
    built_content: &[TranslationParagraphContent],
    path: TranslationPath,
) -> Option<PassthroughReason> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_line_wrap_keeps_visible_hyphens_and_drops_soft_hyphens() {
        let compose_wrapped = |left: &str, right: &str| {
            let mut parts = left.chars().enumerate().map(|(index, character)| {
                let x = index as f64;
                InputTextPart::Character {
                    text: character.to_string(),
                    coords: Some((x, 10., x + 1., 20.)),
                }
            }).collect::<Vec<_>>();
            parts.extend(right.chars().enumerate().map(|(index, character)| {
                let x = index as f64;
                InputTextPart::Character {
                    text: character.to_string(),
                    coords: Some((x, -1., x + 1., 9.)),
                }
            }));
            compose_input_text(&parts)
        };

        assert_eq!(compose_wrapped("inverse-", "design"), "inverse-design");
        assert_eq!(compose_wrapped("fine-", "tuning"), "fine-tuning");
        assert_eq!(compose_wrapped("inverse\u{ad}", "design"), "inversedesign");
    }

    #[test]
    fn wrapped_reference_doi_keeps_its_suffix_without_swallowing_word_spaces() {
        use babeldoc_ir::{
            BoundingBox, DebugId, Formula, LayoutId, ParagraphLayoutRole, RenderOrder,
            SourceRenderMode, SourceVisibilitySignals, StylesAndFormulasCharacterPayload,
            StylesAndFormulasParagraphContent as Part, StylesAndFormulasStyledSourceText,
            UnicodeDecodeStatus,
        };
        let glyphs = |text: &str, bounds: BoundingBox| {
            text.chars().map(|ch| StylesAndFormulasCharacter::new(
                None, None, StyleId(0), bounds, RenderOrder::Original { order: 0, sub: 0 },
                1., false, None, false, None, StylesAndFormulasCharacterPayload::SourceGlyph {
                    cid: ch as i64, decode: UnicodeDecodeStatus::Decoded { text: ch.to_string() },
                    visual_bbox: bounds, scope: RenderScope::PageMainStream,
                    render_mode: SourceRenderMode::Fill, visibility: SourceVisibilitySignals::default(),
                },
            )).collect()
        };
        let reference = "reference_entry:9:0";
        let prefix = "https://doi.org/10.1109/";
        let suffix = "CSNDSP60683.2024.10636389";
        for (label, before, after, expected) in [
            (reference, prefix, suffix, "https://doi.org/10.1109/CSNDSP60683.2024.10636389"),
            (reference, prefix, " CSNDSP60683.2024.10636389", "https://doi.org/10.1109/ CSNDSP60683.2024.10636389"),
            ("plain text", prefix, suffix, "https://doi.org/10.1109/ CSNDSP60683.2024.10636389"),
            (reference, "https://example.org/", suffix, "https://example.org/ CSNDSP60683.2024.10636389"),
            (reference, prefix, "Next author", "https://doi.org/10.1109/ Next author"),
        ] {
            let left = BoundingBox { x: 430., y: 314., x2: 524., y2: 324. };
            let right = BoundingBox { x: 322., y: 302., x2: 450., y2: 312. };
            let mut formulas = FormulaPool::new();
            let id = formulas.push(Formula {
                expression: Some(before.into()), continues_previous: false, bounding_box: left,
                characters: glyphs(before, left), curves: vec![], forms: vec![],
                x_offset: 0., y_offset: 0., x_advance: 0., protection_reasons: vec![],
            });
            let paragraph = StylesAndFormulasParagraph::new(
                vec![], ParagraphId(0), ParagraphOrigin::DocumentText {
                    debug_id: DebugId("test".into()), layout_id: LayoutId(0),
                    layout_role: ParagraphLayoutRole::OtherText { label: label.into() }, raw_layout_label: label.into(),
                }, None, Some(StyleId(0)), vec![Part::Formula { id }, Part::StyledSourceText {
                    value: StylesAndFormulasStyledSourceText::new(false, right, StyleId(0), glyphs(after, right)),
                }], RenderScope::PageMainStream, Some(format!("{before} {after}")), false, false,
                None, ParagraphOcrState::VisibleVector, None, None,
            );
            let (parts, _) = paragraph_parts(&paragraph, &formulas, 0);
            let mut input = Vec::new();
            for part in parts {
                match part {
                    ParagraphPart::Protected(marker) => {
                        assert_eq!(marker.source_chars, before);
                        assert_eq!(marker.composition_range, 0..1);
                        input.push(InputTextPart::Text(marker.source_chars));
                    }
                    ParagraphPart::Space => input.push(InputTextPart::Text(" ".into())),
                    ParagraphPart::Prose(_, value, _) => input.extend(character_fragments(value.characters())),
                }
            }
            assert_eq!(compose_input_text(&input), expected, "{label} {before} {after}");
        }
    }

    #[test]
    fn rejects_a_repeated_chinese_particle_and_accepts_a_corrected_reply() {
        let input = TranslateInput {
            text: r#"ci is the angle of the center of bin <f id="7">i</f>"#.into(),
            placeholders: vec![InputPlaceholder::Formula(inline_placeholder("", 7, 0, "i", "i"))],
            original_tokens: Vec::new(),
        };
        let rejected = r#"分箱<f id="7">i</f>中心的的角度"#;
        let accepted = r#"分箱<f id="7">i</f>中心的角度"#;
        assert_eq!(try_parse_output(&input, rejected), Err(OutputError::DuplicateChineseParticle));
        assert!(try_parse_output(&input, accepted).is_ok());
    }

    #[test]
    fn venue_separator_is_not_a_decimal_sign_and_year_changes_still_fail() {
        let input = TranslateInput {
            text: "In Conference,2023. Precision was 0,125.".into(),
            placeholders: Vec::new(),
            original_tokens: Vec::new(),
        };
        assert!(resolve_measurements(&input, "会议，2023。精度为0,125。").is_ok());
        assert!(resolve_measurements(&input, "会议，2024。精度为0,125。").is_err());
        assert!(resolve_measurements(&input, "会议，2023。精度为125。").is_err());
    }

    #[test]
    fn prose_separators_are_readable_without_rewriting_code_or_math() {
        for (source, expected) in [
            ("The CNN_Model.", "The CNN Model."),
            ("Results_and_discussion of the RNN_Architecture", "Results and discussion of the RNN Architecture"),
            ("A_1, a_b, x_i, Dense_3, a__b, __name__", "A_1, a_b, x_i, Dense_3, a__b, __name__"),
            ("`sample_data` or random_state = 42", "`sample_data` or random_state = 42"),
            ("use --max_depth for validation_set", "use --max_depth for validation set"),
            ("https://a.org/word_list.pdf or a_b@example.org", "https://a.org/word_list.pdf or a_b@example.org"),
        ] { assert_eq!(readable_prose(source), expected); }
    }

    #[test]
    fn prompt_keeps_formula_marker_identity_and_value_unchanged() {
        let source = r#"Use <f id="7">2D</f>."#;
        let prompt = render_prompt("", "zh", "", "", source);
        let rules = prompt.strip_suffix(source).unwrap();
        assert!(rules.contains("inline <f> block") && !rules.contains("<f id="));
        assert!(!rules.contains("{id:") && !rules.contains("{1:") && !rules.contains("id, colon"));
    }

    #[test]
    fn inline_value_is_xml_escaped_once_and_decoded_without_losing_literal_entities() {
        let value = "a < b & c > d: &lt; {x} </f>";
        let token = r#"<f id="71">a &lt; b &amp; c &gt; d: &amp;lt; {x} &lt;/f&gt;</f>"#;
        let marker = inline_placeholder("", 71, 3, "source glyphs", value);
        assert_eq!(marker.token, token);
        assert_eq!(marker.inline_value().as_deref(), Some(value));
        let input = TranslateInput {
            text: format!("Use {token}."),
            placeholders: vec![InputPlaceholder::Formula(marker)],
            original_tokens: vec![],
        };
        assert_eq!(parse_output(&input, &format!("采用{token}。")), Some(vec![
            ParsedPart::Text("采用".into()),
            ParsedPart::Formula { composition_index: 3 },
            ParsedPart::Text("。".into()),
        ]));
    }

    #[test]
    fn source_objects_replay_the_complete_range_in_order_without_duplicating_the_glyph() {
        let mut left = inline_placeholder("", 31, 2, "", "formula image");
        left.composition_range = 2..4;
        left.bind_source_object();
        let mut right = inline_placeholder("", 42, 6, "(cid:2)", "(cid:2)");
        right.bind_source_object();
        assert!(!left.has_readable_value() && !right.has_readable_value());
        let a = left.token.clone();
        let b = right.token.clone();
        let row = TranslateInput {
            text: format!("Compare {a} to {b}."),
            placeholders: vec![InputPlaceholder::Formula(left), InputPlaceholder::Formula(right)],
            original_tokens: vec![],
        };
        assert!(translation_rules(&row.text, &row.text, false).contains("U+FFFC"));
        assert_eq!(parse_output(&row, &format!("比较{a}与{b}。")), Some(vec![
            ParsedPart::Text("比较".into()),
            ParsedPart::Formula { composition_index: 2 },
            ParsedPart::Formula { composition_index: 3 },
            ParsedPart::Text("与".into()),
            ParsedPart::Formula { composition_index: 6 },
            ParsedPart::Text("。".into()),
        ]));
        for wrong in [format!("比较{b}与{a}。"), format!("比较{a}。"), format!("比较{a}{a}与{b}。"),
            format!("比较{a}与{b}。额外的\u{fffc}"), format!("比较{a}与{}。", b.replace("42", "43")),
            format!("比较{a}与{}。", b.replace('\u{fffc}', "x"))] {
            assert!(try_parse_output(&row, &wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn reorder_complete_formula_groups_but_never_exchange_or_repair_their_values_by_id() {
        let mut first = inline_placeholder("", 7, 1, "ab", "a b");
        first.composition_range = 1..3;
        let input = TranslateInput {
            text: r#"Compare <f id="7">a b</f> with <f id="8">c</f>."#.into(),
            placeholders: vec![
                InputPlaceholder::Formula(first),
                InputPlaceholder::Formula(inline_placeholder("", 8, 4, "c", "c")),
            ],
            original_tokens: vec![],
        };
        let reply = r#"将<f id="8">c</f>与<f id="7">a b</f>比较。"#;
        assert_eq!(parse_output(&input, reply), Some(vec![
            ParsedPart::Text("将".into()),
            ParsedPart::Formula { composition_index: 4 },
            ParsedPart::Text("与".into()),
            ParsedPart::Formula { composition_index: 1 },
            ParsedPart::Formula { composition_index: 2 },
            ParsedPart::Text("比较。".into()),
        ]));
        for changed in [
            r#"将<f id="8">d</f>与<f id="7">a b</f>比较。"#,
            r#"将<f id="8">a b</f>与<f id="7">c</f>比较。"#,
            r#"将<f id="8">c</f>与<f id="7">ab</f>比较。"#,
            r#"将<f id="8">c</f>与<f id="07">a b</f>比较。"#,
            r#"将<f id="8">c</f>与{7:a b}比较。"#,
        ] {
            assert!(try_parse_output(&input, changed).is_err(), "{changed}");
        }
    }

    #[test]
    fn prose_spacing_keeps_the_original_font_code_and_spaces_inside_one_marker() {
        let original = "φ(x, y): \u{f052}2  → \u{f052}";
        let formula = inline_placeholder("", 7, 0, original, original);
        let text = compose_input_text(&[
            InputTextPart::Character { text: "Use  ".into(), coords: None },
            InputTextPart::Text(" ".into()),
            InputTextPart::Text(formula.token.clone()),
        ]);
        assert_eq!(text, format!(r#"Use <f id="7">{original}</f>"#));
        let input = prepare_translated_text(&[text], vec![InputPlaceholder::Formula(formula)], Vec::new());
        assert!(parse_output(&input, &format!(r#"采用 <f id="7">{original}</f>"#)).is_some());
    }

    fn styled_input(source: &str) -> TranslateInput {
        TranslateInput {
            text: format!("<style id='7'>{source}</style>"),
            placeholders: vec![InputPlaceholder::Rich(RichInput {
                id: 7,
                composition_index: 0,
                left: "<style id='7'>".into(),
                right: "</style>".into(),
                left_pattern: String::new(),
                right_pattern: String::new(),
                source_text: source.into(),
            })],
            original_tokens: Vec::new(),
        }
    }

    #[test]
    fn strip_invented_term_wrappers_without_removing_source_markup() {
        let mut input = styled_input("Optical fiber");
        let reply = "<style id='7'><r>光纤</r><r>传感段</r></style>";
        assert_eq!(try_parse_output(&input, reply).unwrap().0, "<style id='7'>光纤传感段</style>");
        assert!(parse_output(&input, "<r>光纤</r>").is_none());
        input.text = "<style id='7'><r>Fiber</r><r>Sensor</r></style>".into();
        assert_eq!(try_parse_output(&input, reply).unwrap().0, reply);
    }

    #[test]
    fn numeric_unity_is_local_to_a_quantitative_comparison() {
        let mut input = TranslateInput {
            text: r#"The correlation is approximately unity <f id="7">C ≈ 1</f> at 20 nm."#.into(),
            placeholders: vec![InputPlaceholder::Formula(inline_placeholder("", 7, 0, "C ≈ 1", "C ≈ 1"))],
            original_tokens: vec![],
        };
        for valid in ["约为1", "接近 1", "近似等于１", "约为一"] {
            let reply = format!(r#"20 nm 时，相关系数{valid}（<f id="7">C ≈ 1</f>）。"#);
            assert!(parse_output(&input, &reply).is_some(), "{valid}");
        }
        for changed in ["约为2", "约为1%", "约为1 nm", "约为-1", "约为1.0", "约为1，约为1", "见图1", "约为1/2"] {
            let reply = format!(r#"20 nm 时，相关系数{changed} <f id="7">C ≈ 1</f>。"#);
            assert!(parse_output(&input, &reply).is_none(), "{changed}");
        }
        assert!(parse_output(&input, r#"相关系数约为1 <f id="7">C ≈ 1</f>。"#).is_none());
        assert!(parse_output(&input, "20 nm 时，相关系数约为1。").is_none());
        input.text = r#"The unity of the groups <f id="7">C ≈ 1</f>."#.into();
        assert!(parse_output(&input, r#"组数约为1 <f id="7">C ≈ 1</f>。"#).is_none());
    }

    #[test]
    fn identify_the_damaged_source_marker_even_after_reordering() {
        let mut input = styled_input("Result");
        let value = measurement_placeholder("", 43, 1, "3 nm").unwrap();
        input.text.push_str(&value.token);
        input.placeholders.push(InputPlaceholder::Formula(value));
        for (reply, expected, position) in [
            ("<style id='7'>结果</style>", OutputError::MissingFormula, 1),
            (r#"<f id="43">3 nm</f><style id='7'>结果</style><f id="43">3 nm</f>"#, OutputError::DuplicateMarker, 1),
            (r#"<f id="43">3 nm</f><style id='7'>结果"#, OutputError::InvalidStyle, 0),
            (r#"<f id="43">3 nm</f><style id='7'> </style>"#, OutputError::InvalidStyle, 0),
        ] {
            let failure = checked_output(&input, reply, true).unwrap_err();
            assert!(matches!(failure, OutputFailure::Marker { issue, index } if (issue, index) == (expected, position)));
        }
    }

    #[test]
    fn restore_list_position_only_if_the_marker_value_is_intact() {
        let mut marker = inline_placeholder("", 1, 0, "(iv)", "(iv)");
        marker.is_list_marker = true;
        let input = TranslateInput {
            text: r#"<f id="1">(iv)</f> Inspect the sample"#.into(),
            placeholders: vec![InputPlaceholder::Formula(marker)],
            original_tokens: vec![],
        };
        assert!(checked_output(&input, r#"检查<f id="1">（四）</f>样品"#, false).is_err());
        let (output, _) = checked_output(&input, r#"检查<f id="1">(iv)</f>样品"#, false).unwrap();
        assert_eq!(output, r#"<f id="1">(iv)</f> 检查样品"#);
    }

    #[test]
    fn invented_display_tags_are_rejected_but_source_literals_are_allowed() {
        let mut input = TranslateInput {
            text: "This gives".into(),
            placeholders: Vec::new(),
            original_tokens: Vec::new(),
        };
        for tag in ["<eq/>", "<eq />", "<EQ>", "</eq>"] {
            assert!(checked_output(&input, &format!("可得{tag}"), false).is_err(), "{tag}");
        }
        input.text = "The literal <eq/> tag".into();
        assert!(checked_output(&input, "字面标签 <eq/>", false).is_ok());
    }

    #[test]
    fn independent_formula_position_is_not_an_inline_formula_value() {
        let input = TranslateInput {
            text: r#"Use <f id="1">x</f> <eq/>"#.into(),
            placeholders: vec![
                InputPlaceholder::Formula(inline_placeholder("", 1, 0, "x", "x")),
                InputPlaceholder::Formula(FormulaInput {
                    id: 2,
                    composition_range: 0..0,
                    token: "<eq/>".into(),
                    pattern: "<eq/>".into(),
                    source_chars: String::new(),
                    is_list_marker: false,
                }),
            ],
            original_tokens: vec![],
        };
        let reply = r#"用<f id="1">x</f><eq/>"#;
        assert_eq!(checked_output(&input, reply, false).unwrap().0, reply);
        assert!(checked_output(&input, r#"用<f id="1">变量</f><eq/>"#, false).is_err());
        assert!(checked_output(&input, r#"用<f id="1">x</f><f id="2">文字</f>"#, false).is_err());
    }

    #[test]
    fn display_boundary_rejects_a_moved_or_emptied_clause() {
        let mut input = TranslateInput {
            text: "This gives".into(),
            placeholders: Vec::new(),
            original_tokens: Vec::new(),
        };
        input.append_display();
        assert!(checked_output(&input, "可得 <eq/>  ", false).is_ok());
        assert!(checked_output(&input, "<eq/>可得", false).is_err());
        assert!(checked_output(&input, "可得<eq/>多出的说明", false).is_err());

        input.text.push_str(" where power is fixed.");
        assert!(checked_output(&input, "可得<eq/>其中功率恒定。", false).is_ok());
        for invalid in ["<eq/>可得其中功率恒定。", "可得其中功率恒定。<eq/>"] {
            assert!(checked_output(&input, invalid, false).is_err(), "{invalid}");
        }
    }

    #[test]
    fn display_boundary_rejects_exchanged_inline_values_even_with_equal_counts() {
        let mut input = TranslateInput {
            text: r#"For <f id="1">x</f> we have"#.into(),
            placeholders: vec![InputPlaceholder::Formula(inline_placeholder("", 1, 0, "x", "x"))],
            original_tokens: Vec::new(),
        };
        input.append_display();
        input.text.push_str(r#" where <f id="3">y</f> is fixed."#);
        input.placeholders.push(InputPlaceholder::Formula(inline_placeholder("", 3, 0, "y", "y")));
        let valid = r#"由<f id="1">x</f>可得<eq/>其中<f id="3">y</f>恒定。"#;
        let exchanged = r#"由<f id="3">y</f>可得<eq/>其中<f id="1">x</f>恒定。"#;
        assert!(checked_output(&input, valid, false).is_ok());
        assert!(checked_output(&input, exchanged, false).is_err());
    }

    #[test]
    fn preserve_literal_marker_counts_without_creating_pdf_objects() {
        let input = TranslateInput {
            text: "The labels are {7:4}, {7:4} and {v3}.".into(),
            placeholders: Vec::new(),
            original_tokens: Vec::new(),
        };
        let reply = "标签为 {v3}、{7:4} 和 {7:4}。";
        assert_eq!(parse_output(&input, reply), Some(vec![ParsedPart::Text(reply.into())]));
        for changed in ["标签为 {7:4}、{7:4}。", "标签为 {v3} 和 {7:4}。", "标签为 {v3}、{v3} 和 {7:4}、{7:4}。"] {
            assert_eq!(try_parse_output(&input, changed), Err(OutputError::UnknownMarker), "{changed}");
        }
    }

    #[test]
    fn old_literal_with_the_same_digits_as_a_formula_stays_prose() {
        let input = TranslateInput {
            text: r#"Label {7:4} refers to <f id="7">x</f>."#.into(),
            placeholders: vec![InputPlaceholder::Formula(inline_placeholder("", 7, 2, "x", "x"))],
            original_tokens: vec![],
        };
        let reply = r#"<f id="7">x</f>对应标签 {7:4}。"#;
        assert_eq!(parse_output(&input, reply), Some(vec![
            ParsedPart::Formula { composition_index: 2 },
            ParsedPart::Text("对应标签 {7:4}。".into()),
        ]));
        assert!(parse_output(&input, "对应标签 {7:4}。").is_none());
    }

    #[test]
    fn choose_a_fresh_formula_id_when_the_source_already_contains_that_opening() {
        let source = r#"Example <f id="7">literal</f>"#;
        let marker = inline_placeholder(source, 7, 1, "x", "x");
        assert_eq!(marker.id, 8);
        assert_eq!(marker.token, r#"<f id="8">x</f>"#);
        let input = TranslateInput {
            text: format!("{source} and {}", marker.token),
            placeholders: vec![InputPlaceholder::Formula(marker)],
            original_tokens: vec![],
        };
        let reply = r#"示例 <f id="7">literal</f> 与<f id="8">x</f>"#;
        assert_eq!(parse_output(&input, reply), Some(vec![
            ParsedPart::Text(r#"示例 <f id="7">literal</f> 与"#.into()),
            ParsedPart::Formula { composition_index: 1 },
        ]));
    }

    #[test]
    fn keep_style_order_when_equal_variables_change_places() {
        let mut input = styled_input("Increase");
        input.text.push_str(r#" <f id="8">U</f> and <style id='9'>record the result</style> when <f id="10">U</f> changes."#);
        input.placeholders.extend([
            InputPlaceholder::Formula(inline_placeholder("", 8, 1, "U", "U")),
            InputPlaceholder::Rich(RichInput {
                id: 9,
                composition_index: 2,
                left: "<style id='9'>".into(),
                right: "</style>".into(),
                left_pattern: String::new(),
                right_pattern: String::new(),
                source_text: "record the result".into(),
            }),
            InputPlaceholder::Formula(inline_placeholder("", 10, 3, "U", "U")),
        ]);
        let reply = r#"当<f id="10">U</f>变化时，<style id='7'>增大</style><f id="8">U</f>并<style id='9'>记录结果</style>。"#;
        let (_, markers) = checked_output(&input, reply, false).unwrap();
        assert_eq!(markers.into_iter().map(|(_, index)| index).collect::<Vec<_>>(), [3, 0, 1, 2]);
        let reordered = r#"当<f id="10">U</f>变化时，<style id='9'>记录结果</style>并<style id='7'>增大</style><f id="8">U</f>。"#;
        assert!(matches!(checked_output(&input, reordered, false),
            Err(OutputFailure::Marker { issue: OutputError::InvalidStyle, index: 0 })));
    }

    #[test]
    fn shared_extra_closing_has_no_unique_source_marker() {
        let input = styled_input("Result");
        let reply = "<style id='7'>结果</style></style>";
        assert!(matches!(checked_output(&input, reply, false),
            Err(OutputFailure::Reply(OutputError::InvalidStyle))));
    }

    #[test]
    fn reject_invented_styles_and_keep_literal_source_tags() {
        let mut input = prepare_translated_text(&["Result".into()], Vec::new(), Vec::new());
        for reply in [
            r#"结果为<f id="99">x</f>。"#,
            "结果为正常</f>。",
            "结果为<style id='999'>正常</style>。",
            "结果为<STYLE id=\"42\">正常</STYLE>。",
            "结果为<b12>正常</b12>。",
            "结果为正常</style>。",
            "结果为<ref-0/>正常。",
            "结果为<ref-part-3>正常</ref-part-3>。",
        ] {
            assert_eq!(try_parse_output(&input, reply), Err(OutputError::UnknownMarker));
        }
        for reply in ["结果为<page-break-2/>正常。", "结果为<column-break/>正常。"] {
            assert_eq!(try_parse_output(&input, reply), Err(OutputError::InvalidBreak));
        }
        input.text = "The literal tags are <ref-0/> and <page-break/>.".into();
        assert!(try_parse_output(&input, "字面标签是 <ref-0/> 和 <page-break/>。").is_ok());
        input.text = "Enter <style id='999'>value</style>".into();
        let reply = "输入 <style id='999'>value</style>";
        assert_eq!(parse_output(&input, reply), Some(vec![ParsedPart::Text(reply.into())]));
        let mut styled = styled_input("Example");
        styled.text.push_str(&input.text);
        let reply = format!("<style id='7'>示例</style>{reply}");
        assert!(try_parse_output(&styled, &reply).is_ok());
        let nested = styled_input("Use <style id='42'>text</style> here");
        let reply = "<style id='7'>在这里使用 <style id='42'>text</style> 标签</style>";
        assert_eq!(
            parse_output(&nested, reply),
            Some(vec![ParsedPart::Rich {
                composition_index: 0,
                text: "在这里使用 <style id='42'>text</style> 标签".into(),
                matches_source: false,
            }]),
        );
    }

    #[test]
    fn choose_a_fresh_opening_id_when_the_closing_tag_is_shared() {
        struct LiteralTags(String);

        impl PlaceholderRegex for LiteralTags {
            type Error = ();

            fn compile(&mut self, pattern: &str, _: bool) -> Result<u64, Self::Error> {
                self.0 = pattern.into();
                Ok(0)
            }

            fn find_all(&mut self, _: u64, text: &str) -> Result<Vec<RegexMatch>, Self::Error> {
                Ok(regex::Regex::new(&self.0).unwrap().find_iter(text).map(|found| RegexMatch {
                    full: found.as_str().into(),
                    start: found.start(),
                    end: found.end(),
                    groups: Vec::new(),
                }).collect())
            }
        }

        let marker = rich_placeholder(
            &mut LiteralTags(String::new()),
            "Example <style id='7'>text</style>",
            7,
            0,
            |id| {
                assert!(id <= 8);
                let left = format!("<style id='{id}'>");
                Ok((left.clone(), "</style>".into(), left, "</style>".into()))
            },
            "Example".into(),
        ).unwrap();
        assert_eq!(marker.id, 8);
    }

    #[test]
    fn reject_emptied_styled_text_but_allow_styled_separators() {
        for gap in ["", " ", "\u{3000}"] {
            let reply = format!("<style id='7'>{gap}</style>关键词");
            assert_eq!(try_parse_output(&styled_input("Keywords"), &reply), Err(OutputError::InvalidStyle));
            assert!(try_parse_output(&styled_input(" "), &reply).is_ok());
        }
    }

    #[test]
    fn locate_literal_quantities_at_their_original_byte_offsets() {
        let prefix = r#"首次<f id="125">89.63%</f>，再次<f id="1000001">900 nm</f>，差值为"#;
        for quantity in ["89.63％", "89.63 %", "８９.６３\u{202f}％"] {
            let text = format!("{prefix}{quantity}。");
            assert_eq!(measurement_offset(&text, "89.63%"), Some(prefix.len()));
        }
        assert_eq!(measurement_offset(prefix, "89.63%"), None);
        assert_eq!(measurement_offset(prefix, "900nm"), None);
        assert_eq!(measurement_offset(prefix, "125"), None);
        assert_eq!(measurement_offset("文献[12]和<style id='12'>120</style>", "12"), None);
        assert_eq!(measurement_offset("温度−２ °C", "-2°C"), Some("温度".len()));
    }
}
