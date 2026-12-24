use babeldoc_ir::{
    FormulaPool, IneligibleReason, ParagraphOrigin, StylesAndFormulasCharacterPayload,
    StylesAndFormulasParagraph, StylesAndFormulasParagraphContent, TranslationCharacterPayload,
    TranslationParagraph, TranslationParagraphContent, UnicodeDecodeStatus,
};

use crate::shared::layout_helper::unicode::is_python_strip_whitespace;
use std::sync::LazyLock;

/// A paragraph's glyphs can all be copied locally when removing protected
/// runs leaves no prose. A single Latin or Greek letter beside such a run is
/// a variable or unit. Single letters in other scripts can carry meaning.
pub fn preserve_symbol_paragraph(paragraph: &StylesAndFormulasParagraph) -> bool {
    use crate::shared::layout_helper::CharacterLike;
    let mut has_protected = false;
    let mut letter = None;
    for part in paragraph.content() {
        match part {
            StylesAndFormulasParagraphContent::StyledSourceText { value }
                if !*value.literal_reference() => {
                    for character in value.characters() {
                        if let Some(glyph) = character.char_unicode_cow() {
                            for ch in glyph.chars().filter(|ch| ch.is_alphabetic()) {
                                if letter.replace(ch).is_some() {
                                    return false;
                                }
                            }
                        }
                    }
                }
            _ => has_protected = true,
        }
    }
    if !has_protected {
        return paragraph.unicode().as_deref().is_some_and(symbols_only);
    }
    letter.is_none_or(|c| {
        c.is_ascii_alphabetic() || matches!(c, '\u{370}'..='\u{3ff}' | '\u{1f00}'..='\u{1fff}')
    })
}

fn symbols_only(text: &str) -> bool {
    !text.chars().any(char::is_alphabetic)
}

#[test]
fn preserve_formula_fragments_without_hiding_prose() {
    use babeldoc_ir::{
        BoundingBox, DebugId, FormulaId, LayoutId, ParagraphId, ParagraphLayoutRole,
        ParagraphOcrState, RenderOrder, RenderScope, SourceRenderMode, SourceVisibilitySignals,
        StyleId, StylesAndFormulasCharacter, StylesAndFormulasStyledSourceText,
    };
    use StylesAndFormulasParagraphContent::{Formula, StyledSourceText};

    let bounds = BoundingBox { x: 0., y: 0., x2: 50., y2: 10. };
    let text = |s: &str, protected| {
        let characters = s.chars().map(|ch| StylesAndFormulasCharacter::new(
            None, None, StyleId(0), bounds, RenderOrder::Original { order: 0, sub: 0 },
            1., false, None, false, None, StylesAndFormulasCharacterPayload::SourceGlyph {
                cid: ch as i64, decode: UnicodeDecodeStatus::Decoded { text: ch.to_string() },
                visual_bbox: bounds, scope: RenderScope::PageMainStream,
                render_mode: SourceRenderMode::Fill, visibility: SourceVisibilitySignals::default(),
            },
        )).collect();
        StyledSourceText {
            value: StylesAndFormulasStyledSourceText::new(protected, bounds, StyleId(0), characters),
        }
    };
    let keep = |s: &str| preserve_symbol_paragraph(&StylesAndFormulasParagraph::new(
        vec![], ParagraphId(0), ParagraphOrigin::DocumentText {
            debug_id: DebugId("sample".into()), layout_id: LayoutId(0),
            layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "plain text".into(),
        }, Some(bounds), Some(StyleId(0)),
        vec![Formula { id: FormulaId(0) }, text(s, false), text("MHz", true), Formula { id: FormulaId(1) }],
        RenderScope::PageMainStream, Some(format!("α {s} MHz β")), false, false, None,
        ParagraphOcrState::VisibleVector, None, None,
    ));
    for fragment in ["Y ", "F ", "–,/", "(/m)", "T", "Δ"] {
        assert!(keep(fragment), "{fragment}");
    }
    for prose in ["rate", "The value is", "图", "図", "표"] {
        assert!(!keep(prose), "{prose}");
    }
}

pub(super) fn period_ends_sentence(before: &str, after: &str) -> bool {
    if after
        .trim_start_matches('.')
        .starts_with([',', ';', '，', '；'])
    {
        return false;
    }
    if after
        .starts_with(|character: char| character.is_ascii_lowercase() || character.is_ascii_digit())
    {
        return false;
    }
    let word = before
        .rsplit(|character: char| !character.is_alphabetic() && character != '.')
        .next()
        .unwrap();
    if word.len() == 1 && word.starts_with(|character: char| character.is_ascii_uppercase()) {
        return false;
    }
    !matches!(
        word.to_ascii_lowercase().as_str(),
        "fig"
            | "figs"
            | "eq"
            | "eqs"
            | "eqn"
            | "eqns"
            | "ref"
            | "refs"
            | "sec"
            | "secs"
            | "vol"
            | "no"
            | "pp"
            | "dr"
            | "prof"
            | "mr"
            | "mrs"
            | "ms"
            | "al"
            | "e.g"
            | "i.e"
            | "vs"
            | "cf"
    )
}

pub fn caption_heading(text: &str) -> bool {
    static CAPTION: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i)^\s*(?:fig(?:ure)?\.?|table|图|表)\s*(?:[0-9]+[a-z]?|[ivxlcdm]+)\s*[:.：。]").unwrap()
    });
    CAPTION.is_match(text)
}

/// A physical break is weak evidence. Require prose on both sides and a
/// continuation, allowing a quantity or an acronym after a connecting word.
pub fn sentence_continues(left: &str, right: &str) -> bool {
    let end = left.trim_end().trim_end_matches(['\'', '"', '’', '”', ')', ']', '}', '»', '」', '』']).trim_end();
    let start = right.trim_start().trim_start_matches(['(', '“', '‘']).trim_start();
    if !end.chars().any(char::is_alphabetic) || !start.chars().any(char::is_alphabetic) {
        return false;
    }
    if super::cross_references::continues_equation_reference(left, right) {
        return true;
    }
    if let Some(prefix) = end.strip_suffix('.') {
        return !period_ends_sentence(prefix, "")
            && (start.starts_with(|symbol: char| symbol.is_lowercase() || symbol.is_numeric())
                || start.starts_with('['));
    }
    if end.ends_with(['?', '!', ':', ';', '。', '！', '？', '：', '；', '…']) {
        return false;
    }
    if start.starts_with(char::is_lowercase) || start.starts_with([',', ')', ']', '–', '—']) {
        return true;
    }
    let continuation = right.trim_start();
    if continuation.starts_with(['(', '（'])
        && let Some(abbreviation) = super::glossary::abbreviations(continuation).next()
        && abbreviation.parentheses.start() == 0
        && continuation[abbreviation.parentheses.end()..].trim_start().starts_with(char::is_lowercase)
    {
        return true;
    }
    let first = start.split_whitespace().next().unwrap();
    let connector = end.split_whitespace().next_back().unwrap().to_ascii_lowercase();
    let needs_object = matches!(connector.as_str(), "and" | "or" | "of" | "to" | "for" | "with" | "by" | "at" |
        "using" | "in" | "on" | "from" | "through" | "between" | "the" | "via" | "into" | "as");
    let begins_with_parenthesized_label = right.trim_start().starts_with(['(', '（']);
    let acronym = !begins_with_parenthesized_label
        && first.chars().filter(|letter| letter.is_uppercase()).count() >= 2;
    (needs_object || acronym) && start.chars().any(char::is_lowercase)
}

/// Text-only fallback for unlabelled publication furniture and bibliographies.
/// Keep prose that merely mentions a URL, an institution or a funding agency.
pub fn preserve_source_text(text: &str) -> bool {
    static METADATA: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(concat!(
        r"(?i)^(?:(?:doi\s*:?\s*|digital object identifier\s*:?[ ]*)?(?:https?://\S+|www\.\S+|10\.\d{4,9}/\S+)",
        r"|(?:e-?mail\s*:?\s*)?[^\s@]+@[^\s@]+\.[^\s@]+|references|bibliography)$",
        r"|^(?:©\s*\d{4}|copyright\s*(?:©|\(c\)|\d{4})|authorized licensed use limited to:|this work is licensed under)",
        r"|\bUTC from IEEE Xplore\. Restrictions apply\.?$|^\d{4}-\d{3}[\dX].{0,60}©",
        r"|^\[\s*\d+\s*\].{0,360}(?:\bvol\.\s*\d|\bpp\.\s*\d|\bdoi:\s*10\.|\[\s*\d+\s*\]\s*[A-Z]\.)",
        r"|^(?:page\s+)?\d+\s+of\s+\d+$|^peer review$|\bfor peer review$",
        r"|^(?:received\s*:.+\b(?:revised|accepted)\s*:|manuscript received .+\b(?:revised|accepted)\b|academic editor:)",
        r"|^(?:orcid(?:\s+id)?\s*:\s*)?\d{4}-\d{4}-\d{4}-\d{3}[\dX]$",
        r"|^(?-i:JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)\s+(?:19|20)\d{2}$",
        r"|^citation:\s*(?-i:[\p{Lu}][\p{L}'’.-]+,\s*[\p{Lu}]\.)",
        r"|^(?:\[\s*\d+\s*\]|\d+[.)])\s*(?-i:[\p{Lu}][\p{L}'’-]+)\s+(?-i:[\p{Lu}]{1,4})\b.{0,145}\((?:19|20)\d{2}\)\s+\p{L}",
        r"|^(?-i:[\p{Lu}'’.-]+)\s+et\s*al\.\s*:\s*(?-i:[\p{Lu}\d\s.-]+)$",
        r#"|^```|^#include\s*[<"]|^(?:def|fn)\s+\w+\s*\([^)]*\)\s*[:{]"#,
    )).unwrap());
    static AFFILIATION: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(concat!(
        r"(?i)^(?:.{1,160}\b(?:is|are) with (?:the )?|[\d*†‡,\s]*|.{1,320}[\d†‡∗]\s*)",
        r"(?:department of|school of|faculty of|(?-i:(?:\p{Lu}[\p{L}.-]+\s+){0,5})(?:university|institute|laboratory|college)\b)",
        r"|^.{1,260},\s*(?:senior\s*member|member|fellow),\s*IEEE$",
    )).unwrap());
    // Some PDFs insert zero-width characters between each glyph of a link.
    let without_format = text.contains(['\u{200b}', '\u{200c}', '\u{200d}', '\u{feff}'])
        .then(|| text.replace(['\u{200b}', '\u{200c}', '\u{200d}', '\u{feff}'], ""));
    let text = without_format.as_deref().unwrap_or(text).trim();
    symbols_only(text) || METADATA.is_match(text) || is_bibliography_block(text)
        || (text.contains(',') && AFFILIATION.is_match(text)
            && !text.contains("received the ") && !text.contains("research interests"))
}

/// Layout detectors sometimes merge a full bibliography column into plain text.
/// Identify repeated numbered author lists even if the column opens mid-entry.
pub fn is_bibliography_block(text: &str) -> bool {
    static ENTRY: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(concat!(
        r"(?:^|[\s.])(?:\[\s*\d{1,4}\s*\]|\d{1,4}[.)])\s*",
        r"(?:(?:\p{Lu}\.\s*){1,4}\p{Lu}[\p{L}'’-]+,",
        r"|\p{Lu}[\p{L}'’-]+,\s*\p{Lu}\.",
        r"|\p{Lu}[\p{L}'’-]+\s+\p{Lu}{1,4}(?:,|\s+et\s*al\b|\s*\((?:19|20)\d{2}\)))",
    )).unwrap());
    static JOURNAL_DOI: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(concat!(
        r"(?i)\b\d{1,4}\s*:\s*\d+(?:\s*[–-]\s*\d+)?\s*[.;]\s*",
        r"h\s*t\s*t\s*p\s*s?\s*:\s*/\s*/\s*d\s*o\s*i\s*\.\s*o\s*r\s*g\s*/\s*1\s*0\s*\.",
        r"[\d\s]+/[-\w./()\s]+$",
    )).unwrap());
    (text.len() >= 90 && ENTRY.find_iter(text).nth(1).is_some()) || JOURNAL_DOI.is_match(text)
}

#[test]
fn keep_metadata_without_suppressing_explanations_or_biographies() {
    for text in ["—,±† .", "14 of 22", "Sensors 2023, 11, x FOR PEER REVIEW", "VARGAS etal.: EXAMPLE PAPER",
        "4. L. Feng, J. Du, and Y. Li, Optical communication networks, Engineering 19 (2024). 5. K. Yu, Light sources, Photonics, 2023.",
        "1. Chen, Q. Cardiovascular maintenance. J. Medical Science 2025, 39, 10. 2. Liang, F.; Wang, Y. Animal optics. 2021.",
        "surface plasmon resonance. Opt Quant Electron 55:1047. https://doi.org/10.1007/s11082-023-05249-y 5. Xu T et al (2025) A sensor. 6. Liu R, Si J (2025) Testing.",
        "19. Gao CX, Qu QS, Zhao WM et al (2026) Highly Sensitive D-Shaped Photonic Crystal Fiber SPR Sensor",
        "surface plasmon resonance. Opt Quant Electron 55:1047. h t t p s : / / d o i . o r g / 10.1007/s11082-023-05249-y",
        "surface plasmon resonance. Opt Quant Electron 55:1047. https://doi.org/10.1007/s11082-023-05249-y",
        "ORCID iD: 0000-0002-1418-167X", "Citation: Han, F.; He, Y.; Zhu, H.; Zhou, K.",
        "Academic Editor: Flavio Esposito", "Manuscript received September 3; revised September 5",
        "doi: 10.1234/path", "https://example.com/a", "© 2020 IEEE.",
        "19:37 UTC from IEEE Xplore. Restrictions apply.", "def calculate(x):",
        "J. Lee is with the Department of Physics, Yale University, USA.",
        "A. Smith,1, † 1Department of Physics, Yale University, USA",
        "[21] J. Lee, ‘Measurements,’ Phys. Rev., vol. 2, 2024."] {
        assert!(preserve_source_text(text), "{text}");
    }
    for text in ["See https://example.com/a for details.", "The DOI is 10.1234/path.",
        "A. Smith received the Ph.D. degree from Yale University, USA.",
        "This work was funded by Yale University, project 1234.", "[21] shows the results.",
        "The reviewers asked to revise the figures.", "A is the input parameter.", "文", "−ΔT measures temperature."] {
        assert!(!preserve_source_text(text), "{text}");
    }
}

fn is_sf_char_cid(payload: &StylesAndFormulasCharacterPayload) -> bool {
    match payload {
        StylesAndFormulasCharacterPayload::SourceGlyph { decode, .. } => match decode {
            UnicodeDecodeStatus::FallbackCid { .. } => true,
            UnicodeDecodeStatus::Decoded { text } => is_cid_text(text),
        },
        StylesAndFormulasCharacterPayload::SyntheticSpace { .. } => false,
    }
}

fn is_tr_char_cid(payload: &TranslationCharacterPayload) -> bool {
    match payload {
        TranslationCharacterPayload::SourceGlyph { decode, .. } => match decode {
            UnicodeDecodeStatus::FallbackCid { .. } => true,
            UnicodeDecodeStatus::Decoded { text } => is_cid_text(text),
        },
        TranslationCharacterPayload::SyntheticSpace { .. } => false,
    }
}

fn sf_char_is_space(payload: &StylesAndFormulasCharacterPayload) -> bool {
    match payload {
        StylesAndFormulasCharacterPayload::SourceGlyph { decode, .. } => match decode {
            UnicodeDecodeStatus::Decoded { text } => python_isspace(text),
            UnicodeDecodeStatus::FallbackCid { .. } => false,
        },
        StylesAndFormulasCharacterPayload::SyntheticSpace { .. } => true,
    }
}

fn tr_char_is_space(payload: &TranslationCharacterPayload) -> bool {
    match payload {
        TranslationCharacterPayload::SourceGlyph { decode, .. } => match decode {
            UnicodeDecodeStatus::Decoded { text } => python_isspace(text),
            UnicodeDecodeStatus::FallbackCid { .. } => false,
        },
        TranslationCharacterPayload::SyntheticSpace { .. } => true,
    }
}

pub fn is_cid_paragraph(paragraph: &StylesAndFormulasParagraph, formulas: &FormulaPool) -> bool {
    let mut total = 0usize;
    let mut cid_count = 0usize;
    for composition in paragraph.content() {
        match composition {
            StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                for ch in value.characters() {
                    total += 1;
                    if is_sf_char_cid(ch.payload()) {
                        cid_count += 1;
                    }
                }
            }
            StylesAndFormulasParagraphContent::Formula { id } => {
                if let Some(formula) = formulas.try_get(*id) {
                    for ch in &formula.characters {
                        total += 1;
                        if is_sf_char_cid(ch.payload()) {
                            cid_count += 1;
                        }
                    }
                }
            }
        }
    }
    cid_count * 5 > total * 4
}

pub fn is_cid_translation_paragraph(
    paragraph: &TranslationParagraph,
    formulas: &FormulaPool,
) -> bool {
    let mut total = 0usize;
    let mut cid_count = 0usize;
    for composition in paragraph.content() {
        match composition {
            TranslationParagraphContent::StyledSourceText { value } => {
                for ch in value.characters() {
                    total += 1;
                    if is_tr_char_cid(ch.payload()) {
                        cid_count += 1;
                    }
                }
            }
            TranslationParagraphContent::TranslatedText { .. } => continue,
            TranslationParagraphContent::Formula { id } => {
                if let Some(formula) = formulas.try_get(*id) {
                    for ch in &formula.characters {
                        total += 1;
                        if is_sf_char_cid(ch.payload()) {
                            cid_count += 1;
                        }
                    }
                }
            }
        }
    }
    cid_count * 5 > total * 4
}

pub fn is_cid_text(text: &str) -> bool {
    text.strip_prefix("(cid:")
        .and_then(|tail| tail.strip_suffix(')'))
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

pub fn is_pure_numeric_paragraph(paragraph: &StylesAndFormulasParagraph) -> bool {
    let Some(text) = paragraph.unicode().as_deref() else {
        return false;
    };
    is_pure_numeric_text(text)
}

pub fn is_pure_numeric_translation_paragraph(paragraph: &TranslationParagraph) -> bool {
    let Some(text) = paragraph.unicode().as_deref() else {
        return false;
    };
    is_pure_numeric_text(text)
}

pub fn is_pure_numeric_text(text: &str) -> bool {
    let text = trim_python_whitespace(text);
    if text.is_empty() {
        return false;
    }
    let text = text.strip_prefix('-').unwrap_or(text);
    if text.is_empty() {
        return false;
    }
    let mut parts = text.split('.');
    let integer = parts.next().unwrap_or_default();
    let fraction = parts.next();
    parts.next().is_none()
        && !integer.is_empty()
        && integer.chars().all(is_decimal_digit)
        && fraction
            .is_none_or(|fraction| !fraction.is_empty() && fraction.chars().all(is_decimal_digit))
}

pub fn is_placeholder_only_paragraph(paragraph: &StylesAndFormulasParagraph) -> bool {
    if paragraph.unicode().as_deref().is_none_or(str::is_empty) {
        return false;
    }
    paragraph
        .content()
        .iter()
        .all(|composition| match composition {
            StylesAndFormulasParagraphContent::Formula { .. } => true,
            StylesAndFormulasParagraphContent::StyledSourceText { value } => value
                .characters()
                .iter()
                .all(|character| sf_char_is_space(character.payload())),
        })
}

pub fn is_placeholder_only_translation_paragraph(paragraph: &TranslationParagraph) -> bool {
    if paragraph.unicode().as_deref().is_none_or(str::is_empty) {
        return false;
    }
    paragraph
        .content()
        .iter()
        .all(|composition| match composition {
            TranslationParagraphContent::Formula { .. } => true,
            TranslationParagraphContent::StyledSourceText { value } => value
                .characters()
                .iter()
                .all(|character| tr_char_is_space(character.payload())),
            TranslationParagraphContent::TranslatedText { value } => {
                python_isspace(value.unicode())
            }
        })
}

/// Classifies the 8 explicit translation ineligibility reasons.
pub fn classify_ineligible_reason(
    paragraph: &StylesAndFormulasParagraph,
    formulas: &FormulaPool,
    min_text_length: usize,
) -> Option<IneligibleReason> {
    if !matches!(paragraph.origin(), ParagraphOrigin::DocumentText { .. }) {
        return Some(IneligibleReason::NoDocumentOrigin);
    }
    if paragraph.content().is_empty() {
        return Some(IneligibleReason::EmptyComposition);
    }
    if paragraph.content().len() == 1
        && matches!(
            paragraph.content()[0],
            StylesAndFormulasParagraphContent::Formula { .. }
        )
    {
        return Some(IneligibleReason::SingleFormulaOrUnicode);
    }
    if *paragraph.vertical() {
        return Some(IneligibleReason::VerticalText);
    }
    if is_cid_paragraph(paragraph, formulas) {
        return Some(IneligibleReason::CidText);
    }
    if is_pure_numeric_paragraph(paragraph) {
        return Some(IneligibleReason::PureNumeric);
    }
    if is_placeholder_only_paragraph(paragraph) {
        return Some(IneligibleReason::FormulaOrWhitespaceOnly);
    }
    let chars = paragraph
        .unicode()
        .as_deref()
        .map_or(0, |text| text.chars().count());
    if chars < min_text_length {
        return Some(IneligibleReason::BelowMinLength {
            chars,
            min_length: min_text_length,
        });
    }
    None
}

fn python_isspace(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_python_strip_whitespace)
}

fn trim_python_whitespace(text: &str) -> &str {
    let start = text
        .char_indices()
        .find(|(_, ch)| !is_python_strip_whitespace(*ch))
        .map_or(text.len(), |(i, _)| i);
    let end = text
        .char_indices()
        .rev()
        .find(|(_, ch)| !is_python_strip_whitespace(*ch))
        .map_or(start, |(i, ch)| i + ch.len_utf8());
    &text[start..end]
}

// Unicode General_Category=Nd ranges from the Python 3.13 runtime used by this port.
fn is_decimal_digit(ch: char) -> bool {
    const RANGES: &[(u32, u32)] = &[
        (0x30, 0x39),
        (0x660, 0x669),
        (0x6f0, 0x6f9),
        (0x7c0, 0x7c9),
        (0x966, 0x96f),
        (0x9e6, 0x9ef),
        (0xa66, 0xa6f),
        (0xae6, 0xaef),
        (0xb66, 0xb6f),
        (0xbe6, 0xbef),
        (0xc66, 0xc6f),
        (0xce6, 0xcef),
        (0xd66, 0xd6f),
        (0xde6, 0xdef),
        (0xe50, 0xe59),
        (0xed0, 0xed9),
        (0xf20, 0xf29),
        (0x1040, 0x1049),
        (0x1090, 0x1099),
        (0x17e0, 0x17e9),
        (0x1810, 0x1819),
        (0x1946, 0x194f),
        (0x19d0, 0x19d9),
        (0x1a80, 0x1a89),
        (0x1a90, 0x1a99),
        (0x1b50, 0x1b59),
        (0x1bb0, 0x1bb9),
        (0x1c40, 0x1c49),
        (0x1c50, 0x1c59),
        (0xa620, 0xa629),
        (0xa8d0, 0xa8d9),
        (0xa900, 0xa909),
        (0xa9d0, 0xa9d9),
        (0xa9f0, 0xa9f9),
        (0xaa50, 0xaa59),
        (0xabf0, 0xabf9),
        (0xff10, 0xff19),
        (0x104a0, 0x104a9),
        (0x10d30, 0x10d39),
        (0x11066, 0x1106f),
        (0x110f0, 0x110f9),
        (0x11136, 0x1113f),
        (0x111d0, 0x111d9),
        (0x112f0, 0x112f9),
        (0x11450, 0x11459),
        (0x114d0, 0x114d9),
        (0x11650, 0x11659),
        (0x116c0, 0x116c9),
        (0x11730, 0x11739),
        (0x118e0, 0x118e9),
        (0x11950, 0x11959),
        (0x11c50, 0x11c59),
        (0x11d50, 0x11d59),
        (0x11da0, 0x11da9),
        (0x11f50, 0x11f59),
        (0x16a60, 0x16a69),
        (0x16ac0, 0x16ac9),
        (0x16b50, 0x16b59),
        (0x1d7ce, 0x1d7ff),
        (0x1e140, 0x1e149),
        (0x1e2f0, 0x1e2f9),
        (0x1e4f0, 0x1e4f9),
        (0x1e950, 0x1e959),
        (0x1fbf0, 0x1fbf9),
    ];
    let code = ch as u32;
    RANGES
        .iter()
        .any(|(start, end)| (*start..=*end).contains(&code))
}


pub use super::reference::{reference_parts, reference_metadata_ranges};
pub fn join_spaced_reference_links(text: &str) -> String {
    super::reference::join_spaced_reference_links_owned(text.to_owned())
}
