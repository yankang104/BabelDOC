//! Serial formula/style classification over `babeldoc-ir`.
use super::styles_and_formulas_config::StylesAndFormulasConfig;
use super::tree_metrics::*;
use crate::shared::formula_helper::{self as fh, FUNCTION_OPERATOR, FUNCTION_SUFFIX};
use crate::shared::layout_helper::{
    self as lh, CharacterLike, LEFT_BRACKET, LayoutIndex, RIGHT_BRACKET,
    flat_curve_overlaps_box, is_bullet_point, is_same_style,
};
use crate::translation::cross_references::{
    continues_equation_reference, equation_mentions, is_body, parenthesized_labels, reference_boundary,
};
use crate::{StageContext, StageError};
use babeldoc_ir::{
    BoundingBox, FontPool, Formula, FormulaId, FormulaPool,
    FormulaProtectionReason, GraphicOpPool, GraphicStatePool,
    ParagraphFinderCharacter, ParagraphFinderCharacterPayload, ParagraphFinderCurve,
    ParagraphFinderFormInstance, ParagraphFinderIrDocument, ParagraphFinderIrPage,
    ParagraphFinderParagraph, ParagraphFinderParagraphContent, ParagraphOrigin, RenderScope,
    StyleId, StylePool, StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload,
    StylesAndFormulasCurve, StylesAndFormulasFormInstance, StylesAndFormulasIrDocument,
    StylesAndFormulasIrPage, StylesAndFormulasParagraphContent, StylesAndFormulasStyledSourceText,
};
use log::debug;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::LazyLock;

const LOG_TARGET: &str = "babeldoc.format.pdf.document_il.midend.styles_and_formulas";

mod inline_graphics;
static TRANSLATABLE_FORMULA_PATTERN: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"^[, .]+$").expect("literal translatable punctuation regex")
});
const RELATION_SIGNS: &[char] = &['=', '<', '>', '≤', '≥', '≈', '≠'];
// A PDF can decode a printed minus as a soft hyphen. It is a sign only
// inside numeric syntax. Do not normalize source glyphs or prose hyphens.
const EXPONENT: &str = r"(?:[Ee][+−\x{ad}-]?\d+)?";

const POWER_OF_TEN: &str = r"10\s*(?:\^?\s*[−+\x{ad}-]\s*\d+|\^\s*\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)";
const RELATION: &str = r"(?:<=|>=|!=|[=<>≤≥≈≠])";

// A scalar relation in prose is translatable. Its type does not depend on
// the length or capitalization of the name. Bind signs to numeric literals.
static LABELED_VALUE: LazyLock<regex::Regex> = LazyLock::new(|| {
    let unit = crate::translation::ordinary::measurement_unit_pattern();
    let scalar = format!(r"(?:[±+−\x{{ad}}-]\s*)?(?:\d+(?:,\d{{3}})*(?:\.\d+)?|\.\d+){EXPONENT}(?:\s*×\s*{POWER_OF_TEN})?");
    regex::Regex::new(&format!(
        r"\b(?P<label>[A-Za-z]+|\p{{Greek}})(?:\s+(?P<alias>\(\s*\p{{L}}\s*\)))?\s*(?P<op>{RELATION})\s*(?:(?P<value>{scalar}(?:\s*[±–—]\s*{scalar})?(?:\s*(?P<unit>{unit}))?)|[A-Za-z]+\b)"
    )).unwrap()
});

static INLINE_PROTECTED_RUN: LazyLock<regex::Regex> = LazyLock::new(|| {
    let decimal = format!(r"[+−±-]?\d+(?:,\d{{3}})*(?:\s*\.\s*\d+)?{EXPONENT}");
    let power = POWER_OF_TEN;
    let unit = crate::translation::ordinary::measurement_unit_pattern();
    let product = format!(r"{decimal}\s*×(?:\s*(?:{power}|{decimal})(?:\s*{unit})?)?");
    let quantity = format!(r"{decimal}(?:\s*[±–—]\s*{decimal})?\s*{unit}");
    let bounded = r"(?i:(?:\b(?:min|max)\s*)?)[|∣]\s*[\p{L}\p{N}_]+(?:\s+[\p{L}\p{N}_]+)*\s*[|∣]";
    let relation = format!(r"{bounded}(?:\s*[=≈≤≥]\s*(?:{product}|{power}|{decimal}))?");
    regex::Regex::new(&format!(
        r"{relation}|{product}|\b{power}|{quantity}|[+−-]?\d+(?:,\d{{3}})*(?:\.\d+)?{EXPONENT}|[⁰¹²³⁴⁵⁶⁷⁸⁹]+",
    ))
    .expect("protected inline formula runs")
});
static SERIES_SEPARATOR: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r",\s*(?:\.\s*\.\s*\.|…)\s*,").unwrap()
});
// Named operands are safe only when the entire paragraph is one assignment.
// Allowing them in MATH_TERM would consume adjacent words in ordinary prose.
static STANDALONE_ASSIGNMENT: LazyLock<regex::Regex> = LazyLock::new(|| {
    let name = r"_*[A-Za-z][A-Za-z0-9_]*";
    let operand = format!(r"[+−-]?(?:{name}|(?:\d+(?:\.\d+)?|\.\d+){EXPONENT})");
    regex::Regex::new(&format!(r"^{name}\s*=\s*{operand}(?:\s*[-+−×*/∕÷·^]\s*{operand})*$")).unwrap()
});
static MATH_TERM: LazyLock<regex::Regex> = LazyLock::new(|| {
    let number = format!(r"\d+(?:,\d{{3}})*(?:\.\d+)?{EXPONENT}");
    let letter = r"[A-Za-z\p{Greek}µΩℝℒℂℤℕ]";
    let variable = format!(r"[Δ∆δ]?{letter}(?:_\w+|\d+)?");
    let differential = r"d[flp-z\p{Greek}]";
    let entry = format!(r"[+−-]?(?:{variable}|{number}π?|∞)");
    let matrix = format!(r"\[\s*{entry}(?:(?:\s*[,;]\s*|\s+){entry})+\s*\]T?");
    let bounds = format!(r"\s*{entry}\s*,\s*{entry}\s*");
    let interval = format!(r"(?:\[{bounds}\)|\({bounds}\])");
    let indices = format!(r"\(\s*{variable}\s*=\s*{entry}(?:\s*,\s*(?:\.\s*\.\s*\.\s*,\s*|…\s*,\s*)?{entry})+\s*\)");
    let elements = format!(r"{entry}(?:\s*,\s*{entry})*");
    let space = format!(r"(?:{variable}\b|[\u{{e000}}-\u{{f8ff}}])[⁰¹²³⁴⁵⁶⁷⁸⁹]*");
    let mapping = format!(r"\b{variable}(?:\(\s*{elements}\s*\))?\s*:\s*{space}\s*→\s*{space}");
    let application = format!(r"(?:{variable}\s*)?(?:\(\s*{elements}\s*\)\s*)+");
    let predicate = format!(r"{variable}\s*[:|]\s*{entry}(?:\s*[<>=≤≥≠∈∉]\s*{entry})+");
    let set = format!(r"\{{\s*(?:{elements}|{application}|{predicate})\s*\}}");
    let norm = format!(r"∥\s*(?:{variable}|·)\s*∥");
    let inner_product = format!(r"⟨\s*(?:{entry}|·)\s*,\s*(?:{entry}|·)\s*⟩");
    let product = format!(r"(?:{number})?(?:[A-Za-z]*[\p{{Greek}}µ]{letter}*|[A-Z][A-Za-z])");
    let operand = format!(r"(?:∆(?:{letter}\b)?|\b(?:{number}|[1-9]\d*D|{variable}|{product}|{differential}|lim)\b)[′″⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹₀-₉]*");
    // In a chain the middle operand is bounded on both sides, even if its
    // printed name would be an ordinary word elsewhere.
    let chain = format!(r"\b{number}\s*{RELATION}\s*\p{{L}}+\s*{RELATION}\s*{entry}");
    let series = SERIES_SEPARATOR.as_str();
    regex::Regex::new(&format!(
        r"{chain}|{matrix}|{interval}|{mapping}|{indices}|{set}|{norm}|{inner_product}|{operand}|\b(?:arg\s*)?(?:min|max)\b|\b[A-Za-z]{{2,}}\(|\b(?:{FUNCTION_OPERATOR})\b|\b{letter}{{2}}[⁰¹²³⁴⁵⁶⁷⁸⁹]+|{series}|\.\s*\.(?:\s*\.)?|[()\[\],;…⟨⟩∥|√∑∏∫∂∇∞]|[⁰¹²³⁴⁵⁶⁷⁸⁹]+|<=|>=|!=|[-+−±×*/∕÷·^=<>≤≥≈≠∼∈∉⊂⊆←→]"
    )).expect("mathematical expression terms")
});

fn failed(e: impl std::fmt::Display) -> StageError {
    StageError::failed(e.to_string())
}

fn has_formula_layout(c: &ParagraphFinderCharacter) -> bool {
    c.formula_layout_id().is_some_and(|id| id.0 != 0)
}

fn char_unicode_for_formula(c: &ParagraphFinderCharacter) -> Option<String> {
    c.char_unicode_cow().map(|s| s.into_owned())
}

fn push_unique_reason(reasons: &mut Vec<FormulaProtectionReason>, reason: FormulaProtectionReason) {
    if !reasons.contains(&reason) {
        reasons.push(reason);
    }
}

fn extend_unique_reasons(
    target: &mut Vec<FormulaProtectionReason>,
    other: &[FormulaProtectionReason],
) {
    for &r in other {
        push_unique_reason(target, r);
    }
}

fn separate_token(reasons: &[FormulaProtectionReason]) -> Option<FormulaProtectionReason> {
    reasons.iter().copied().find(|reason| matches!(reason,
        FormulaProtectionReason::ListMarker | FormulaProtectionReason::NumberedPrefix
            | FormulaProtectionReason::SpacedDecimal | FormulaProtectionReason::LinkedCitation))
}

pub(crate) fn combining_accent(symbol: &str) -> Option<char> {
    match symbol {
        "ˆ" | "\u{302}" => Some('\u{302}'),
        "˜" | "\u{303}" => Some('\u{303}'),
        "¯" | "\u{304}" | "\u{305}" => Some('\u{304}'),
        "˙" | "\u{307}" => Some('\u{307}'),
        "¨" | "\u{308}" => Some('\u{308}'),
        "\u{20d7}" => Some('\u{20d7}'),
        _ => None,
    }
}

pub(crate) fn is_tall_delimiter<C: CharacterLike>(glyph: &C, delimiter: &str) -> bool {
    glyph.char_unicode_cow().as_deref() == Some(delimiter)
        && glyph.char_visual_bbox().zip(glyph.char_bounding_box()).is_some_and(|(ink, bounds)| {
            ink.y2 - ink.y > 1.6 * (bounds.y2 - bounds.y)
        })
}

pub(crate) fn accent_above_letter<C: CharacterLike>(mark: &C, letter: &C) -> bool {
    let accent = mark.char_visual_bbox().unwrap();
    let base = letter.char_visual_bbox().unwrap();
    let center = (accent.x + accent.x2) * 0.5;
    let bounds = letter.char_bounding_box().unwrap();
    let height = bounds.y2 - bounds.y;
    (base.x..=base.x2).contains(&center)
        && (-0.08 * height..=0.25 * height).contains(&(accent.y - base.y2))
        && letter.char_unicode_cow().is_some_and(|value| {
            value.starts_with(char::is_alphabetic) && value.chars().count() == 1 && combining_accent(&value).is_none()
        })
}

pub(crate) fn joins_vertical_bar<C: CharacterLike>(top: &C, bottom: &C) -> bool {
    if top.char_unicode_cow().as_deref() != Some("∥") || bottom.char_unicode_cow().as_deref() != Some("∥") {
        return false;
    }
    let upper = top.char_visual_bbox().unwrap();
    let lower = bottom.char_visual_bbox().unwrap();
    let width = upper.x2 - upper.x;
    let height = (upper.y2 - upper.y).min(lower.y2 - lower.y);
    (upper.x - lower.x).abs() <= 0.05 * width && (upper.x2 - lower.x2).abs() <= 0.05 * width
        && (upper.y - lower.y2).abs() <= 0.1 * height
}

fn drawn_consecutively(first: &ParagraphFinderCharacter, second: &ParagraphFinderCharacter) -> bool {
    use babeldoc_ir::RenderOrder::Original;
    matches!((first.render_order(), second.render_order()), (Original { order: previous, .. },
        Original { order: next, .. }) if previous + 1 == *next)
}

fn attach_split_bars(upper: &mut Vec<ParagraphFinderCharacter>, lower: &mut Vec<ParagraphFinderCharacter>) {
    for index in (0..upper.len()).rev() {
        let top = &upper[index];
        if top.char_unicode_cow().as_deref() == Some("∥")
            && let Some(position) = lower.iter().position(|bottom| drawn_consecutively(top, bottom) && joins_vertical_bar(top, bottom))
        {
            lower.insert(position, upper.remove(index));
        }
    }
}

fn attach_bars_across_paragraphs(paragraphs: &mut [LocalParagraph]) {
    for index in 1..paragraphs.len() {
        let (before, after) = paragraphs.split_at_mut(index);
        let upper = &mut before[index - 1];
        let lower = &mut after[0];
        let has_bar = |paragraph: &LocalParagraph| {
            *paragraph.source.ocr_state() == babeldoc_ir::ParagraphOcrState::VisibleVector
                && paragraph.source.unicode().as_ref().is_some_and(|text| text.contains('∥'))
        };
        if upper.source.scope() != lower.source.scope() || !has_bar(upper) || !has_bar(lower) { continue; }
        if let Some(LocalComposition::Line { characters: tops, .. }) = upper.compositions.last_mut()
            && let Some(LocalComposition::Line { characters: bottoms, .. }) = lower.compositions.first_mut()
        {
            attach_split_bars(tops, bottoms);
            if tops.is_empty() { upper.compositions.pop(); }
        }
    }
}

fn operator_position(operator: &ParagraphFinderCharacter, lower: &[ParagraphFinderCharacter]) -> Option<usize> {
    let position = lower.iter().position(|glyph| drawn_consecutively(operator, glyph))?;
    let preceding = lower[..position].iter().rev().find(|glyph| !glyph.is_synthetic_space())?;
    if !drawn_consecutively(preceding, operator) { return None; }
    let left = preceding.char_visual_bbox().unwrap();
    let right = lower[position].char_visual_bbox().unwrap();
    let symbol = operator.char_visual_bbox().unwrap();
    let center = (symbol.x + symbol.x2) * 0.5;
    let axis = (symbol.y + symbol.y2) * 0.5;
    ((left.x2..=right.x).contains(&center) && (left.y..=left.y2).contains(&axis)).then_some(position)
}

fn attach_detached_math(lines: &mut Vec<LocalComposition>) {
    for row in 1..lines.len() {
        let (above, below) = lines.split_at_mut(row);
        let LocalComposition::Line { characters: upper, .. } = &mut above[row - 1] else { continue };
        let LocalComposition::Line { characters: lower, .. } = &mut below[0] else { continue };
        attach_split_bars(upper, lower);
        for index in (0..upper.len()).rev() {
            let glyph = &upper[index];
            let position = match glyph.char_unicode_cow().as_deref() {
                Some(mark) if combining_accent(mark).is_some() => lower.iter().position(|letter| accent_above_letter(glyph, letter)).map(|base| base + 1),
                Some("∑" | "∏" | "∫") => operator_position(glyph, lower),
                _ => continue,
            };
            if let Some(destination) = position {
                lower.insert(destination, upper.remove(index));
            }
        }
    }
    lines.retain(|line| !matches!(line, LocalComposition::Line { characters, .. } if characters.is_empty()));
}

/// An upper and a lower script may have the same x origin. After x sorting
/// their letters interleave, even with synthetic gaps inside one script. Keep
/// the complete cluster as source glyphs so both baselines survive reflow.
fn protect_stacked_scripts(
    characters: &[ParagraphFinderCharacter],
    is_formula: &mut [bool],
    corners: &mut [bool],
    styles: &StylePool,
) {
    let subscript_commas = script_commas(characters);
    for (index, base) in characters.iter().enumerate() {
        if index == 0 && characters.get(1).is_some_and(|next| lh::drop_cap_pair(base, next)) {
            continue;
        }
        if corners[index] || !base.char_unicode_cow().is_some_and(|s| s.chars().count() == 1
            && (s.starts_with(char::is_alphabetic) || matches!(s.as_ref(), ")" | "]" | "}" | "∥" | "⟩"))) {
            continue;
        }
        let em = styles.get(*base.style()).font_size.unwrap_or_default();
        if em <= 0.0 { continue; }
        let origin = base.bounding_box();
        let mut right = origin.x2;
        let mut above = false;
        let mut below = false;
        let mut power_depth = 0;
        let mut end = index + 1;
        for (i, ch) in characters.iter().enumerate().skip(index + 1) {
            if ch.is_synthetic_space() { continue; }
            if ch.char_unicode_cow().as_deref().and_then(combining_accent).is_some() { continue; }
            let b = ch.bounding_box();
            let dy = (b.y - origin.y) / em;
            if b.x - right > em * 0.25 || b.x < origin.x2 - 0.3 * em
                || !(0.12..=0.95).contains(&dy.abs())
                || !styles.get(*ch.style()).font_size.is_some_and(|size| size <= 0.92 * em)
            { break; }
            match ch.char_unicode_cow().as_deref() {
                Some("(") if dy > 0. => power_depth += 1,
                Some(")") if dy > 0. && power_depth > 0 => power_depth -= 1,
                Some(symbol) if symbol.starts_with(char::is_alphanumeric) || subscript_commas.contains(&i) => (),
                _ => break,
            }
            if b.x - origin.x2 <= 0.35 * em {
                above |= dy > 0.0;
                below |= dy < 0.0;
            }
            right = right.max(b.x2);
            end = i + 1;
        }
        let isolated_base = index == 0 || !characters[index - 1].char_unicode_cow()
            .is_some_and(|text| text.ends_with(char::is_alphanumeric) && !text.ends_with(['Δ', '∆', 'δ']));
        if power_depth == 0 && ((above && below) || (isolated_base && (below || (above && base.link_anchor_id().is_none())))) {
            let indexed_slot = index >= 2 && base.char_unicode_cow().as_deref() == Some(")")
                && matches!(characters[index - 1].char_unicode_cow().as_deref(), Some("." | "·"))
                && characters[index - 2].char_unicode_cow().as_deref() == Some("(");
            let start = if indexed_slot { index - 2 } else { index };
            is_formula[start..end].fill(true);
            corners[index + 1..end].fill(true);
        }
        if above && below {
            // Keep a panel label with its variable when a caption wraps.
            let mut label_end = index;
            while label_end > 0 && characters[label_end - 1].char_unicode_cow().is_some_and(|s| s.trim().is_empty()) {
                label_end -= 1;
            }
            if label_end >= 3 && characters[label_end - 3].char_unicode_cow().as_deref() == Some("(")
                && characters[label_end - 2].char_unicode_cow().is_some_and(|s| s.len() == 1 && s.starts_with(char::is_alphabetic))
                && characters[label_end - 1].char_unicode_cow().as_deref() == Some(")")
                && origin.x - characters[label_end - 1].bounding_box().x2 < em
            {
                is_formula[label_end - 3..index].fill(true);
            }
        }
    }
}

fn standalone_variable(text: &str, term: regex::Match<'_>, distinct_style: bool) -> bool {
    let symbol = term.as_str();
    if (symbol.starts_with(char::is_numeric) && symbol.matches(RELATION_SIGNS).count() >= 2) || symbol.starts_with(['Δ', '∆', 'δ', '{', '∥', '⟨', '[']) || symbol.contains('→')
        || (symbol.starts_with('(') && symbol.ends_with(')'))
        || (symbol.starts_with(char::is_numeric) && symbol.ends_with('D'))
    {
        return true;
    }
    if symbol.starts_with(char::is_alphabetic)
        && (symbol.contains('_') || symbol.ends_with(|glyph| "′″⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉".contains(glyph)))
    {
        return true;
    }
    if symbol.chars().count() != 1
        || !symbol.starts_with(char::is_alphabetic)
    {
        return false;
    }
    let before = &text[..term.start()];
    let after = &text[term.end()..];
    if matches!(symbol, "s" | "d" | "m" | "t")
        && let Some(stem) = before.trim_end().strip_suffix(['‘', '’', '\''])
        && stem.trim_end().ends_with(|glyph: char| glyph.is_ascii_alphabetic())
        && !distinct_style
    {
        return false;
    }
    if matches!(symbol, "a" | "A" | "I") {
        static QUANTITY_NAME: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"(?i)\b(?:current|intensity|amplitude|acceleration|area|matrix|parameter|variable|coefficient|constant|vector|scalar|value)\s+$").unwrap()
        });
        static PREDICATE: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"^(?:\s+(?:is|was|increases|decreases|changes|remains|varies|denotes|represents|equals|exceeds|depends)\b|[,;.]|$)").unwrap()
        });
        return (distinct_style || QUANTITY_NAME.is_match(before)) && PREDICATE.is_match(after);
    }
    if matches!(symbol, "x" | "y" | "z" | "X" | "Y" | "Z") {
        static AXIS: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"^[-‐‑](?:(?:\s+(?:and|or)\s+[x-zX-Z][-‐‑])?(?:axis|axes|directions?|coordinates?))\b").unwrap()
        });
        if AXIS.is_match(after) { return true; }
    }
    let punctuation = |glyph: char| glyph.is_ascii_punctuation() && !"()[]{}+-*/=<>".contains(glyph);
    if before.ends_with(['’', '\'', '(', '（', '-', '‐', '‑', '.'])
        || after.starts_with(['’', '\'', ')', '）', '-', '‐', '‑'])
        || (before.ends_with(punctuation) && after.chars().take_while(|&glyph| punctuation(glyph)).count() >= 2)
    {
        return false;
    }
    if let Some(following) = after.strip_prefix('.') {
        static NAME_PREFIX: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"\b[A-Z](?:[a-z]+,|\.)\s+$").unwrap()
        });
        if following.starts_with(char::is_alphabetic)
            || (symbol.as_bytes()[0].is_ascii_uppercase()
                && (before.is_empty() || NAME_PREFIX.is_match(before)
                    || (!distinct_style && following.trim_start().starts_with(char::is_uppercase))))
        {
            return false;
        }
    }
    static LABEL: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"(?i:\b(?:fig(?:ure)?|table|section|appendix|panel|part|eq(?:uation)?)\.?\s+)$").unwrap()
    });
    !LABEL.is_match(before)
}

fn continues_overlaid_word(characters: &[ParagraphFinderCharacter]) -> bool {
    let [letter, gap, overlap, following @ ..] = characters else { return false };
    let origin = letter.bounding_box();
    let height = origin.y2 - origin.y;
    if !gap.is_synthetic_space() || (overlap.bounding_box().y - origin.y).abs() < 0.8 * height {
        return false;
    }
    following.iter().find(|glyph| !glyph.is_synthetic_space()
        && (glyph.bounding_box().y - origin.y).abs() < 0.05 * height)
        .is_some_and(|glyph| (glyph.bounding_box().x - origin.x2).abs() < 0.05 * height
            && glyph.char_unicode_cow().is_some_and(|text| text.starts_with(char::is_lowercase)))
}

pub(crate) fn above_fraction_bar<C: CharacterLike>(glyph: &C, bar: &BoundingBox) -> bool {
    glyph.char_visual_bbox().unwrap().y >= (bar.y + bar.y2) * 0.5
}

pub(crate) fn radical_range<C: CharacterLike>(characters: &[C], bar: &BoundingBox) -> Option<Range<usize>> {
    if !(0.0..=lh::MAX_MATH_RULE_HEIGHT).contains(&(bar.y2 - bar.y)) || bar.x2 - bar.x < 1.0 {
        return None;
    }
    let start = characters.iter().position(|glyph| {
        glyph.char_unicode_cow().as_deref() == Some("√") && glyph.char_visual_bbox().is_some_and(|ink| {
            let height = ink.y2 - ink.y;
            (ink.x2 - bar.x).abs() <= 0.3 * height && (ink.y2 - bar.y).abs() <= 0.3 * height
        })
    })?;
    let radical = characters[start].char_visual_bbox()?;
    let height = radical.y2 - radical.y;
    let mut end = start + 1;
    for (index, glyph) in characters.iter().enumerate().skip(end) {
        if glyph.char_unicode_cow()?.trim().is_empty() { continue; }
        let bounds = glyph.char_visual_bbox()?;
        let center = (bounds.x + bounds.x2) * 0.5;
        if !(bar.x..=bar.x2).contains(&center)
            || bounds.y2 > bar.y + 0.1 * height || bounds.y2 < radical.y
        {
            break;
        }
        end = index + 1;
    }
    (end > start + 1).then_some(start..end)
}

pub(crate) fn fraction_range<C: CharacterLike>(characters: &[C], bar: &BoundingBox) -> Option<Range<usize>> {
    let axis = (bar.y + bar.y2) * 0.5;
    let mut range = characters.len()..0;
    let mut rows = [(f64::INFINITY, f64::NEG_INFINITY); 2];
    let mut height = 0.0_f64;
    for (index, glyph) in characters.iter().enumerate() {
        let bounds = glyph.char_bounding_box()?;
        if !(bar.x..=bar.x2).contains(&((bounds.x + bounds.x2) * 0.5))
            || glyph.char_unicode_cow()?.trim().is_empty()
        {
            continue;
        }
        let visual = glyph.char_visual_bbox()?;
        let above = above_fraction_bar(glyph, bar);
        if !above && visual.y2 > axis {
            return None;
        }
        height = height.max(bounds.y2 - bounds.y);
        let row = &mut rows[usize::from(above)];
        row.0 = row.0.min(bounds.x);
        row.1 = row.1.max(bounds.x2);
        range.start = range.start.min(index);
        range.end = index + 1;
    }
    let center = (bar.x + bar.x2) * 0.5;
    let width = bar.x2 - bar.x;
    if !(0.0..=lh::MAX_MATH_RULE_HEIGHT).contains(&(bar.y2 - bar.y)) || width < 1.0
        || rows.iter().any(|&(left, right)| left > right || ((left + right) * 0.5 - center).abs() > 0.35 * height)
        || rows.iter().all(|&(left, right)| (right - left - width).abs() > 0.5 * height)
    {
        return None;
    }
    for glyph in &characters[range.clone()] {
        if glyph.char_unicode_cow()?.trim().is_empty() { continue; }
        let bounds = glyph.char_bounding_box()?;
        let visual = glyph.char_visual_bbox()?;
        if bounds.x < bar.x - height * 0.25 || bounds.x2 > bar.x2 + height * 0.25
            || visual.y > axis + 2.0 * height || visual.y2 < axis - 2.0 * height
        {
            return None;
        }
    }
    Some(range)
}

fn protect_inline_math(
    text: &str,
    offsets: &[usize],
    characters: &[ParagraphFinderCharacter],
    scripts: &[bool],
    regions: &[Range<usize>],
    is_formula: &mut [bool],
) {
    let mut baseline = std::borrow::Cow::Borrowed(text);
    let mut attached = scripts.to_vec();
    for (index, attachment) in attached.iter_mut().enumerate() {
        let symbol = &text[offsets[index]..offsets[index + 1]];
        if combining_accent(symbol).is_some() || symbol == "\u{338}" {
            *attachment = true;
            is_formula[index] = true;
        }
        if *attachment {
            let span = offsets[index]..offsets[index + 1];
            baseline.to_mut().replace_range(span.clone(), &" ".repeat(span.len()));
        }
    }
    for region in regions {
        let span = offsets[region.start]..offsets[region.end];
        baseline.to_mut().replace_range(span.clone(), &"0".repeat(span.len()));
        is_formula[region.clone()].fill(true);
    }
    let attached_gap = |start: usize, end: usize, require_script: bool| {
        let start_index = offsets.partition_point(|offset| *offset < start);
        let end_index = offsets.partition_point(|offset| *offset < end);
        (!require_script || attached[start_index..end_index].contains(&true))
            && (start_index..end_index).all(|index| attached[index] || characters[index].is_synthetic_space())
    };
    let mut terms = MATH_TERM.find_iter(&baseline).peekable();
    while let Some(&first) = terms.peek() {
        let mut end = first.start();
        let mut complete = first.start();
        let mut closings = Vec::new();
        let mut needs_operand = true;
        let mut has_operation = false;
        let mut previous = "";
        while let Some(&term) = terms.peek() {
            let gap = &baseline[end..term.start()];
            if !gap.trim().is_empty() {
                break;
            }
            match term.as_str() {
                open @ ("(" | "[") if needs_operand || gap.is_empty()
                    || (previous.starts_with(char::is_alphabetic) && attached_gap(end, term.start(), false))
                    || (term.as_str() == "[" && previous.chars().count() == 1 && previous.starts_with(char::is_alphabetic)
                        && baseline[term.end()..].trim_start().starts_with(char::is_alphabetic)) => {
                    has_operation |= !needs_operand;
                    needs_operand = true;
                    closings.push(if open == "(" { ")" } else { "]" });
                }
                close if !needs_operand && closings.last() == Some(&close) => { closings.pop(); }
                block if block.len() > 1 && block.starts_with('[') && !needs_operand && gap.is_empty() => has_operation = true,
                open @ ("⟨" | "∥" | "|") if needs_operand || attached_gap(end, term.start(), false) => {
                    closings.push(if open == "⟨" { "⟩" } else { open });
                    needs_operand = true;
                    has_operation = true;
                }
                "," | ";" if !closings.is_empty() && !needs_operand => {
                    has_operation |= closings.last() == Some(&"]") || first.as_str().ends_with('(') && first.len() > 1;
                    needs_operand = true;
                }
                "(" | ")" | "[" | "]" | "⟨" | "⟩" | "∥" | "|" | "," | ";" => break,
                separator if separator.starts_with(',') => {
                    if needs_operand { break; }
                    has_operation = true;
                    needs_operand = true;
                }
                word if word.ends_with('(') => {
                    if !needs_operand && !has_operation { break; }
                    has_operation |= FUNCTION_SUFFIX.find(&word[..word.len() - 1]).is_some_and(|name| name.start() == 0);
                    closings.push(")");
                    needs_operand = true;
                }
                ellipsis if ellipsis.starts_with(['.', '…']) => {
                    if !needs_operand || closings.is_empty() { break; }
                    needs_operand = false;
                }
                "√" | "∑" | "∏" | "∫" | "∂" | "∇" if needs_operand => has_operation = true,
                operator if needs_operand && (operator.starts_with("arg") || matches!(operator, "min" | "max")) => has_operation = true,
                function if has_operation && FUNCTION_SUFFIX.is_match(function) => needs_operand = true,
                "+" | "-" | "−" | "±" if needs_operand && end > first.start() => (),
                "-" if !has_operation && gap.is_empty() && (baseline[term.end()..].trim().is_empty()
                    || previous.len() == 2 && previous.bytes().all(|letter| letter.is_ascii_uppercase())) => break,
                operator if operator.starts_with(|glyph| "-+−±×*/∕÷·^=<>≤≥≈≠!∼∈∉⊂⊆←→".contains(glyph)) => {
                    if needs_operand { break; }
                    needs_operand = true;
                    has_operation = true;
                }
                _ if needs_operand => needs_operand = false,
                factor if has_operation && attached_gap(end, term.start(), true)
                    && factor.chars().count() == 1 && factor.starts_with(char::is_alphabetic) => (),
                factor if factor.starts_with(char::is_alphabetic)
                    && regions.iter().any(|range| offsets[range.end] == end) => has_operation = true,
                factor if attached_gap(end, term.start(), false) && (factor.starts_with(['∥', '⟨'])
                    || (matches!(previous, ")" | "⟩" | "∥") && factor.starts_with(char::is_alphabetic)
                        && gap.is_empty())) => has_operation = true,
                power if power.starts_with(|glyph| "⁰¹²³⁴⁵⁶⁷⁸⁹".contains(glyph)) && gap.is_empty() => has_operation = true,
                _ => break,
            }
            end = term.end();
            previous = term.as_str();
            if closings.is_empty() && !needs_operand && has_operation {
                complete = end;
            }
            terms.next();
        }
        if end == first.start() { terms.next(); }
        if has_operation && end > first.end() && baseline[end..].trim().is_empty() {
            complete = end;
        }
        let start = offsets.partition_point(|offset| *offset < first.start());
        if complete == first.start() {
            let end = offsets.partition_point(|offset| *offset < first.end());
            let distinct_style = first.as_str().starts_with(char::is_alphabetic)
                && isolated_variable_style(characters, start, end);
            let differential = distinct_style && first.as_str().starts_with('d') && first.as_str().chars().count() == 2;
            if !(differential || standalone_variable(text, first, distinct_style)) || continues_overlaid_word(&characters[start..]) {
                continue;
            }
            complete = first.end();
        }
        let end = offsets.partition_point(|offset| *offset < complete);
        is_formula[start..end].fill(true);
    }
}

fn isolated_variable_style(characters: &[ParagraphFinderCharacter], start: usize, end: usize) -> bool {
    let style = characters[start].style();
    let visible = |glyph: &&ParagraphFinderCharacter| !glyph.is_synthetic_space()
        && glyph.char_unicode_cow().is_some_and(|value| !value.trim().is_empty());
    characters[start..end].iter().all(|glyph| glyph.style() == style)
        && characters[..start].iter().rev().find(visible).is_some_and(|glyph| glyph.style() != style)
        && characters[end..].iter().find(visible).is_some_and(|glyph| glyph.style() != style)
}

// Both kinds of printed identifier must be one uninterrupted source run.
fn contiguous_identifier_glyphs(glyphs: &[ParagraphFinderCharacter], styles: &StylePool) -> bool {
    let Some(first) = glyphs.first() else { return false; };
    let Some(size) = styles.get(*first.style()).font_size.filter(|size| *size > 0.) else { return false; };
    let ParagraphFinderCharacterPayload::SourceGlyph { scope, .. } = first.payload() else { return false; };
    glyphs.iter().all(|ch| {
        ch.style() == first.style() && ch.link_anchor_id() == first.link_anchor_id()
            && !*ch.vertical() && ch.formula_layout_id().is_none()
            && matches!(ch.payload(), ParagraphFinderCharacterPayload::SourceGlyph { scope: s, .. } if s == scope)
            && (ch.bounding_box().y - first.bounding_box().y).abs() <= 0.05 * size
    }) && glyphs.windows(2).all(|w| (w[1].bounding_box().x - w[0].bounding_box().x2).abs() < 0.12 * size)
}

fn named_identifiers(text: &str) -> impl Iterator<Item = Range<usize>> + '_ {
    static NAME: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\b(?:[A-Z][A-Za-z]+[0-9]+[A-Za-z]+|[1-9][0-9]{0,2}[Dd](?:[A-Z][A-Za-z]*)?)\b").unwrap()
    });
    NAME.find_iter(text).filter_map(|candidate| {
        let word = candidate.as_str();
        if crate::translation::reference::inline_references(word).any(|item| item.label.is_some())
            || crate::translation::ordinary::quantity_pattern().find(word)
                .is_some_and(|quantity| quantity.end() == word.len())
        {
            return None;
        }
        Some(candidate.range())
    })
}

pub fn is_named_identifier(text: &str) -> bool {
    named_identifiers(text).any(|range| range.len() == text.len())
}

// An underscore can join ordinary words. Only independent evidence of an
// identifier warrants replaying the complete run instead of translating it.
fn literal_identifier(left: &str, name: &str, right: &str) -> bool {
    let before = left.trim_end();
    let after = right.trim_start();
    let parts = name.split('_');
    let serial = parts.clone().count() >= 3 && parts.skip(1).all(|p| p.bytes().all(|b| b.is_ascii_digit()));
    let attached = left.ends_with(['/', '\\', '@']) || right.starts_with(['/', '\\', '@', '('])
        || right.strip_prefix('.').is_some_and(|s| s.starts_with(char::is_alphanumeric))
        || (before.ends_with('`') && after.starts_with('`'));
    attached || name.starts_with("--") || name.starts_with("\u{ad}\u{ad}") || name.contains('.')
        || after.starts_with(['=', '≔']) || after.starts_with(":=")
        || serial
}

// Decide simple prose relations on the paragraph text. The byte ranges are
// projected back onto the original lines before classifying any glyphs.
#[derive(Debug)]
struct RelationSpan {
    span: Range<usize>,
    label: Range<usize>,
    value: Option<Range<usize>>,
    alias: Option<Range<usize>>,
    scalar_equality: bool,
    literal: bool,
    boxed: bool,
}

// Parentheses can contain ordinary prose. Only treat a subsequent field as
// part of a tuple when the group itself starts with a relation.
fn in_expression_group(before: &str) -> bool {
    let opening = ['(', '[', '{', '⟨'];
    if before.ends_with(opening) { return true; }
    if !before.ends_with([',', ';']) { return false; }
    let Some((_, prefix)) = before.rsplit_once(opening) else { return false; };
    !prefix.contains([')', ']', '}', '⟩'])
        && LABELED_VALUE.find(prefix.trim_start()).is_some_and(|m| m.start() == 0)
}

fn relation_spans(text: &str) -> impl Iterator<Item = RelationSpan> + '_ {
    LABELED_VALUE.captures_iter(text).filter_map(|field| {
        let whole = field.get(0)?;
        let before = text[..whole.start()].trim_end();
        let right = &text[whole.end()..];
        let after = right.trim_start();
        let operator = |ch: char| "=<>≤≥≈≠+−±×*/∕÷·^-∈∉∑∏∫√∆".contains(ch);
        let label = field.name("label")?;
        let alias = field.name("alias").map(|a| a.range());
        let equality = field.name("op")?.as_str() == "=";
        let measured = field.name("unit").is_some();
        let measured_variable = equality && measured && label.as_str().chars().count() == 1;
        let parenthesized_measurement = measured_variable && before.strip_suffix('(')
            .is_some_and(|prefix| !prefix.ends_with(char::is_alphanumeric));
        let value = field.name("value").map(|quantity| {
            let start = match (&alias, equality && measured) {
                (Some(symbol), true) => symbol.start,
                (None, true) if measured_variable => label.start(),
                _ => quantity.start(),
            };
            start..quantity.end()
        });
        // An equality between symbolic operands can be an identity. A function,
        // subscript, arithmetic expression or chain belongs to the math scanner.
        if !label.as_str().is_ascii() && !(equality && measured)
            || value.is_none() && (equality || right.starts_with('('))
            || before.ends_with(operator) || after.starts_with(operator)
            || in_expression_group(before) && !parenthesized_measurement
            || before.ends_with([':', '|']) || after.starts_with(['}', ']'])
            || SERIES_SEPARATOR.find(after).is_some_and(|m| m.start() == 0)
            || right.starts_with(|ch: char| ch.is_alphanumeric() || ch == '_')
        { return None; }
        let quoted = [('"', '"'), ('\'', '\''), ('“', '”'), ('‘', '’'), ('`', '`')]
            .iter().any(|&(l, r)| before.ends_with(l) && after.starts_with(r));
        let stop = ['.', '!', '?', '。', '！', '？'];
        let left = before.rsplit(stop).next().unwrap_or_default();
        let right = after.split(stop).next().unwrap_or_default();
        let standalone = !measured && alias.is_none() && !left.chars().chain(right.chars()).any(char::is_alphabetic);
        Some(RelationSpan {
            span: whole.range(), label: label.range(), value, alias, scalar_equality: equality,
            literal: quoted || standalone, boxed: false,
        })
    })
}

#[cfg(test)]
fn extend_inline_protection(
    characters: &[ParagraphFinderCharacter], is_formula: &mut [bool], is_corner_mark: &[bool],
    styles: &StylePool, bibliography: bool, list_start: bool, regions: &[Range<usize>],
    reasons: &mut [Vec<FormulaProtectionReason>],
) {
    let text = formula_text(characters).unwrap();
    let fields = relation_spans(&text).collect::<Vec<_>>();
    let marker = if list_start {
        super::paragraph_finder::list_marker_range(&text).map(|range| (range, FormulaProtectionReason::ListMarker))
    } else { None };
    classify_inline_runs(characters, is_formula, is_corner_mark, styles, bibliography, marker, regions, reasons, &fields);
}

fn classify_inline_runs(
    characters: &[ParagraphFinderCharacter],
    is_formula: &mut [bool],
    is_corner_mark: &[bool],
    styles: &StylePool,
    bibliography: bool,
    prefix: Option<(Range<usize>, FormulaProtectionReason)>,
    regions: &[Range<usize>],
    reasons: &mut [Vec<FormulaProtectionReason>],
    fields: &[RelationSpan],
) {
    let mut text = String::new();
    let mut offsets = Vec::with_capacity(characters.len() + 1);
    for character in characters {
        offsets.push(text.len());
        text.push_str(character.char_unicode_cow().as_deref().unwrap_or_default());
    }
    offsets.push(text.len());
    // File, option and assignment syntax can identify a literal code span.
    // Surrounding prose alone does not make a printed name a formula.
    if text.contains('_') && !bibliography {
        static IDENTIFIER: LazyLock<regex::Regex> = LazyLock::new(|| {
            // Match the printed option prefix and file suffixes before checking
            // the geometry of the entire run. A sentence-final dot stays prose.
            regex::Regex::new(r"(?:--|\x{ad}\x{ad})?\b[A-Za-z][A-Za-z0-9]*(?:_+[A-Za-z0-9]+)+\b(?:\.[A-Za-z][A-Za-z0-9]*\b)*").unwrap()
        });
        for name in IDENTIFIER.find_iter(&text) {
            let start = offsets.partition_point(|offset| *offset < name.start());
            let end = offsets.partition_point(|offset| *offset < name.end());
            if offsets[start] != name.start() || offsets[end] != name.end()
                || is_corner_mark[start..end].contains(&true) || end - start != name.as_str().chars().count()
            { continue; }
            if !contiguous_identifier_glyphs(&characters[start..end], styles)
                || !literal_identifier(&text[..name.start()], name.as_str(), &text[name.end()..])
            { continue; }
            is_formula[start..end].fill(true);
            static ASSIGNMENT: LazyLock<regex::Regex> = LazyLock::new(|| {
                regex::Regex::new(r"^\s*(?:=|:=|≔)\s*[+−-]?\d+(?:\.\d+)?(?:[eE][+−-]?\d+)?\b").unwrap()
            });
            if let Some(value) = ASSIGNMENT.find(&text[name.end()..]) {
                let stop = offsets.partition_point(|o| *o < name.end() + value.end());
                if offsets[stop] == name.end() + value.end() && !is_corner_mark[end..stop].contains(&true) {
                    is_formula[end..stop].fill(true);
                }
            }
        }
    }
    // Multi-level theorem numbers are a single reference. The last period
    // separates the heading from the statement and stays in the source text.
    if !bibliography && text.contains('.') {
        static NUMBERED_STATEMENT: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"(?i)^\s*(?:corollary|theorem|lemma|proposition|definition)\s+([0-9]+(?:\.[0-9]+){2,})\b").unwrap()
        });
        if let Some(number) = NUMBERED_STATEMENT.captures(&text).and_then(|c| c.get(1)) {
            let start = offsets.partition_point(|offset| *offset < number.start());
            let end = offsets.partition_point(|offset| *offset < number.end());
            if offsets[start] == number.start() && offsets[end] == number.end()
                && !is_corner_mark[start..end].contains(&true) {
                is_formula[start..end].fill(true);
            }
        }
    }
    for range in named_identifiers(&text) {
        if text.as_bytes()[range.start].is_ascii_digit() {
            if !bibliography { continue; }
        } else {
            let title_name = bibliography && text[range.end..].trim_start().starts_with([':', '：']);
            let has_capitals = text[range.start + 1..range.end].bytes().any(|letter| letter.is_ascii_uppercase());
            if !title_name && !has_capitals { continue; }
        }
        let start = offsets.partition_point(|offset| *offset < range.start);
        let end = offsets.partition_point(|offset| *offset < range.end);
        if !is_corner_mark[start..end].contains(&true) {
            is_formula[start..end].fill(true);
        }
    }
    if bibliography {
        // Protect the whole URL before font changes and numeric formula markers
        // can split its path. Other metadata is handled across joined fragments.
        for item in crate::translation::reference::inline_references(&text) {
            if item.label.is_none() && !text[item.identifier.clone()].starts_with('[') {
                let start = offsets.partition_point(|offset| *offset < item.identifier.start);
                let end = offsets.partition_point(|offset| *offset < item.identifier.end);
                is_formula[start..end].fill(true);
            }
        }
        return;
    }
    if let Some((marker, reason)) = prefix {
        let start = offsets.partition_point(|offset| *offset < marker.start);
        let end = offsets.partition_point(|offset| *offset < marker.end);
        is_formula[start..end].fill(true);
        for glyph in &mut reasons[start..end] { glyph.push(reason); }
    }
    if text.contains("0. ") {
        static SPACED_DECIMAL: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"(?i:\b(?:exceed(?:s|ed|ing)?|above|below|(?:greater|less|higher|lower|more) than|at (?:least|most)) +)(0\. [0-9]{2,3})(?:[.,;:!?)]|$)").unwrap()
        });
        for captures in SPACED_DECIMAL.captures_iter(&text) {
            let decimal = captures.get(1).unwrap();
            let start = offsets.partition_point(|offset| *offset < decimal.start());
            let end = offsets.partition_point(|offset| *offset < decimal.end());
            let digits = &characters[start..end];
            if digits.len() != decimal.len() { continue; }
            let zero = &digits[0];
            let Some(size) = styles.get(*zero.style()).font_size else { continue };
            let space = digits[2].bounding_box();
            if space.x2 - space.x >= 0.5 * size || digits.iter().any(|glyph| {
                glyph.style() != zero.style() || glyph.link_anchor_id().is_some_and(|id| id > 0)
                    || (glyph.bounding_box().y - zero.bounding_box().y).abs() > 0.05 * size
            }) { continue; }
            is_formula[start..end].fill(true);
            for glyph in &mut reasons[start..end] { glyph.push(FormulaProtectionReason::SpacedDecimal); }
        }
    }
    let mut math_text = std::borrow::Cow::Borrowed(text.as_str());
    let boundary = |at| offsets.partition_point(|offset| *offset < at);
    for field in fields {
        let span = boundary(field.span.start)..boundary(field.span.end);
        let protected = |i: usize| field.value.as_ref().is_some_and(|v| v.contains(&offsets[i]))
            || field.alias.as_ref().is_some_and(|a| a.contains(&offsets[i]));
        if offsets[span.start] != field.span.start || offsets[span.end] != field.span.end
            || continues_overlaid_word(&characters[span.start..])
            || regions.iter().any(|r| r.start < span.end && span.start < r.end)
            || span.clone().any(|i| {
                is_corner_mark[i] || characters[i].link_anchor_id().is_some_and(|id| id > 0)
                    || reasons[i].iter().any(|r| !matches!(r, FormulaProtectionReason::LayoutBox)
                        && !(protected(i) && *r == FormulaProtectionReason::FormulaFont))
            })
        { continue; }
        // A font switch around a variable does not make the sign or unit of
        // a prose measurement part of the number, even across a line break.
        let styled = !field.scalar_equality && field.label.len() == 1 && isolated_variable_style(characters,
            boundary(field.label.start), boundary(field.label.end));
        for i in span {
            // An explicit layout region is authoritative, even for just one
            // operand or sign. Do not infer the rest of a partially boxed run.
            is_formula[i] = if field.boxed { has_formula_layout(&characters[i]) } else {
                field.literal || styled || protected(i)
            };
            if !is_formula[i] { reasons[i].clear(); }
        }
        math_text.to_mut().replace_range(field.span.clone(), &"#".repeat(field.span.len()));
    }
    // A unary sign attached to a measured quantity starts that quantity.
    // Exclude the preceding prose from the arithmetic scan (a ± b is binary).
    if math_text.contains('±') {
        static SIGNED_UNIT: LazyLock<regex::Regex> = LazyLock::new(|| {
            let unit = crate::translation::ordinary::measurement_unit_pattern();
            regex::Regex::new(&format!(r"±\s*\d+(?:\.\d+)?\s*(?:{unit}|◦[CF])")).unwrap()
        });
        for quantity in SIGNED_UNIT.find_iter(&text) {
            let left = &text[..quantity.start()];
            if (!left.trim().is_empty() && (!left.ends_with(char::is_whitespace) || !left.trim_end().ends_with(char::is_alphabetic)))
                || math_text[quantity.range()].contains('#') { continue; }
            let span = boundary(quantity.start())..boundary(quantity.end());
            if characters[span.clone()].iter().any(has_formula_layout) { continue; }
            is_formula[span].fill(true);
            math_text.to_mut().replace_range(quantity.range(), &"#".repeat(quantity.len()));
        }
    }
    for reference in crate::translation::reference::inline_references(&text) {
        let mut range = reference.identifier;
        // A physical line can start with a body reference as well as a caption.
        // Keep the printed label grammar, but do not freeze its separator in <f>.
        if reference.label.as_ref().is_some_and(|r| {
            let label = text[r.clone()].trim_end_matches('.').to_ascii_lowercase();
            matches!(label.as_str(), "fig" | "figs" | "figure" | "figures" | "table" | "tables")
        }) && text[range.clone()].ends_with('.') {
            range.end -= 1;
        }
        let start = offsets.partition_point(|offset| *offset < range.start);
        let end = offsets.partition_point(|offset| *offset < range.end);
        is_formula[start..end].fill(true);
        if text[range.clone()].starts_with('[')
            && characters[start..end].iter().any(|glyph| glyph.link_anchor_id().is_some_and(|anchor| anchor > 0))
        {
            math_text.to_mut().replace_range(range.clone(), &"#".repeat(range.len()));
            for glyph in &mut reasons[start..end] { glyph.push(FormulaProtectionReason::LinkedCitation); }
        }
    }
    protect_inline_math(&math_text, &offsets, characters, is_corner_mark, regions, is_formula);
    // A named method followed by its orders is not a function application.
    // Preserve the parenthesized tuple and leave both surnames in the prose.
    if text.contains(['–', '‐', '-']) && text.contains('(') {
        static METHOD: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"\b[A-Z][a-z]{2,}[–‐-]([A-Z][a-z]{2,})(\(\s*\d+(?:\s*,\s*\d+)+\s*\))").unwrap()
        });
        for m in METHOD.captures_iter(&text) {
            let word = m.get(1).unwrap();
            let start = offsets.partition_point(|o| *o < word.start());
            let end = offsets.partition_point(|o| *o < word.end());
            if offsets[start] == word.start() && offsets[end] == word.end()
                && reasons[start..end].iter().all(Vec::is_empty) && !is_corner_mark[start..end].contains(&true)
                && !regions.iter().any(|r| r.start < end && start < r.end) {
                is_formula[start..end].fill(false);
                let stop = offsets.partition_point(|o| *o < m.get(2).unwrap().end());
                is_formula[end..stop].fill(true);
            }
        }
    }
    static SUBSCRIPT_FORMULA: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\b(?:[A-Z][a-z]?)+[₀-₉0-9]+(?:[A-Z][a-z]?[₀-₉0-9]*)*").unwrap()
    });
    let mut previous_compound_end = None;
    for compound in SUBSCRIPT_FORMULA.find_iter(&text) {
        if text[compound.end()..].starts_with(char::is_alphanumeric) { continue; }
        let start = offsets.partition_point(|offset| *offset < compound.start());
        let end = offsets.partition_point(|offset| *offset < compound.end());
        let lowered = (start..end).filter(|&index| text.as_bytes()[offsets[index]].is_ascii_digit()).all(|index| {
            let base = &characters[index - 1];
            is_corner_mark[index] && (is_corner_mark[index - 1]
                || base.bounding_box().y - characters[index].bounding_box().y > 0.08 * styles.get(*base.style()).font_size.unwrap())
        });
        if !lowered { continue; }
        if let Some(previous) = previous_compound_end && &text[offsets[previous]..compound.start()] == "/" {
            is_formula[previous..start].fill(true);
        }
        is_formula[start..end].fill(true);
        previous_compound_end = Some(end);
    }
    // A raised sign can modify a dotted abbreviation. The period belongs to
    // the base, while punctuation after the sign stays outside the formula.
    if text.contains('.') && text.contains(['+', '-', '−']) {
        static SIGNED_ABBREVIATION: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"\b(?:[A-Z][a-z]|[A-Z]{2,4})\.[+−-]").unwrap()
        });
        for token in SIGNED_ABBREVIATION.find_iter(&text) {
            let start = offsets.partition_point(|o| *o < token.start());
            let end = offsets.partition_point(|o| *o < token.end());
            if offsets[start] != token.start() || offsets[end] != token.end()
                || end - start != token.as_str().chars().count()
                || text[token.end()..].starts_with(char::is_alphanumeric)
                || !is_corner_mark[end - 1] || is_corner_mark[start..end - 1].contains(&true)
            { continue; }
            let glyphs = &characters[start..end];
            let base = &glyphs[0];
            let Some(size) = styles.get(*base.style()).font_size.filter(|size| *size > 0.) else { continue; };
            if characters[end - 1].bounding_box().y - base.bounding_box().y > 0.08 * size
                && glyphs.iter().all(|g| !*g.vertical() && !g.link_anchor_id().is_some_and(|id| id > 0))
                && glyphs[..glyphs.len() - 1].iter().all(|g| g.style() == base.style()
                    && (g.bounding_box().y - base.bounding_box().y).abs() <= 0.05 * size)
                && glyphs.windows(2).all(|w| (w[1].bounding_box().x - w[0].bounding_box().x2).abs() < 0.12 * size)
            {
                is_formula[start..end].fill(true);
            }
        }
    }
    // A mathematical arrow followed by a tuple of indexed variables has a
    // stable scope. Include its delimiters only when every member has a script.
    static INDEXED_TUPLE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"[→↦]\s*(\(\s*(?:[A-Za-z]{1,3}[0-9₀-₉]+\s*,\s*)+[A-Za-z]{1,3}[0-9₀-₉]+\s*\))").unwrap()
    });
    for captures in INDEXED_TUPLE.captures_iter(&text) {
        let tuple = captures.get(1).unwrap();
        let start = offsets.partition_point(|o| *o < tuple.start());
        let end = offsets.partition_point(|o| *o < tuple.end());
        if offsets[start] == tuple.start() && offsets[end] == tuple.end()
            && (start..end).all(|i| {
                let value = &text[offsets[i]..offsets[i + 1]];
                !value.starts_with(|c: char| c.is_ascii_digit()) || is_corner_mark[i] && is_formula[i]
            })
        {
            is_formula[start..end].fill(true);
        }
    }
    let mut measurement_text = std::borrow::Cow::Borrowed(math_text.as_ref());
    for (index, &script) in is_corner_mark.iter().enumerate().skip(1) {
        if script && text[offsets[index]..offsets[index + 1]].starts_with(|digit: char| digit.is_ascii_digit())
            && text[..offsets[index]].ends_with(char::is_alphabetic)
            && characters[index].bounding_box().y > characters[index - 1].bounding_box().y
        {
            measurement_text.to_mut().replace_range(offsets[index]..offsets[index + 1], &" ".repeat(offsets[index + 1] - offsets[index]));
        }
    }
    let quantities = INLINE_PROTECTED_RUN.find_iter(&measurement_text).map(|matched| matched.range());
    let name = crate::translation::author_names::biography_name(&text);
    for run in quantities.chain(name) {
        let start = offsets.partition_point(|offset| *offset < run.start);
        let end = offsets.partition_point(|offset| *offset < run.end);
        // A bare number between two letters of the same printed word is not
        // a quantity. Never undo math, links, scripts or a measured unit.
        if start > 0 && end < characters.len() && offsets[start] == run.start && offsets[end] == run.end
            && text[run.clone()].bytes().all(|b| b.is_ascii_digit())
            && text[..run.start].ends_with(|c: char| c.is_ascii_alphabetic())
            && text[run.end..].starts_with(|c: char| c.is_ascii_alphabetic())
            && !is_corner_mark[start..end].contains(&true)
            && !is_formula[start - 1] && !is_formula[end] && reasons[start..end].iter().all(Vec::is_empty)
            && !regions.iter().any(|r| r.start < end && start < r.end)
            && characters[start].link_anchor_id().is_none_or(|id| id == 0)
            && contiguous_identifier_glyphs(&characters[start - 1..=end], styles)
        {
            is_formula[start..end].fill(false);
            continue;
        }
        is_formula[start..end].fill(true);
    }
    let alphanumeric = |index: usize| {
        characters[index]
            .char_unicode_cow()
            .as_deref()
            .is_some_and(|value| value.ends_with(char::is_alphanumeric))
    };
    for index in 1..characters.len() {
        let base = &characters[index - 1];
        let single_letter = base.char_unicode_cow().as_deref().is_some_and(|value| {
            let mut chars = value.chars();
            chars.next().is_some_and(char::is_alphabetic) && chars.next().is_none()
        });
        if !is_corner_mark[index] || is_corner_mark[index - 1] || !single_letter
            || reasons[index].contains(&FormulaProtectionReason::LinkedCitation)
        {
            continue;
        }
        if index >= 2 && alphanumeric(index - 2) && !is_formula[index - 2] {
            // Some PDFs omit the space before an italic variable. A real
            // inter-word gap plus a distinct base and lowered script separate
            // it from the last letter of the preceding prose word.
            let prev = &characters[index - 2];
            let size = styles.get(*base.style()).font_size.unwrap_or(0.);
            if size <= 0. || prev.style() == base.style()
                || base.bounding_box().x - prev.bounding_box().x2 < 0.2 * size
                || base.bounding_box().y - characters[index].bounding_box().y < 0.08 * size
                || (characters[index].bounding_box().x - base.bounding_box().x2).abs() > 0.2 * size {
                continue;
            }
        }
        is_formula[index - 1] = true;
    }
    // A list can switch to a math font for its conjunction as well as its
    // numbers. A glued conjunction is still prose, even with no encoded space.
    if text.contains(',') && (text.contains("and") || text.contains("or")) {
        static JOIN: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"\d\s*,\s*(and|or)\s*[+−-]?\d").unwrap()
        });
        for m in JOIN.captures_iter(&text) {
            let word = m.get(1).unwrap();
            let start = offsets.partition_point(|o| *o < word.start());
            let end = offsets.partition_point(|o| *o < word.end());
            if offsets[start] == word.start() && offsets[end] == word.end()
                && !is_corner_mark[start..end].contains(&true)
                && !regions.iter().any(|r| r.start < end && start < r.end)
                && reasons[start..end].iter().flatten().all(|r| *r == FormulaProtectionReason::FormulaFont) {
                is_formula[start..end].fill(false);
                for r in &mut reasons[start..end] { r.clear(); }
            }
        }
    }
}

fn classify_characters_in_composition(
    config: &StylesAndFormulasConfig,
    characters: &[ParagraphFinderCharacter],
    styles: &StylePool,
    formula_font_ids: &BTreeSet<String>,
    first_is_bullet_so_far: bool,
    bibliography: bool,
    prefix: Option<(Range<usize>, FormulaProtectionReason)>,
    regions: &[Range<usize>],
    fields: &[RelationSpan],
) -> Result<(Vec<(bool, bool, Vec<FormulaProtectionReason>)>, bool), StageError> {
    if characters.is_empty() {
        return Ok((Vec::new(), first_is_bullet_so_far));
    }
    let mut first_is_bullet = first_is_bullet_so_far;
    let mut in_formula_state = false;
    let mut in_corner_mark_state = false;
    let mut is_formula_tags = Vec::with_capacity(characters.len());
    let mut corner_mark_flags = Vec::with_capacity(characters.len());
    let mut char_reasons = Vec::with_capacity(characters.len());

    for (index, character) in characters.iter().enumerate() {
        let is_start_of_segment = index == 0
            || is_formula_tags
                .last()
                .is_some_and(|tag| *tag != in_formula_state);
        if !first_is_bullet && is_start_of_segment && is_bullet_point(character) {
            first_is_bullet = true;
        }
        let unicode_owned = char_unicode_for_formula(character);
        let unicode = unicode_owned.as_deref().unwrap_or_default();
        let layout_formula = has_formula_layout(character);
        let mut character_formula = layout_formula;
        if !character_formula {
            let hit = config
                .character_pattern_hits
                .as_ref()
                .and_then(|m| m.get(unicode).copied());
            let mapped = fh::start_char_with_matcher(
                unicode,
                &config.font_mapper,
                hit,
                config.formula_matcher.as_deref(),
            )?;
            character_formula = mapped || in_formula_state && unicode.starts_with(',');
        }
        let visual = need(character.char_visual_bbox(), "visual_bbox.box")?;
        let actual = *character.bounding_box();
        let style = styles.get(*character.style());
        let font_formula = style
            .font_key
            .as_ref()
            .is_some_and(|id| formula_font_ids.contains(id));
        let vertical_formula = *character.vertical();
        // Connector and dash punctuation can be drawn entirely below the
        // baseline. A vertical ink offset alone says nothing about math.
        static CONNECTOR: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"^[\p{Pc}\p{Pd}]$").unwrap()
        });
        let bbox_mismatch = actual.x > visual.x2 || actual.x2 < visual.x
            || ((actual.y > visual.y2 || actual.y2 < visual.y) && !CONNECTOR.is_match(unicode));
        let mut is_formula = character_formula
            || font_formula
            || vertical_formula
            || (unicode_owned.is_none() && in_formula_state)
            || bbox_mismatch;

        let previous = index.checked_sub(1).map(|idx| &characters[idx]);
        let next = characters.get(index + 1);
        if !bibliography && combining_accent(unicode).is_some() && previous.is_some_and(|base| accent_above_letter(character, base)) {
            is_formula_tags[index - 1] = true;
            is_formula = true;
        }
        let is_space = character
            .char_unicode_cow()
            .as_deref()
            .is_some_and(|value| !value.is_empty() && value.chars().all(char::is_whitespace));
        let previous_is_space = previous
            .and_then(|c| c.char_unicode_cow())
            .as_deref()
            .is_some_and(|value| !value.is_empty() && value.chars().all(char::is_whitespace));
        let current_size = style.font_size.unwrap_or(f64::NAN);
        let previous_size = previous
            .and_then(|c| styles.get(*c.style()).font_size)
            .unwrap_or(f64::NAN);
        let next_size = next
            .and_then(|c| styles.get(*c.style()).font_size)
            .unwrap_or(f64::NAN);
        let is_corner_mark = (previous.is_some()
            && !(index == 1 && lh::drop_cap_pair(&characters[0], character))
            && !is_space
            && !previous_is_space
            && !first_is_bullet
            && current_size < previous_size * 0.79
            && !in_corner_mark_state)
            || (previous.is_some()
                && !is_space
                && !previous_is_space
                && !first_is_bullet
                && current_size < previous_size * 1.1
                && in_corner_mark_state)
            || (previous.is_none()
                && next.is_some()
                && !is_space
                && !previous_is_space
                && !first_is_bullet
                && current_size < next_size * 0.79
                && !in_corner_mark_state);
        is_formula |= is_corner_mark;
        if character.char_unicode_cow().as_deref() == Some(" ") {
            is_formula = in_formula_state;
        }
        if is_formula != in_formula_state {
            in_formula_state = is_formula;
        }
        in_corner_mark_state = is_corner_mark;
        let mut reasons = Vec::new();
        if is_formula {
            if layout_formula {
                push_unique_reason(&mut reasons, FormulaProtectionReason::LayoutBox);
            }
            if font_formula {
                push_unique_reason(&mut reasons, FormulaProtectionReason::FormulaFont);
            }
            if vertical_formula {
                push_unique_reason(&mut reasons, FormulaProtectionReason::VerticalText);
            }
            if bbox_mismatch {
                push_unique_reason(&mut reasons, FormulaProtectionReason::BboxMismatch);
            }
            if is_corner_mark {
                push_unique_reason(&mut reasons, FormulaProtectionReason::CornerMark);
                if character.link_anchor_id().is_some_and(|anchor| anchor > 0) && unicode.starts_with(|digit: char| digit.is_ascii_digit()) {
                    push_unique_reason(&mut reasons, FormulaProtectionReason::LinkedCitation);
                }
            }
        }
        is_formula_tags.push(is_formula);
        corner_mark_flags.push(is_corner_mark);
        char_reasons.push(reasons);
    }

    // Bibliography fields are protected across fragments after joining. Turning
    // page numbers into formulas here would hide them from the metadata parser.
    if !bibliography {
        protect_stacked_scripts(characters, &mut is_formula_tags, &mut corner_mark_flags, styles);
    }
    classify_inline_runs(characters, &mut is_formula_tags, &corner_mark_flags, styles,
        bibliography, prefix, regions, &mut char_reasons, fields);

    Ok((
        is_formula_tags
            .into_iter()
            .zip(corner_mark_flags)
            .zip(char_reasons)
            .map(|((a, b), r)| (a, b, r))
            .collect(),
        first_is_bullet,
    ))
}

/// Flat horizontal rules (fraction bars, radical vinculums) can have a zero
/// or near-zero height bounding box, causing area-based IoU to return 0.0.
/// Claim them by horizontal overlap, formula width guard, and vertical proximity.
fn flat_curve_formula_score(curve_box: &BoundingBox, formula_box: &BoundingBox) -> Option<f64> {
    let height = curve_box.y2 - curve_box.y;
    let width = curve_box.x2 - curve_box.x;
    let formula_width = formula_box.x2 - formula_box.x;
    if !(0.0..=2.0).contains(&height)
        || width < 1.0
        || width <= height * 2.0
        || formula_width <= 0.0
    {
        return None;
    }
    // `overlap / width >= 0.85` bounds `width <= formula_width / 0.85`.
    let overlap = (curve_box.x2.min(formula_box.x2) - curve_box.x.max(formula_box.x)).max(0.0);
    let ratio = overlap / width;
    if ratio < 0.85 {
        return None;
    }
    let middle = (curve_box.y + curve_box.y2) / 2.0;
    let tolerance = 4.0;
    if middle < formula_box.y - tolerance || middle > formula_box.y2 + tolerance {
        return None;
    }
    let distance = if middle < formula_box.y {
        formula_box.y - middle
    } else if middle > formula_box.y2 {
        middle - formula_box.y2
    } else {
        0.0
    };
    let coverage = overlap / formula_width;
    Some(ratio + 0.1 * coverage - 0.02 * distance)
}

fn is_x_axis_contained(first: &BoundingBox, second: &BoundingBox) -> bool {
    (first.x >= second.x && first.x2 <= second.x2) || (second.x >= first.x && second.x2 <= first.x2)
}

fn has_y_intersection(first: &BoundingBox, second: &BoundingBox) -> bool {
    !(first.y2 < second.y - 1.0 || second.y2 < first.y - 1.0)
}

fn is_x_axis_adjacent(first: &BoundingBox, second: &BoundingBox, tolerance: f64) -> bool {
    let intersection = !(first.x2 < second.x || second.x2 < first.x);
    intersection
        || (first.x2 - second.x).abs() <= tolerance
        || (second.x2 - first.x).abs() <= tolerance
}

fn calculate_y_iou(first: &BoundingBox, second: &BoundingBox) -> f64 {
    let intersection = (first.y2.min(second.y2) - first.y.max(second.y)).max(0.0);
    let union = (first.y2 - first.y) + (second.y2 - second.y) - intersection;
    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

#[derive(Clone)]
struct LocalFormula {
    bounding_box: BoundingBox,
    characters: Vec<ParagraphFinderCharacter>,
    curves: Vec<ParagraphFinderCurve>,
    forms: Vec<ParagraphFinderFormInstance>,
    x_offset: f64,
    y_offset: f64,
    x_advance: f64,
    line_id: Option<i64>,
    continues_graphic: bool,
    is_corner_mark: bool,
    protection_reasons: Vec<FormulaProtectionReason>,
}

#[derive(Clone)]
enum LocalComposition {
    Line {
        bounding_box: BoundingBox,
        characters: Vec<ParagraphFinderCharacter>,
    },
    Formula(LocalFormula),
}

struct LocalParagraph {
    source: ParagraphFinderParagraph,
    has_debug_id: bool,
    compositions: Vec<LocalComposition>,
}

fn make_local_comp(
    cs: Vec<ParagraphFinderCharacter>,
    formula: bool,
    line_id: Option<i64>,
    is_corner_mark: bool,
    protection_reasons: Vec<FormulaProtectionReason>,
) -> Result<LocalComposition, StageError> {
    if formula {
        let bounding_box = fh::compute_formula_bounding_box(&cs).map_err(failed)?;
        Ok(LocalComposition::Formula(LocalFormula {
            bounding_box,
            characters: cs,
            curves: Vec::new(),
            forms: Vec::new(),
            x_offset: 0.0,
            y_offset: 0.0,
            x_advance: 0.0,
            line_id,
            continues_graphic: false,
            is_corner_mark,
            protection_reasons,
        }))
    } else {
        let boxes = cs
            .iter()
            .map(|c| need(c.char_visual_bbox(), "character.visual_bbox"))
            .collect::<Result<Vec<_>, _>>()?;
        let bounding_box = union_boxes(&boxes)?;
        Ok(LocalComposition::Line {
            bounding_box,
            characters: cs,
        })
    }
}

fn update_local_formula(f: &mut LocalFormula) -> Result<(), StageError> {
    if f.characters.is_empty() && (!f.forms.is_empty() || !f.curves.is_empty()) {
        return Ok(());
    }
    f.bounding_box = fh::compute_formula_bounding_box(&f.characters).map_err(failed)?;
    for form in &f.forms {
        f.bounding_box = union_boxes(&[f.bounding_box, *form.bounding_box()])?;
    }
    Ok(())
}

fn formula_text(cs: &[ParagraphFinderCharacter]) -> Result<String, StageError> {
    let mut out = String::new();
    for (i, c) in cs.iter().enumerate() {
        let s = c.char_unicode_cow().ok_or_else(|| {
            StageError::failed(format!(
                "sequence item {i}: expected str instance, NoneType found"
            ))
        })?;
        out.push_str(&s);
    }
    Ok(out)
}

fn formula_layout(cs: &[ParagraphFinderCharacter]) -> bool {
    cs.iter().all(has_formula_layout)
}

fn open_delimiters(text: &str) -> usize {
    text.matches(['(', '[', '{', '⟨']).count().saturating_sub(text.matches([')', ']', '}', '⟩']).count())
}

fn wrapped_arguments(upper: &LocalFormula, characters: &[ParagraphFinderCharacter], line: usize) -> Result<Option<Range<usize>>, StageError> {
    let mut depth = open_delimiters(&formula_text(&upper.characters)?);
    if depth == 0 { return Ok(None); }
    let tail = formula_text(characters)?;
    let mut offset = 0;
    for term in MATH_TERM.find_iter(&tail) {
        if !tail[offset..term.start()].trim().is_empty() { break; }
        offset = term.end();
        if term.as_str().ends_with(['(', '[', '⟨']) { depth += 1; }
        if !matches!(term.as_str(), ")" | "]" | "⟩") { continue; }
        depth -= 1;
        if depth != 0 { continue; }
        let mut covered = 0;
        let end = characters.iter().take_while(|glyph| {
            covered += glyph.char_unicode_cow().unwrap().len();
            covered <= offset
        }).count();
        let LocalComposition::Formula(lower) = make_local_comp(characters[..end].to_vec(), true, Some(line as i64), false, vec![])?
            else { unreachable!() };
        return Ok(continues_inline_formula(upper, &lower)?.then_some(0..end));
    }
    Ok(None)
}

fn continues_inline_formula(upper: &LocalFormula, lower: &LocalFormula) -> Result<bool, StageError> {
    if upper.characters.is_empty() || lower.characters.is_empty()
        || !matches!((upper.line_id, lower.line_id), (Some(first), Some(second)) if second == first + 1)
        || separate_token(&upper.protection_reasons).is_some()
        || separate_token(&lower.protection_reasons).is_some()
        || linked_numeric_reference(&lower.characters)
    {
        return Ok(false);
    }
    let head = formula_text(&upper.characters)?;
    let tail = formula_text(&lower.characters)?;
    let head = head.trim_end();
    let tail = tail.trim_start();
    let unfinished = head.ends_with(|symbol| "=<>≤≥≈≠∼∈∉⊂⊆←→+−±×*/∕÷·^".contains(symbol))
        || open_delimiters(head) != 0;
    static COMPLETE_DECIMAL: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"^[0-9]+\.[0-9]+$").expect("literal decimal regex")
    });
    let assignment_decimal = head.ends_with('=') && COMPLETE_DECIMAL.is_match(tail.trim());
    let leading_operator = tail.starts_with(['+', '−', '±', '×', '=', '≤', '≥', '≈'])
        && head.contains(['=', '≤', '≥', '≈']);
    if !unfinished && !leading_operator && !assignment_decimal {
        return Ok(false);
    }
    let top = upper.bounding_box;
    let bottom = lower.bounding_box;
    let height = (top.y2 - top.y).max(bottom.y2 - bottom.y);
    let adjacent = top.y > bottom.y && top.y - bottom.y2 <= 1.5 * height;
    let last = upper.characters.iter().rev().find(|glyph| !glyph.is_synthetic_space());
    let first = lower.characters.iter().find(|glyph| !glyph.is_synthetic_space());
    let consecutive = last.zip(first).is_some_and(|(left, right)| drawn_consecutively(left, right));
    let one_space_between = last.zip(first).is_some_and(|(left, right)| {
        matches!((left.render_order(), right.render_order()),
            (babeldoc_ir::RenderOrder::Original { order: a, .. }, babeldoc_ir::RenderOrder::Original { order: b, .. })
                if *b == *a + 2)
    });
    let shared_area = layout_ids(&upper.characters).intersection(&layout_ids(&lower.characters)).any(|id| *id != 0);
    let aligned = leading_operator && upper.characters.iter().any(|glyph| {
        glyph.char_unicode_cow().is_some_and(|value| value.starts_with(['=', '≤', '≥', '≈']))
            && (glyph.bounding_box().x - bottom.x).abs() < height
    });
    if adjacent && (shared_area || aligned || (unfinished && consecutive && bottom.x < top.x2)
        || (assignment_decimal && one_space_between && bottom.x < top.x2)) {
        return Ok(true);
    }
    debug!(target: LOG_TARGET, "Unconfirmed formula continuation between lines {:?} and {:?}, bounds {:?} and {:?}",
        upper.line_id, lower.line_id, top, bottom);
    Ok(false)
}

fn protect_symbol_runs(
    characters: &[ParagraphFinderCharacter],
    styles: &StylePool,
    tags: &mut [(bool, bool, Vec<FormulaProtectionReason>)],
) {
    let symbol = |glyph: &ParagraphFinderCharacter| {
        glyph.char_unicode_cow().is_some_and(|s| {
            matches!(s.chars().next(), Some('\u{25a0}'..='\u{27bf}'))
        })
    };
    let mut index = 0;
    while index < characters.len() {
        let first = &characters[index];
        let start = index;
        index += 1;
        if !symbol(first) { continue; }
        let ParagraphFinderCharacterPayload::SourceGlyph { scope, .. } = first.payload() else { continue };
        while let Some(next) = characters.get(index)
            && next.style() == first.style() && next.link_anchor_id() == first.link_anchor_id()
            && matches!(next.payload(), ParagraphFinderCharacterPayload::SourceGlyph { scope: other, .. } if scope == other)
            && symbol(next)
        {
            index += 1;
        }
        let font = &styles.get(*first.style()).font_key;
        let neighbors = [start.checked_sub(1).and_then(|i| characters.get(i)), characters.get(index)];
        if neighbors.into_iter().flatten().any(|glyph| &styles.get(*glyph.style()).font_key != font) {
            for tag in &mut tags[start..index] { tag.0 = true; }
        }
    }
}

fn source_glyph_font<'a>(
    glyph: &ParagraphFinderCharacter, page: &ParagraphFinderIrPage, fonts: &'a FontPool,
) -> Option<&'a babeldoc_ir::FontResource> {
    let ParagraphFinderCharacterPayload::SourceGlyph { scope, .. } = glyph.payload() else { return None };
    let key = page.styles().get(*glyph.style()).font_key.as_deref()?;
    let local = match scope {
        RenderScope::PageMainStream => &[][..],
        RenderScope::FormXobject { xobj_id } => page.xobjects().iter()
            .find(|form| form.xobj_id() == xobj_id)?.fonts().as_slice(),
    };
    local.iter().chain(page.fonts()).filter_map(|&id| fonts.try_get(id))
        .find(|font| font.source_key == key)
}

// Require both math typography and a physically attached script. In particular,
// the preceding word can lack an encoded space before an italic function call.
fn protect_scripted_symbols(
    cs: &[ParagraphFinderCharacter], tags: &mut [(bool, bool, Vec<FormulaProtectionReason>)],
    page: &ParagraphFinderIrPage, fonts: &FontPool, products: &mut BTreeMap<StyleId, BTreeSet<String>>,
) {
    let size = |i: usize| page.styles().get(*cs[i].style()).font_size.unwrap_or_default();
    let letter = |i: usize| cs[i].char_unicode_cow().is_some_and(|t| t.len() == 1 && t.as_bytes()[0].is_ascii_lowercase());
    for script in 2..cs.len() {
        if !tags[script].1 || !tags[script].0 || tags[script - 1].1 { continue; }
        let base = cs[script - 1].bounding_box();
        let em = size(script - 1);
        if em <= 0. || !(0.5..=0.85).contains(&(size(script) / em)) { continue; }
        let rise = (cs[script].bounding_box().y - base.y) / em;
        let (start, end, product) = if (0.2..=0.75).contains(&rise) && letter(script - 2) && letter(script - 1)
            && cs[script - 2].style() == cs[script - 1].style()
            && matches!(cs[script].char_unicode_cow().as_deref(), Some("2" | "3"))
        {
            // Short words with raised notes can also be italicized.
            let word = formula_text(&cs[script - 2..script]).unwrap_or_default();
            if matches!(word.as_str(), "am" | "an" | "as" | "at" | "be" | "by" | "do" | "go" | "he"
                | "if" | "in" | "is" | "it" | "me" | "my" | "no" | "of" | "on" | "or" | "so" | "to"
                | "up" | "us" | "we") { continue; }
            (script - 2, script + 1, Some(word))
        } else if (-0.5..=-0.1).contains(&rise) && script >= 4 && letter(script - 4) && letter(script - 2)
            && cs[script - 4].style() == cs[script - 2].style()
            && cs[script - 3].char_unicode_cow().as_deref() == Some("(")
            && cs[script - 1].char_unicode_cow().as_deref() == Some(")")
        {
            let mut end = script;
            while end < cs.len() && tags[end].1 && letter(end) && cs[end].style() == cs[script].style()
                && (cs[end].bounding_box().y - cs[script].bounding_box().y).abs() <= 0.05 * em
            { end += 1; }
            if end - script < 2 { continue; }
            (script - 4, end, None)
        } else { continue; };
        if cs.get(end).is_some_and(|g| g.char_unicode_cow().is_some_and(|t| t.starts_with(char::is_alphanumeric)))
            || (start > 0 && cs[start - 1].char_unicode_cow().is_some_and(|t| t.ends_with(char::is_alphanumeric))
                && (cs[start - 1].style() == cs[start].style()
                    || cs[start].bounding_box().x - cs[start - 1].bounding_box().x2 < 0.2 * em))
            || tags[start..script].iter().any(|tag| tag.1)
            || tags[start..end].iter().any(|tag| separate_token(&tag.2).is_some())
            || cs[start..end].iter().any(|g| *g.vertical() || g.link_anchor_id().is_some_and(|id| id > 0))
            || cs[start..script].iter().any(|g| (g.bounding_box().y - base.y).abs() > 0.05 * em)
            || cs[start..end].windows(2).any(|w| (w[1].bounding_box().x - w[0].bounding_box().x2).abs() > 0.15 * em)
            || !source_glyph_font(&cs[start], page, fonts).is_some_and(|f| f.style_flags.italic == Some(true))
        { continue; }
        for tag in &mut tags[start..end] { tag.0 = true; }
        if let Some(name) = product {
            products.entry(*cs[start].style()).or_default().insert(name);
        }
        // A comma and its following space can inherit the script's math state.
        // Keep these separators in prose when there is no independent math evidence.
        if rise < 0. {
            for (offset, (glyph, tag)) in cs[end..].iter().zip(&mut tags[end..]).enumerate() {
                if tag.1 || !tag.2.is_empty() || glyph.link_anchor_id().is_some()
                    || !glyph.char_unicode_cow().is_some_and(|t| t.trim().is_empty() || offset == 0 && t == ",")
                { break; }
                tag.0 = false;
            }
        }
    }
}

// The single-byte Computer Modern Symbol encoding uses /angbracketleft and
// /angbracketright. Only recover a matched average in the effective font scope.
// Keep the original glyphs and fallback CIDs intact for PDF replay.
fn cmsy_average(
    characters: &[ParagraphFinderCharacter], page: &ParagraphFinderIrPage, fonts: &FontPool,
) -> Option<(usize, String)> {
    use babeldoc_ir::UnicodeDecodeStatus::FallbackCid;
    let left = characters.first()?;
    let ParagraphFinderCharacterPayload::SourceGlyph {
        cid: 104, decode: FallbackCid { cid: 104 }, scope, ..
    } = left.payload() else { return None };
    let font = source_glyph_font(left, page, fonts)?;
    let name = font.name.split_once('+').filter(|(prefix, _)| {
        prefix.len() == 6 && prefix.bytes().all(|b| b.is_ascii_uppercase())
    }).map_or(font.name.as_str(), |(_, name)| name);
    if !matches!(name, "CMSY5" | "CMSY6" | "CMSY7" | "CMSY8" | "CMSY9" | "CMSY10")
        || font.encoding_length != 1 || font.font_subtype.as_deref() != Some("Type1")
        || left.link_anchor_id().is_some_and(|id| id > 0)
    { return None; }
    let mut inside = String::new();
    for (index, glyph) in characters.iter().enumerate().skip(1) {
        if glyph.is_synthetic_space() { continue; }
        let ParagraphFinderCharacterPayload::SourceGlyph { cid, scope: here, decode, .. } = glyph.payload()
            else { return None };
        if here != scope || glyph.link_anchor_id().is_some_and(|id| id > 0) { return None; }
        if *cid == 105 && matches!(decode, FallbackCid { cid: 105 }) && glyph.style() == left.style() {
            let value = match inside.as_str() {
                "..." | "…" => "…",
                s if s.chars().count() == 1 && s.starts_with(char::is_alphabetic) => s,
                _ => return None,
            };
            return Some((index + 1, format!("⟨{value}⟩")));
        }
        let babeldoc_ir::UnicodeDecodeStatus::Decoded { text } = decode else { return None };
        inside.push_str(text.trim());
        if inside.chars().count() > 3 { return None; }
    }
    None
}

fn font_ids(
    page: &ParagraphFinderIrPage,
    fonts: &FontPool,
    config: &StylesAndFormulasConfig,
) -> Result<(BTreeSet<String>, BTreeMap<u32, BTreeSet<String>>), StageError> {
    let mut page_ids = BTreeSet::new();
    for &font_id in page.fonts() {
        let Some(f) = fonts.try_get(font_id) else {
            continue;
        };
        if fh::font_with_matcher(
            &f.name,
            config.font_pattern_hits.as_ref(),
            config.formula_matcher.as_deref(),
        )? {
            page_ids.insert(f.source_key.clone());
        }
    }
    let mut xs = BTreeMap::new();
    for xo in page.xobjects() {
        let mut ids = page_ids.clone();
        for &font_id in xo.fonts() {
            let Some(f) = fonts.try_get(font_id) else {
                continue;
            };
            if fh::font_with_matcher(
                &f.name,
                config.font_pattern_hits.as_ref(),
                config.formula_matcher.as_deref(),
            )? {
                ids.insert(f.source_key.clone());
            } else {
                ids.remove(&f.source_key);
            }
        }
        xs.insert(xo.xobj_id().0, ids);
    }
    Ok((page_ids, xs))
}

/// Match a printed URI against the publisher's actual action. A URL can span
/// several different annotation IDs and some edge glyphs may be unannotated.
/// Linked titles and venue names must remain available for translation.
fn linked_url_ranges(
    lines: &[LocalComposition],
    uris: &BTreeMap<i64, String>,
) -> Vec<Vec<std::ops::Range<usize>>> {
    let mut ranges = vec![Vec::<std::ops::Range<usize>>::new(); lines.len()];
    if uris.is_empty() { return ranges; }
    let mut compact = String::new();
    let mut positions = Vec::new();
    let mut targets = BTreeSet::new();
    for (row, line) in lines.iter().enumerate() {
        let LocalComposition::Line { characters, .. } = line else { continue };
        for (index, ch) in characters.iter().enumerate() {
            let uri = ch.link_anchor_id().as_ref().and_then(|id| uris.get(id));
            if let Some(uri) = uri { targets.insert(uri.as_str()); }
            for c in ch.char_unicode_cow().unwrap_or_default().chars() {
                if !c.is_whitespace() && !matches!(c, '\u{200b}' | '\u{feff}') {
                    positions.push((compact.len(), row, index, uri));
                    compact.push(c);
                }
            }
        }
    }
    for uri in targets {
        let Some(("http" | "https", address)) = uri.split_once("://") else { continue };
        let literal = match address.split_once('/') {
            Some(("doi.org" | "dx.doi.org", doi)) if doi.starts_with("10.") => doi,
            _ => uri,
        };
        let prefix = &uri[..uri.len() - literal.len()];
        for (offset, _) in compact.match_indices(literal) {
            let printed_start = compact[..offset].strip_suffix(prefix).map_or(offset, str::len);
            let start = positions.partition_point(|position| position.0 < printed_start);
            let end = positions.partition_point(|position| position.0 < offset + literal.len());
            let matched = &positions[start..end];
            if !matched.iter().any(|p| p.3.is_some_and(|s| s == uri)) { continue; }
            for run in matched.chunk_by(|a, b| a.1 == b.1) {
                let (_, row, first, _) = run[0];
                ranges[row].push(first..run[run.len() - 1].2 + 1);
            }
        }
    }
    ranges
}

fn caption_panel_labels(text: &str) -> Vec<Range<usize>> {
    static LETTERS: LazyLock<regex::Regex> = LazyLock::new(|| {
        let letter = r"[A-Za-z][′″‴'’]*";
        let panel = format!(r"{letter}(?:\s*[-‐‑–—]\s*{letter})?");
        regex::Regex::new(&format!(r"^\s*{panel}(?:\s*[,，]\s*{panel})*(?:\s*[,，]?\s+and\s+{panel})?\s*$")).unwrap()
    });
    let mut openings = Vec::new();
    let mut labels = Vec::new();
    for (offset, symbol) in text.match_indices(['(', '（', ')', '）']) {
        let end = offset + symbol.len();
        if matches!(symbol, "(" | "（") {
            openings.push((offset, end));
            continue;
        }
        if let Some((start, letters)) = openings.pop() {
            if !text[..start].ends_with(char::is_alphanumeric)
                && !text[end..].trim_start().starts_with(RELATION_SIGNS)
                && LETTERS.is_match(&text[letters..offset]) {
                labels.push(start..end);
            }
        } else if let Some((start, letter)) = text[..offset].char_indices().next_back()
            && letter.is_ascii_alphabetic() && !text[..start].ends_with(char::is_alphanumeric)
        {
            labels.push(start..end);
        }
    }
    labels
}

#[derive(Default)]
struct InlineLine {
    protected: Vec<Range<usize>>,
    relations: Vec<RelationSpan>,
    soft_hyphens: Vec<usize>,
}

fn inline_ranges(
    lines: &[LocalComposition], preceding: Option<&str>, caption: bool, bibliography: bool,
    page: &ParagraphFinderIrPage, fonts: &FontPool,
) -> Vec<InlineLine> {
    let styles = page.styles();
    let mut text = String::new();
    let mut positions = Vec::new();
    let mut rows = Vec::new();
    for (row, line) in lines.iter().enumerate() {
        let LocalComposition::Line { characters, .. } = line else { continue };
        if row > 0 { text.push(' '); }
        let start = text.len();
        for (index, glyph) in characters.iter().enumerate() {
            positions.push((text.len(), row, index, *glyph.link_anchor_id()));
            if let Some(symbol) = glyph.char_unicode_cow() { text.push_str(&symbol); }
        }
        rows.push((row, start..text.len()));
    }
    let mut ranges = (0..lines.len()).map(|_| InlineLine::default()).collect::<Vec<_>>();
    for (offset, symbol) in text.match_indices('\u{ad}') {
        let position = positions.partition_point(|p| p.0 < offset);
        let Some(&(start, row, i, _)) = positions.get(position) else { continue; };
        if start != offset || i == 0 { continue; }
        let LocalComposition::Line { characters, .. } = &lines[row] else { continue; };
        let (left, mark) = (&characters[i - 1], &characters[i]);
        let right = if let Some(next) = characters.get(i + 1) { next } else {
            let Some(LocalComposition::Line { characters: tail, .. }) = lines.get(row + 1) else { continue; };
            let Some(next) = tail.first() else { continue; };
            if !lh::Layout::is_newline(Some(mark), next) { continue; }
            next
        };
        if mark.char_unicode_cow().as_deref() == Some(symbol)
            && lh::split_word_at_line_end(&left.char_unicode_cow().unwrap_or_default(), symbol, &right.char_unicode_cow().unwrap_or_default())
            && [left, mark, right].iter().all(|g| !has_formula_layout(g) && !*g.vertical() && g.link_anchor_id().is_none())
        {
            ranges[row].soft_hyphens.push(i);
        }
    }
    if !caption && !bibliography && let [LocalComposition::Line { characters, .. }] = lines
        && text.contains('=') && STANDALONE_ASSIGNMENT.is_match(text.trim())
        && !characters.iter().any(|c| has_formula_layout(c) || c.link_anchor_id().is_some_and(|id| id > 0))
        // Validate operands separately. Synthetic spaces between them are fine,
        // but a raised index or a gap inside an apparent name breaks the run.
        && characters.split(|c| !c.char_unicode_cow().is_some_and(|s|
            s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')))
            .all(|run| run.len() < 2 || contiguous_identifier_glyphs(run, styles))
    {
        ranges[0].protected.push(0..characters.len());
        return ranges;
    }
    let glyphs_in = |span: Range<usize>| {
        let start = positions.partition_point(|position| position.0 < span.start);
        let end = positions.partition_point(|position| position.0 < span.end);
        &positions[start..end]
    };
    let unlinked_run = |span: Range<usize>| {
        let glyphs = glyphs_in(span);
        let &(_, row, first, _) = glyphs.first()?;
        if glyphs.iter().any(|&(_, line, _, link)| line != row || link.is_some_and(|id| id > 0)) { return None; }
        let LocalComposition::Line { characters, .. } = &lines[row] else { return None; };
        Some((row, first, &characters[first..first + glyphs.len()]))
    };
    static SCRIPTED: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\b([A-Z]{1,2}|[a-z\p{Greek}])([⁰¹²³⁴⁵⁶⁷⁸⁹₀-₉]+|[0-9])").unwrap()
    });
    let title = if bibliography { crate::translation::reference::reference_title_range(&text) } else { None };
    for captures in SCRIPTED.captures_iter(&text) {
        let symbol = captures.get(0).unwrap();
        let base = captures.get(1).unwrap();
        let digit = captures[2].starts_with(|c: char| c.is_ascii_digit());
        if digit && (!bibliography || !base.as_str().bytes().all(|c| c.is_ascii_uppercase()))
            || bibliography && !title.as_ref().is_some_and(|t| t.contains(&symbol.start()) && symbol.end() <= t.end)
            || text[symbol.end()..].starts_with(char::is_alphanumeric)
        { continue; }
        let Some((row, first, run)) = unlinked_run(symbol.range()) else { continue; };
        let length = base.as_str().chars().count();
        if run.len() != symbol.as_str().chars().count() || !contiguous_identifier_glyphs(&run[..length], styles) { continue; }
        let body = &run[length - 1];
        let em = styles.get(*body.style()).font_size.unwrap();
        if run[length - 1..].windows(2).any(|pair| (pair[1].bounding_box().x - pair[0].bounding_box().x2).abs() > 0.15 * em) { continue; }
        if digit {
            let script = &run[length];
            let rise = (script.bounding_box().y - body.bounding_box().y) / em;
            if !styles.get(*script.style()).font_size.is_some_and(|s| (0.5..0.8).contains(&(s / em)))
                || !((-0.5..=-0.1).contains(&rise) || (0.2..=0.75).contains(&rise))
            { continue; }
        }
        ranges[row].protected.push(first..first + run.len());
    }
    if bibliography { return ranges; }
    static ORDINAL_INDEX: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\b[a-z][-‐‑]th\b").unwrap()
    });
    for ordinal in ORDINAL_INDEX.find_iter(&text) {
        if let Some((row, first, [symbol, ..])) = unlinked_run(ordinal.range())
            && symbol.char_unicode_cow().is_some_and(|s| s.len() == 1)
        {
            ranges[row].protected.push(first..first + 1);
        }
    }
    let italic_symbol = |span: Range<usize>| {
        let (_, _, [glyph]) = unlinked_run(span)? else { return None; };
        let font = source_glyph_font(glyph, page, fonts)?;
        (font.style_flags.italic == Some(true)).then_some(*glyph.style())
    };
    static DEFINITION: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\b([a-zA-Z])\s+(is|denotes|represents|equals|increases|decreases|varies|and\s+([a-zA-Z]))\b").unwrap()
    });
    let mut defined = BTreeSet::new();
    for definition in DEFINITION.captures_iter(&text) {
        let name = definition.get(1).unwrap();
        let Some(style) = italic_symbol(name.range()) else { continue; };
        let predicate = definition.get(2).unwrap().start();
        if !matches!(unlinked_run(predicate..predicate + 1), Some((_, _, [verb])) if *verb.style() != style) { continue; }
        if let Some(peer) = definition.get(3) {
            if italic_symbol(peer.range()) != Some(style) { continue; }
            defined.insert((peer.as_str(), style));
        }
        defined.insert((name.as_str(), style));
    }
    if text.contains(RELATION_SIGNS) {
        for field in relation_spans(&text) {
            let defined_scalar = field.scalar_equality && field.value.is_some() && field.label.len() == 1
                && italic_symbol(field.label.clone()).is_some_and(|style| defined.contains(&(&text[field.label.clone()], style)));
            let boxed = glyphs_in(field.span.clone()).iter().any(|&(_, row, i, _)| {
                matches!(&lines[row], LocalComposition::Line { characters, .. } if has_formula_layout(&characters[i]))
            });
            for (row, line) in rows.iter().skip_while(|(_, r)| r.end <= field.span.start)
                .take_while(|(_, r)| r.start < field.span.end) {
                let clip = |r: &Range<usize>| {
                    let pos = |i: usize| i.clamp(line.start, line.end) - line.start;
                    pos(r.start)..pos(r.end)
                };
                ranges[*row].relations.push(RelationSpan {
                    span: clip(&field.span), label: clip(&field.label), value: field.value.as_ref().map(clip),
                    alias: field.alias.as_ref().map(clip), scalar_equality: field.scalar_equality,
                    literal: field.literal || defined_scalar, boxed,
                });
            }
        }
    }
    let prefix = preceding.filter(|left| continues_equation_reference(left, &text));
    let explicit = equation_mentions(&text, prefix);
    let mut protect_span = |span: Range<usize>, needs_link: bool| {
        let glyphs = glyphs_in(span);
        if needs_link && !glyphs.iter().any(|position| position.3.is_some_and(|id| id > 0)) {
            return;
        }
        for run in glyphs.chunk_by(|left, right| left.1 == right.1) {
            let (_, row, first, _) = run[0];
            ranges[row].protected.push(first..run[run.len() - 1].2 + 1);
        }
    };
    if !defined.is_empty() {
        static MENTION: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"\b([a-z])\b(?:[.,;:]|\s+(?:and|on|is|increases|decreases|grows|continues|should|varies)\b)").unwrap()
        });
        for mention in MENTION.captures_iter(&text) {
            let name = mention.get(1).unwrap();
            if italic_symbol(name.range()).is_some_and(|style| defined.contains(&(name.as_str(), style))) {
                protect_span(name.range(), false);
            }
        }
    }
    static APPENDIX_ID: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\b(?:(?i:appendix)\s+([A-Z](?:\.\d+)*)|(?i:fig(?:ure)?s?|tables?)\.?\s+([A-Z](?:\.\d+)+))\b").unwrap()
    });
    for reference in APPENDIX_ID.captures_iter(&text) {
        let id = reference.get(1).or_else(|| reference.get(2)).unwrap();
        protect_span(id.range(), false);
    }
    if rows.len() > 1 {
        for quantity in crate::translation::ordinary::quantity_pattern().captures_iter(&text) {
            let Some(unit) = quantity.name("unit") else { continue; };
            let value = quantity.get(0).unwrap();
            let glyphs = glyphs_in(value.range());
            if !matches!((glyphs.first(), glyphs.last()), (Some(first), Some(last)) if last.1 == first.1 + 1)
                || glyphs.iter().any(|&(_, row, i, link)| link.is_some_and(|id| id > 0)
                    || matches!(&lines[row], LocalComposition::Line { characters, .. } if has_formula_layout(&characters[i])))
                || crate::translation::reference::inline_references(&text).any(|r| r.identifier.contains(&value.start()))
            { continue; }
            protect_span(unit.range(), false);
        }
    }
    for label in parenthesized_labels(&text) {
        let needs_link = !explicit.contains(&label);
        protect_span(label, needs_link);
    }
    if caption {
        for label in caption_panel_labels(&text) {
            protect_span(label, false);
        }
    }
    ranges
}

fn planar_units(
    characters: &[ParagraphFinderCharacter],
    bars: impl Iterator<Item = BoundingBox>,
) -> Vec<Range<usize>> {
    let mut regions = Vec::new();
    for bar in bars {
        if let Some(region) = radical_range(characters, &bar).or_else(|| fraction_range(characters, &bar)) {
            regions.push(region);
        }
    }
    let mut openings = Vec::new();
    for (position, glyph) in characters.iter().enumerate() {
        if is_tall_delimiter(glyph, "[") {
            openings.push(position);
        } else if is_tall_delimiter(glyph, "]") && let Some(start) = openings.pop() {
            regions.push(start..position + 1);
        }
    }
    regions.sort_by_key(|region| (region.start, std::cmp::Reverse(region.end)));
    regions.dedup_by(|inner, outer| inner.end <= outer.end);
    regions
}

fn protect_named_runs(
    compositions: &mut Vec<LocalComposition>,
    mut matched_range: impl FnMut(&[ParagraphFinderCharacter], Range<usize>) -> Result<Option<Range<usize>>, StageError>,
) -> Result<(), StageError> {
    let mut result = Vec::new();
    for part in std::mem::take(compositions) {
        let LocalComposition::Line { ref characters, .. } = part else {
            result.push(part);
            continue;
        };
        let mut start = 0;
        let mut offset = 0;
        for run in characters.chunk_by(|left, right| left.style() == right.style()) {
            let begin = offset;
            offset += run.len();
            let Some(range) = matched_range(characters, begin..offset)? else { continue; };
            if range.start > start {
                result.push(make_local_comp(characters[start..range.start].to_vec(), false, None, false, vec![])?);
            }
            start = range.end;
            result.push(make_local_comp(characters[range].to_vec(), true, None, false, vec![])?);
        }
        if start == 0 {
            result.push(part);
        } else if start < characters.len() {
            result.push(make_local_comp(characters[start..].to_vec(), false, None, false, vec![])?);
        }
    }
    *compositions = result;
    Ok(())
}

fn protect_operator_references(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    let scope_key = |paragraph: &LocalParagraph| match paragraph.source.scope() {
        RenderScope::PageMainStream => None,
        RenderScope::FormXobject { xobj_id } => Some(*xobj_id),
    };
    let mut operators = HashMap::<_, BTreeSet<String>>::new();
    for paragraph in paragraphs.iter() {
        for part in &paragraph.compositions {
            let LocalComposition::Formula(formula) = part else { continue };
            let mut start = 0;
            for (index, glyph) in formula.characters.iter().enumerate() {
                let symbol = glyph.char_unicode_cow().unwrap();
                if symbol.starts_with(char::is_alphabetic) {
                    if glyph.style() != formula.characters[start].style() { start = index; }
                    continue;
                }
                if symbol == "(" && index - start > 1 {
                    let head = &formula.characters[start..index];
                    operators.entry((scope_key(paragraph), *head[0].style())).or_default().insert(formula_text(head)?);
                }
                start = index + 1;
            }
        }
    }
    if operators.is_empty() { return Ok(()); }
    for paragraph in paragraphs {
        if *paragraph.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip
            || !is_body(paragraph.source.origin()) { continue; }
        let scope = scope_key(paragraph);
        protect_named_runs(&mut paragraph.compositions, |characters, range| {
            let Some(names) = operators.get(&(scope, *characters[range.start].style())) else { return Ok(None) };
            Ok(names.contains(formula_text(&characters[range.clone()])?.trim()).then_some(range))
        })?;
    }
    Ok(())
}

fn classify(
    page: &ParagraphFinderIrPage,
    fonts: &FontPool,
    config: &StylesAndFormulasConfig,
    paragraphs: &mut [LocalParagraph],
    previous_page: Option<&StylesAndFormulasIrPage>,
) -> Result<(), StageError> {
    if paragraphs.is_empty() {
        return Ok(());
    }
    let (page_ids, xs) = font_ids(page, fonts, config)?;
    attach_bars_across_paragraphs(paragraphs);
    let mut prior_body = if page.page_number().0 == 0 {
        config.previous_page_body.as_deref()
    } else {
        previous_page.filter(|prior| prior.page_number().0 + 1 == page.page_number().0)
            .and_then(|prior| prior.paragraphs().iter().rev()
                .take_while(|paragraph| !reference_boundary(paragraph.origin()))
                .find(|paragraph| is_body(paragraph.origin())))
            .and_then(|paragraph| paragraph.unicode().as_deref())
    };
    let prefixes = super::paragraph_finder::numbered_prefixes(paragraphs.iter().map(|p| {
        let lines = p.compositions.iter().map(|line| match line {
            LocalComposition::Line { bounding_box, characters } => Some((bounding_box, characters.as_slice())),
            LocalComposition::Formula(_) => None,
        });
        (&p.source, lines)
    }));
    for (p, mut prefix) in paragraphs.iter_mut().zip(prefixes) {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        let mut out = Vec::new();
        let mut first_bullet = false;
        let ids = match p.source.scope() {
            RenderScope::FormXobject { xobj_id } => xs.get(&xobj_id.0).unwrap_or(&page_ids),
            RenderScope::PageMainStream => &page_ids,
        };
        let mut existing = std::mem::take(&mut p.compositions);
        let layout = match p.source.origin() {
            ParagraphOrigin::DocumentText { raw_layout_label, .. } => Some(raw_layout_label.as_str()),
            ParagraphOrigin::ContentFilterHint { .. } => None,
        };
        let bibliography = lh::reference_entry_label(layout).is_some();
        let preceding = if reference_boundary(p.source.origin()) {
            prior_body = None;
            None
        } else if is_body(p.source.origin()) {
            std::mem::replace(&mut prior_body, p.source.unicode().as_deref())
        } else {
            None
        };
        let caption = matches!(layout, Some("figure_caption" | "figure_title" | "table_caption"
            | "caption" | "caption_hybrid" | "image_caption"));
        if !bibliography {
            attach_detached_math(&mut existing);
        }
        let mut protected_ranges = linked_url_ranges(&existing, &config.link_uris);
        let inline = inline_ranges(&existing, preceding, caption, bibliography, page, fonts);
        let mut products = BTreeMap::new();
        for (line, info) in protected_ranges.iter_mut().zip(&inline) {
            line.extend_from_slice(&info.protected);
        }
        for (index, comp) in existing.into_iter().enumerate() {
            let LocalComposition::Line {
                bounding_box,
                characters,
            } = comp
            else {
                out.push(comp);
                continue;
            };
            let bars = page.curves().iter()
                .filter(|curve| curve.scope() == p.source.scope()).map(|curve| *curve.bounding_box())
                .chain(page.forms().iter().filter(|form| form.scope() == p.source.scope()
                    && lh::is_stencil_image(form.payload())).map(|form| *form.bounding_box()))
                .filter(|bar| flat_curve_overlaps_box(bar, &bounding_box));
            let mut regions = planar_units(&characters, bars);
            if !bibliography && let Some(LocalComposition::Formula(upper)) = out.last()
                && let Some(arguments) = wrapped_arguments(upper, &characters, index)?
            {
                regions.push(arguments);
            }
            let (mut tags, bullet) = classify_characters_in_composition(
                config,
                &characters,
                page.styles(),
                ids,
                first_bullet,
                bibliography,
                if index == 0 { prefix.take() } else { None },
                &regions,
                &inline[index].relations,
            )?;
            for &i in &inline[index].soft_hyphens {
                if !tags[i - 1].0 && tags[i].2.is_empty() && !tags.get(i + 1).is_some_and(|right| right.0) {
                    tags[i].0 = false;
                }
            }
            if !bibliography {
                protect_symbol_runs(&characters, page.styles(), &mut tags);
                protect_scripted_symbols(&characters, &mut tags, page, fonts, &mut products);
                for start in 0..characters.len() {
                    if let Some((length, _)) = cmsy_average(&characters[start..], page, fonts) {
                        for tag in &mut tags[start..start + length] { tag.0 = true; }
                        for boundary in [start.checked_sub(1), (start + length).checked_sub(1).and_then(|i| (i + 1 < tags.len()).then_some(i + 1))]
                            .into_iter().flatten()
                        {
                            if characters[boundary].char_unicode_cow().is_some_and(|text| text.chars().all(char::is_whitespace)) {
                                tags[boundary].0 = false;
                            }
                        }
                    }
                }
            }
            for range in &protected_ranges[index] {
                for tag in &mut tags[range.clone()] { tag.0 = true; }
                if caption && range.start > 0 && !range.is_empty()
                    && characters[range.start].char_unicode_cow().as_deref() == Some("(")
                    && let panel = formula_text(&characters[range.clone()])?
                    && caption_panel_labels(&panel).contains(&(0..panel.len())) {
                    // A subscript before a panel label can mark the following
                    // whitespace as math. Keep the two movable objects separate.
                    for j in (0..range.start).rev() {
                        if !characters[j].char_unicode_cow().is_some_and(|t| t.trim().is_empty())
                            || has_formula_layout(&characters[j]) || regions.iter().any(|r| r.contains(&j)) { break; }
                        tags[j] = (false, false, Vec::new());
                    }
                }
            }
            first_bullet = bullet;
            if tags.is_empty() {
                out.push(LocalComposition::Line {
                    bounding_box,
                    characters,
                });
                continue;
            }
            let mut current = Vec::new();
            let mut corner = false;
            let mut reasons = Vec::new();
            let mut tag = tags[0].0;
            let mut token = separate_token(&tags[0].2);
            for (glyph, (formula, is_corner, protections)) in characters.into_iter().zip(tags) {
                let next_token = separate_token(&protections);
                if formula != tag || next_token != token {
                    out.push(make_local_comp(
                        std::mem::take(&mut current),
                        tag,
                        Some(index as i64),
                        corner,
                        std::mem::take(&mut reasons),
                    )?);
                    corner = false;
                    tag = formula;
                    token = next_token;
                }
                current.push(glyph);
                corner |= is_corner;
                extend_unique_reasons(&mut reasons, &protections);
            }
            if !current.is_empty() {
                out.push(make_local_comp(
                    current,
                    tag,
                    Some(index as i64),
                    corner,
                    reasons,
                )?);
            }
        }
        p.compositions = out;
        if !products.is_empty() {
            protect_named_runs(&mut p.compositions, |characters, range| {
                let run = &characters[range.clone()];
                let Some(names) = products.get(run[0].style()) else { return Ok(None); };
                let visible = |g: &ParagraphFinderCharacter| g.char_unicode_cow().is_some_and(|s| !s.trim().is_empty());
                let Some(first) = run.iter().position(visible) else { return Ok(None); };
                let start = range.start + first;
                let end = range.start + run.iter().rposition(visible).unwrap() + 1;
                let letters = &characters[start..end];
                if letters.len() != 2 || letters[0].link_anchor_id().is_some_and(|id| id > 0)
                    || start > 0 && characters[start - 1].char_unicode_cow().is_some_and(|s| s.ends_with(char::is_alphanumeric))
                    || characters.get(end).is_some_and(|g| g.char_unicode_cow().is_some_and(|s| s.starts_with(char::is_alphanumeric)))
                    || !contiguous_identifier_glyphs(letters, page.styles())
                { return Ok(None); }
                Ok(names.contains(&formula_text(letters)?).then_some(start..end))
            })?;
        }
    }
    protect_operator_references(paragraphs)
}

fn script_commas(characters: &[ParagraphFinderCharacter]) -> BTreeSet<usize> {
    let height = |glyph: &ParagraphFinderCharacter| glyph.bounding_box().y2 - glyph.bounding_box().y;
    let base_height = characters.iter().map(height).fold(0.0, f64::max);
    characters.windows(3).enumerate().filter_map(|(index, group)| {
        let comma = &group[1];
        let script_height = height(comma);
        (comma.char_unicode_cow().as_deref() == Some(",")
            && script_height < 0.9 * base_height
            && group.iter().all(|glyph| (height(glyph) - script_height).abs() < 0.1 * script_height
                && (glyph.bounding_box().y - comma.bounding_box().y).abs() < 0.1 * script_height))
            .then_some(index + 1)
    }).collect()
}

fn comma_formulas(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        let bibliography = matches!(p.source.origin(),
            ParagraphOrigin::DocumentText { raw_layout_label, .. }
                if lh::reference_entry_label(Some(raw_layout_label)).is_some());
        let existing = std::mem::take(&mut p.compositions);
        let mut out = Vec::new();
        for comp in existing {
            let LocalComposition::Formula(f) = comp else {
                out.push(comp);
                continue;
            };
            let text = formula_text(&f.characters)?;
            let citation = text.trim();
            if formula_layout(&f.characters) || !text.contains(',')
                || (bibliography || citation.starts_with('[') && citation.ends_with(']'))
                    && citation.chars().all(|symbol| symbol.is_ascii_digit() || "[], ".contains(symbol))
            {
                out.push(LocalComposition::Formula(f));
                continue;
            }
            let mut current = Vec::new();
            static CITATION_TAIL: LazyLock<regex::Regex> = LazyLock::new(|| {
                regex::Regex::new(r"^\s*\d+(?:\s*[,;–—-]\s*\d+)+\s*\]").unwrap()
            });
            let mut level = usize::from(CITATION_TAIL.is_match(&text));
            if let Some(LocalComposition::Formula(upper)) = out.last() && continues_inline_formula(upper, &f)? {
                level = open_delimiters(&formula_text(&upper.characters)?);
            }
            let line_id = f.line_id;
            let reasons = f.protection_reasons;
            let protected_commas = script_commas(&f.characters);
            let internal_commas = INLINE_PROTECTED_RUN.find_iter(&text).chain(SERIES_SEPARATOR.find_iter(&text))
                .flat_map(|value| value.as_str().match_indices(',').map(move |(offset, _)| value.start() + offset))
                .collect::<BTreeSet<_>>();
            let mut offset = 0;
            for (index, ch) in f.characters.into_iter().enumerate() {
                let text = ch.char_unicode_cow().unwrap();
                let symbol = text.as_ref();
                let internal = internal_commas.contains(&offset);
                offset += symbol.len();
                if symbol == "⟨" || LEFT_BRACKET.contains(&symbol) {
                    level += 1;
                    current.push(ch);
                } else if symbol == "⟩" || RIGHT_BRACKET.contains(&symbol) {
                    level = level.saturating_sub(1);
                    current.push(ch);
                } else if symbol == "," && level == 0 && !internal && !protected_commas.contains(&index) {
                    if !current.is_empty() {
                        out.push(make_local_comp(
                            std::mem::take(&mut current),
                            true,
                            line_id,
                            false,
                            reasons.clone(),
                        )?);
                    }
                    out.push(make_local_comp(vec![ch], false, None, false, Vec::new())?);
                } else {
                    current.push(ch);
                }
            }
            if !current.is_empty() {
                out.push(make_local_comp(current, true, line_id, false, reasons)?);
            }
        }
        p.compositions = out;
    }
    Ok(())
}

fn layout_ids(cs: &[ParagraphFinderCharacter]) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    for c in cs {
        if c.char_unicode_cow().as_deref() != Some(" ") {
            if let Some(id) = c.formula_layout_id() {
                out.insert(id.0);
            }
        }
    }
    out
}

fn merge_formulas(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        loop {
            let len = p.compositions.len();
            let mut merged = None;
            for i in 0..len.saturating_sub(1) {
                let LocalComposition::Formula(a) = &p.compositions[i] else {
                    continue;
                };
                let LocalComposition::Formula(b) = &p.compositions[i + 1] else {
                    continue;
                };
                let (aa, bb) = (&a.bounding_box, &b.bounding_box);
                if a.characters.is_empty() || b.characters.is_empty() || a.line_id != b.line_id
                    || separate_token(&a.protection_reasons).is_some()
                    || separate_token(&b.protection_reasons).is_some()
                {
                    continue;
                }
                let ai = layout_ids(&a.characters);
                let bi = layout_ids(&b.characters);
                if (is_x_axis_contained(aa, bb) && has_y_intersection(aa, bb))
                    || (is_x_axis_adjacent(aa, bb, 2.) && calculate_y_iou(aa, bb) > 0.5)
                    || (ai.len() == 1 && ai == bi)
                    || lh::calculate_iou_for_boxes(aa, bb)? > 0.8
                    || lh::calculate_iou_for_boxes(bb, aa)? > 0.8
                {
                    merged = Some((i, i + 1));
                    break;
                }
            }
            let Some((i, j)) = merged else {
                break;
            };
            let mut chars = Vec::new();
            let line_id;
            let mut reasons = Vec::new();
            {
                let LocalComposition::Formula(a) = &p.compositions[i] else {
                    unreachable!();
                };
                line_id = a.line_id;
                chars.extend(a.characters.iter().cloned());
                extend_unique_reasons(&mut reasons, &a.protection_reasons);
            }
            {
                let LocalComposition::Formula(b) = &p.compositions[j] else {
                    unreachable!();
                };
                chars.extend(b.characters.iter().cloned());
                extend_unique_reasons(&mut reasons, &b.protection_reasons);
            }
            let replacement = make_local_comp(chars, true, line_id, false, reasons)?;
            p.compositions[i] = replacement;
            p.compositions.remove(j);
        }
    }
    Ok(())
}

fn is_cid_zero_or_synthetic(c: &ParagraphFinderCharacter) -> bool {
    match c.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { cid, .. } => *cid == 0,
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => true,
    }
}

fn offsets(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if !p.has_debug_id
            || *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip
        {
            continue;
        }
        let len = p.compositions.len();
        for i in 0..len {
            let (fb, is_corner_mark) = match &p.compositions[i] {
                LocalComposition::Formula(f) => (f.bounding_box, f.is_corner_mark),
                _ => continue,
            };
            let (fx, fy, fx2) = (fb.x, fb.y, fb.x2);
            let mut left = None;
            let mut right = None;
            for (side, previous) in [
                (true, i.checked_sub(1)),
                (false, if i + 1 < len { Some(i + 1) } else { None }),
            ] {
                if let Some(j) = previous {
                    if let LocalComposition::Line { characters, .. } = &p.compositions[j] {
                        let clen = characters.len();
                        for step in 0..clen {
                            let cidx = if side { clen - step - 1 } else { step };
                            let ch = &characters[cidx];
                            if is_cid_zero_or_synthetic(ch) {
                                continue;
                            }
                            let b = ch.bounding_box();
                            let iou = lh::calculate_y_true_iou_for_boxes(&fb, b)?;
                            let gap = if side { fx - b.x2 } else { b.x - fx2 };
                            let height = b.y2 - b.y;
                            let nearby_script = is_corner_mark
                                && gap.abs() <= height
                                && (fy - b.y).abs() <= height;
                            if iou > 0.6 || nearby_script {
                                let value = Some(((b.x, b.y, b.x2, b.y2), iou));
                                if side {
                                    left = value;
                                } else {
                                    right = value;
                                }
                                break;
                            }
                        }
                    }
                }
            }
            if !is_corner_mark
                && let (Some((_, li)), Some((_, ri))) = (left, right)
            {
                if li < ri {
                    left = None;
                } else if ri < li {
                    right = None;
                }
            }
            let xo = left.map_or(0., |((_, _, x2, _), _)| fb.x - x2);
            let xo = if xo.abs() < 0.1 || xo > 10. || xo < -5. {
                0.
            } else {
                xo
            };
            let yo = left.or(right).map_or(0., |((_, y1, _, _), _)| fb.y - y1);
            let yo = if yo.abs() < 0.1 { 0. } else { yo };
            if let LocalComposition::Formula(f) = &mut p.compositions[i] {
                f.x_offset = xo;
                f.y_offset = yo;
            }
        }
    }
    Ok(())
}

fn linked_numeric_reference(characters: &[ParagraphFinderCharacter]) -> bool {
    let Some(anchor) = characters.first().and_then(|ch| *ch.link_anchor_id()) else {
        return false;
    };
    let text = characters
        .iter()
        .map(|character| character.char_unicode_cow().unwrap_or_default().into_owned())
        .collect::<String>();
    characters
        .iter()
        .all(|character| *character.link_anchor_id() == Some(anchor))
        && text.chars().any(|ch| ch.is_ascii_digit())
        && text
            .chars()
            .all(|ch| ch.is_ascii_digit() || ch.is_whitespace() || "[]()–—-.,;".contains(ch))
}

fn translatable(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        let bibliography = matches!(p.source.origin(),
            ParagraphOrigin::DocumentText { raw_layout_label, .. }
                if lh::reference_entry_label(Some(raw_layout_label)).is_some());
        let existing = std::mem::take(&mut p.compositions);
        let mut out = Vec::with_capacity(existing.len());
        for comp in existing {
            match comp {
                LocalComposition::Formula(f) => {
                    if !f.is_corner_mark
                        && !linked_numeric_reference(&f.characters)
                        && !formula_layout(&f.characters)
                        && f.y_offset <= 0.1
                        && {
                            let text = formula_text(&f.characters)?;
                            TRANSLATABLE_FORMULA_PATTERN.is_match(&text)
                                || (bibliography && text.chars().all(|c| c.is_ascii_digit() || ", .".contains(c)))
                        }
                    {
                        out.push(make_local_comp(
                            f.characters,
                            false,
                            None,
                            false,
                            Vec::new(),
                        )?);
                    } else {
                        out.push(LocalComposition::Formula(f));
                    }
                }
                other => out.push(other),
            }
        }
        p.compositions = out;
    }
    Ok(())
}

fn update_all(paragraphs: &mut [LocalParagraph]) -> Result<(), StageError> {
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        for comp in &mut p.compositions {
            if let LocalComposition::Formula(f) = comp {
                update_local_formula(f)?;
            }
        }
    }
    Ok(())
}

fn flat_curve_overlaps_composition(curve_box: &BoundingBox, composition: &BoundingBox) -> bool {
    flat_curve_overlaps_box(curve_box, composition)
}

fn attach_math_rules(
    paragraphs: &mut [LocalParagraph],
    curves: &mut Vec<ParagraphFinderCurve>,
    layouts: &[babeldoc_ir::ParagraphFinderLayoutRegion],
) {
    let fixed = layouts.iter().filter(|region| {
        lh::is_fixed_artwork_layout(region.class_name())
    }).map(|region| region.bounding_box()).collect::<Vec<_>>();
    let mut owners = Vec::new();
    for (p_idx, p) in paragraphs.iter().enumerate() {
        if *p.source.ocr_state() != babeldoc_ir::ParagraphOcrState::VisibleVector {
            continue;
        }
        for (c_idx, comp) in p.compositions.iter().enumerate() {
            if let LocalComposition::Formula(f) = comp && !f.characters.is_empty() {
                owners.push((p_idx, c_idx, f.bounding_box, p.source.scope().clone()));
            }
        }
    }
    let mut page_curves = Vec::with_capacity(curves.len());
    for curve in std::mem::take(curves) {
        let bounds = curve.bounding_box();
        let (x, y) = ((bounds.x + bounds.x2) / 2., (bounds.y + bounds.y2) / 2.);
        let mut candidates = owners.iter().filter(|(_, _, formula, scope)| {
            curve.scope() == scope && flat_curve_formula_score(bounds, formula).is_some()
        });
        if matches!(curve.kind(), babeldoc_ir::CurveKind::Path { .. })
            && !fixed.iter().any(|r| (r.x..=r.x2).contains(&x) && (r.y..=r.y2).contains(&y))
            && let Some((paragraph, composition, ..)) = candidates.next()
            && candidates.next().is_none()
            && let LocalComposition::Formula(formula) = &mut paragraphs[*paragraph].compositions[*composition]
        {
            // A clip controls painting, not ownership. Keep it on the original path
            // so the expression reader sees the bar and the writer moves both together.
            formula.curves.push(curve);
        } else {
            page_curves.push(curve);
        }
    }
    *curves = page_curves;
}

fn remove_lines(
    layouts: &[babeldoc_ir::ParagraphFinderLayoutRegion],
    paragraphs: &[LocalParagraph],
    source_artwork: &[Option<babeldoc_ir::ParagraphSourceArtwork>],
    curves: &mut Vec<ParagraphFinderCurve>,
    config: &StylesAndFormulasConfig,
) -> Result<(), StageError> {
    let (index, map) = LayoutIndex::build(layouts)?;
    let protection = config.figure_table_protection_threshold.unwrap_or(0.9);
    let threshold = config.non_formula_line_iou_threshold.unwrap_or(0.9);
    let mut boxes = Vec::new();
    for p in paragraphs {
        let comps = p
            .compositions
            .iter()
            .map(|c| match c {
                LocalComposition::Line { bounding_box, .. } => *bounding_box,
                LocalComposition::Formula(f) => f.bounding_box,
            })
            .collect::<Vec<_>>();
        if !comps.is_empty() {
            boxes.push(union_boxes(&comps)?);
        }
    }
    let mut out = Vec::new();
    let mut removed = 0;
    let replay_regions = paragraphs.iter().zip(source_artwork).filter_map(|(p, artwork)| {
        artwork.and_then(|_| p.source.bounding_box().as_ref().map(|b| (p.source.scope(), b)))
    }).collect::<Vec<_>>();
    for curve in std::mem::take(curves) {
        let b = *curve.bounding_box();
        let protected =
            lh::is_curve_in_figure_table_layout_with_threshold(Some(&b), &index, &map, protection)?
            || replay_regions.iter().any(|(scope, r)| {
                *scope == curve.scope() && b.x2 >= r.x && b.x <= r.x2 && b.y2 >= r.y && b.y <= r.y2
            });
        let overlaps = boxes.iter().any(|pb| {
            lh::calculate_iou_for_boxes(&b, pb).unwrap_or(0.0) > threshold
                || flat_curve_overlaps_composition(&b, pb)
        });
        if protected || !overlaps {
            out.push(curve);
        } else {
            removed += 1;
        }
    }
    *curves = out;
    if removed > 0 {
        debug!(target: LOG_TARGET, "Removed {removed} non-formula lines from paragraphs");
    }
    Ok(())
}

fn paragraph_base_style(content: &[StylesAndFormulasParagraphContent]) -> Option<StyleId> {
    let mut counts = HashMap::new();
    for (position, part) in content.iter().enumerate() {
        if let StylesAndFormulasParagraphContent::StyledSourceText { value } = part {
            let count = counts.entry(*value.style()).or_insert((0, std::cmp::Reverse(position)));
            count.0 += value.characters().len();
        }
    }
    counts.into_iter().max_by_key(|(_, weight)| *weight).map(|(style, _)| style)
}

fn style_group(
    cs: Vec<StylesAndFormulasCharacter>,
    style: StyleId,
    literal_reference: bool,
) -> Result<StylesAndFormulasParagraphContent, StageError> {
    let boxes = cs
        .iter()
        .map(|c| need(c.char_visual_bbox(), "character.visual_bbox"))
        .collect::<Result<Vec<_>, _>>()?;
    let b = union_boxes(&boxes)?;
    Ok(StylesAndFormulasParagraphContent::StyledSourceText {
        value: StylesAndFormulasStyledSourceText::new(literal_reference, b, style, cs),
    })
}

fn small_caps_initial(
    word: &[StylesAndFormulasCharacter], styles: &StylePool,
    graphic_states: &GraphicStatePool, graphic_ops: &GraphicOpPool,
) -> Result<Option<StyleId>, StageError> {
    let [first, next, ..] = word else { return Ok(None); };
    let upper = |g: &StylesAndFormulasCharacter| g.char_unicode_cow()
        .is_some_and(|s| s.len() == 1 && s.as_bytes()[0].is_ascii_uppercase());
    if first.style() == next.style() || !upper(first) || !upper(next) { return Ok(None); }
    let initial = styles.get(*first.style());
    let small = styles.get(*next.style());
    let Some(em) = initial.font_size else { return Ok(None); };
    if !small.font_size.is_some_and(|s| (0.79..0.95).contains(&(s / em)))
        || !lh::is_same_style_except_size(Some(initial), Some(small), graphic_states, graphic_ops)?
    { return Ok(None); }
    let breaks_run = |left: &StylesAndFormulasCharacter, glyph: &StylesAndFormulasCharacter| {
        glyph.link_anchor_id() != first.link_anchor_id()
            || (glyph.bounding_box().y - first.bounding_box().y).abs() > 0.05 * em
            || (glyph.bounding_box().x - left.bounding_box().x2).abs() > 0.15 * em
    };
    if breaks_run(first, next) { return Ok(None); }
    let mut left = next;
    for glyph in word[2..].iter().take_while(|g| g.char_unicode_cow().is_some_and(|s| s.starts_with(char::is_alphabetic))) {
        if !upper(glyph) || glyph.style() != next.style() || breaks_run(left, glyph)
        { return Ok(None); }
        left = glyph;
    }
    Ok(Some(*next.style()))
}

fn run_styles(
    page: &mut StylesAndFormulasIrPage,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<(), StageError> {
    let para_len = page.paragraphs().len();
    for p_idx in 0..para_len {
        if page.paragraphs()[p_idx].content().is_empty()
            || *page.paragraphs()[p_idx].ocr_state()
                == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip
        {
            continue;
        }
        let in_bibliography = matches!(
            page.paragraphs()[p_idx].origin(),
            ParagraphOrigin::DocumentText { raw_layout_label, .. }
                if lh::reference_entry_label(Some(raw_layout_label)).is_some()
        );
        let title = matches!(page.paragraphs()[p_idx].origin(),
            ParagraphOrigin::DocumentText { layout_role: babeldoc_ir::ParagraphLayoutRole::Title, .. });
        let existing = std::mem::take(page.paragraphs_mut()[p_idx].content_mut());
        let mut out = Vec::new();
        let mut current = Vec::new();
        let mut current_style: Option<StyleId> = None;
        let mut current_literal = false;
        let mut current_link = None;
        let mut existing = existing.into_iter().peekable();
        while let Some(comp) = existing.next() {
            match comp {
                StylesAndFormulasParagraphContent::Formula { id } => {
                    if !current.is_empty() {
                        out.push(style_group(
                            std::mem::take(&mut current),
                            current_style.unwrap(),
                            current_literal,
                        )?);
                    }
                    current_style = None;
                    current_link = None;
                    current_literal = false;
                    out.push(StylesAndFormulasParagraphContent::Formula { id });
                }
                StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                    for (i, ch) in value.characters().iter().cloned().enumerate() {
                        // Only the translated run inherits the body style. The
                        // source glyph retains its own size for exact replay.
                        let line_break_style = (|| {
                            let left = current.last()?;
                            let right = if let Some(right) = value.characters().get(i + 1) {
                                right
                            } else if let Some(StylesAndFormulasParagraphContent::StyledSourceText { value }) = existing.peek() {
                                value.characters().first()?
                            } else { return None; };
                            let (a, b, c) = (left.bounding_box(), ch.bounding_box(), right.bounding_box());
                            let em = a.y2 - a.y;
                            if em <= 0. || (a.y - b.y).abs() >= 0.15 * em || c.y2 >= a.y
                                || c.x >= b.x || current_style != Some(*right.style())
                                || left.link_anchor_id() != ch.link_anchor_id() || ch.link_anchor_id() != right.link_anchor_id()
                                || !lh::split_word_at_line_end(&left.char_unicode_cow()?, &ch.char_unicode_cow()?, &right.char_unicode_cow()?) {
                                return None;
                            }
                            current_style
                        })();
                        let style = if let Some(style) = line_break_style { style }
                        else if title && (i == 0 || !value.characters()[i - 1].char_unicode_cow().is_some_and(|s| s.ends_with(char::is_alphabetic)))
                            && let Some(style) = small_caps_initial(&value.characters()[i..], page.styles(), graphic_states, graphic_ops)?
                        { style } else if i == 0 && current.is_empty() && out.is_empty()
                            && let Some(next) = value.characters().get(1)
                            && lh::drop_cap_pair(&ch, next)
                        { *next.style() } else { *ch.style() };
                        let anchor = ch.link_anchor_id().filter(|id| *id > 0);
                        // Keep every text-link boundary attached to its source glyphs. A
                        // translated rich-text segment inherits this anchor in Translation.
                        // The source run already knows whether it is a numeric link.
                        // Punctuation alone must not become a new formula occurrence.
                        let literal = !in_bibliography && *value.literal_reference();
                        let link = if anchor.is_none()
                            && ch.char_unicode_cow().is_some_and(|text| text.trim().is_empty())
                        {
                            current_link
                        } else {
                            anchor
                        };
                        if let Some(previous_style) = current_style {
                            if literal != current_literal
                                || link != current_link
                                || !is_same_style(
                                    Some(page.styles().get(style)),
                                    Some(page.styles().get(previous_style)),
                                    graphic_states,
                                    graphic_ops,
                                )?
                            {
                                out.push(style_group(
                                    std::mem::take(&mut current),
                                    previous_style,
                                    current_literal,
                                )?);
                                current_style = Some(style);
                            }
                        } else {
                            current_style = Some(style);
                        }
                        current_literal = literal;
                        current_link = link;
                        current.push(ch);
                    }
                }
            }
        }
        if !current.is_empty() {
            out.push(style_group(current, current_style.unwrap(), current_literal)?);
        }
        let paragraph = &mut page.paragraphs_mut()[p_idx];
        paragraph.set_style(paragraph_base_style(&out));
        paragraph.set_content(out);
    }
    Ok(())
}

fn to_sf_character(c: ParagraphFinderCharacter) -> StylesAndFormulasCharacter {
    let payload = match c.payload().clone() {
        ParagraphFinderCharacterPayload::SourceGlyph {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
        } => StylesAndFormulasCharacterPayload::SourceGlyph {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
        },
        ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox } => {
            StylesAndFormulasCharacterPayload::SyntheticSpace { visual_bbox }
        }
    };
    c.into_styles_and_formulas(payload)
}

fn to_sf_curve(c: ParagraphFinderCurve) -> StylesAndFormulasCurve {
    c.into_styles_and_formulas()
}

fn to_sf_form(f: ParagraphFinderFormInstance) -> StylesAndFormulasFormInstance {
    f.into_styles_and_formulas()
}

pub fn process(
    config: &StylesAndFormulasConfig,
    mut document: ParagraphFinderIrDocument,
    context: &mut StageContext<'_>,
) -> Result<StylesAndFormulasIrDocument, StageError> {
    let raw_pages = std::mem::take(document.pages_mut());
    let total = raw_pages.len() as u64;
    let mut sf_pages = Vec::with_capacity(raw_pages.len());

    for mut pf_page in raw_pages {
        context.check_cancelled()?;
        let mut local_paras = std::mem::take(pf_page.paragraphs_mut())
            .into_iter()
            .map(|mut p| {
                let has_debug_id = match p.origin() {
                    ParagraphOrigin::DocumentText { debug_id, .. } => !debug_id.0.is_empty(),
                    ParagraphOrigin::ContentFilterHint { .. } => false,
                };
                let comps = std::mem::take(p.content_mut())
                    .into_iter()
                    .map(
                        |ParagraphFinderParagraphContent::Line { value }| LocalComposition::Line {
                            bounding_box: *value.bounding_box(),
                            characters: value.characters().clone(),
                        },
                    )
                    .collect();
                LocalParagraph {
                    source: p,
                    has_debug_id,
                    compositions: comps,
                }
            })
            .collect::<Vec<_>>();
        let mut curves = pf_page.curves().clone();
        let mut forms = pf_page.forms().clone();

        let source_rows = inline_graphics::source_rows(&local_paras);
        inline_graphics::assign(&pf_page, &mut local_paras, &mut forms, &mut curves)?;
        classify(&pf_page, document.fonts(), config, &mut local_paras, sf_pages.last())?;
        comma_formulas(&mut local_paras)?;
        merge_formulas(&mut local_paras)?;
        if !config.skip_formula_offset_calculation {
            offsets(&mut local_paras)?;
        }
        translatable(&mut local_paras)?;
        update_all(&mut local_paras)?;
        attach_math_rules(&mut local_paras, &mut curves, pf_page.layouts());
        let source_artwork = inline_graphics::unowned_inline_artwork(&pf_page, &source_rows, &forms, &curves);
        if config.remove_non_formula_lines {
            remove_lines(pf_page.layouts(), &local_paras, &source_artwork, &mut curves, config)?;
        }
        if !config.skip_formula_offset_calculation {
            offsets(&mut local_paras)?;
        }
        update_all(&mut local_paras)?;

        // Freeze finalized formulas into page-local FormulaPool (`F1`, line_id kept stage-local).
        let mut formula_pool = FormulaPool::new();
        let mut sf_paragraphs = Vec::with_capacity(local_paras.len());
        for (p, artwork) in local_paras.into_iter().zip(source_artwork) {
            let mut content = Vec::with_capacity(p.compositions.len());
            let mut compositions = p.compositions.into_iter().peekable();
            let mut continues_previous = false;
            while let Some(comp) = compositions.next() {
                match comp {
                    LocalComposition::Formula(f) => {
                        let continues_next = match compositions.peek() {
                            Some(LocalComposition::Formula(next)) => {
                                next.continues_graphic || continues_inline_formula(&f, next)?
                            }
                            _ => false,
                        };
                        let average = cmsy_average(&f.characters, &pf_page, document.fonts())
                            .filter(|(end, _)| f.curves.is_empty() && f.forms.is_empty()
                                && f.characters[*end..].iter().all(|g| g.is_synthetic_space()))
                            .map(|(_, value)| value);
                        let characters = f.characters.into_iter().map(to_sf_character).collect::<Vec<_>>();
                        let curves = f.curves.into_iter().map(to_sf_curve).collect::<Vec<_>>();
                        let forms = f.forms.into_iter().map(to_sf_form).collect::<Vec<_>>();
                        let expression = average.or_else(|| crate::translation::formula_text::read_expression_with_fonts(
                            &characters, &curves, &forms, &pf_page, document.fonts(),
                        ));
                        let formula = Formula {
                            bounding_box: f.bounding_box,
                            characters,
                            curves,
                            expression,
                            continues_previous,
                            forms,
                            x_offset: f.x_offset,
                            y_offset: f.y_offset,
                            x_advance: f.x_advance,
                            protection_reasons: f.protection_reasons,
                        };
                        let id: FormulaId = formula_pool.push(formula);
                        content.push(StylesAndFormulasParagraphContent::Formula { id });
                        continues_previous = continues_next;
                    }
                    LocalComposition::Line {
                        bounding_box,
                        characters,
                    } => {
                        let text = characters
                            .iter()
                            .map(|character| {
                                character.char_unicode_cow().unwrap_or_default().into_owned()
                            })
                            .collect::<String>();
                        let literal_reference = characters
                            .first()
                            .and_then(|character| *character.link_anchor_id())
                            .is_some_and(|anchor| {
                                characters.iter().all(|character| {
                                    *character.link_anchor_id() == Some(anchor)
                                }) && text.chars().any(|character| character.is_ascii_digit())
                                    && text.chars().all(|character| {
                                        character.is_ascii_digit()
                                            || character.is_whitespace()
                                            || "[]()–—-.,;".contains(character)
                                    })
                            });
                        let placeholder_style =
                            characters.first().map(|c| *c.style()).unwrap_or(StyleId(0));
                        let sf_chars = characters.into_iter().map(to_sf_character).collect();
                        content.push(StylesAndFormulasParagraphContent::StyledSourceText {
                            value: StylesAndFormulasStyledSourceText::new(
                                literal_reference,
                                bounding_box,
                                placeholder_style,
                                sf_chars,
                            ),
                        });
                    }
                }
            }
            sf_paragraphs.push(p.source.into_styles_and_formulas(content, artwork));
        }

        let xobjects = pf_page
            .xobjects()
            .iter()
            .cloned()
            .map(babeldoc_ir::ParagraphFinderFormXobject::into_styles_and_formulas)
            .collect();
        let layouts = std::mem::take(pf_page.layouts_mut())
            .into_iter()
            .map(babeldoc_ir::ParagraphFinderLayoutRegion::into_styles_and_formulas)
            .collect();
        let debug_rectangles = std::mem::take(pf_page.debug_rectangles_mut())
            .into_iter()
            .map(babeldoc_ir::ParagraphFinderDebugRectangle::into_styles_and_formulas)
            .collect();
        let debug_labels = pf_page
            .debug_labels()
            .iter()
            .cloned()
            .map(babeldoc_ir::ParagraphFinderDebugLabel::into_styles_and_formulas)
            .collect();
        let ungrouped_characters = std::mem::take(pf_page.ungrouped_characters_mut())
            .into_iter()
            .map(to_sf_character)
            .collect();
        let sf_curves = curves.into_iter().map(to_sf_curve).collect();
        let sf_forms = forms.into_iter().map(to_sf_form).collect();

        let mut sf_page = pf_page.into_styles_and_formulas(
            xobjects,
            formula_pool,
            layouts,
            debug_rectangles,
            debug_labels,
            sf_paragraphs,
            ungrouped_characters,
            sf_curves,
            sf_forms,
        );

        run_styles(&mut sf_page, document.graphic_states(), document.graphic_ops())?;
        sf_pages.push(sf_page);
        context.report_progress(1, Some(total))?;
    }

    Ok(document.into_styles_and_formulas(sf_pages))
}

#[cfg(test)]
mod layout_regression_tests {
    use babeldoc_ir::{
        BoundingBox, CharacterStyle, ClipId, ClipNode, ClipPool, CurveKind, CtmId,
        GraphicStateId,
        ParagraphFinderCharacter,
        ParagraphFinderCharacterPayload, RenderOrder, RenderScope, SourceRenderMode,
        SourceVisibilitySignals, StylePool, UnicodeDecodeStatus, PathOp, Point2D, PdfMatrix,
    };
    use super::{extend_inline_protection, flat_curve_formula_score, flat_curve_overlaps_composition};

    #[test]
    fn zero_height_fraction_bar_is_matched_to_its_formula() {
        let formula = BoundingBox {
            x: 10.0,
            y: 8.0,
            x2: 30.0,
            y2: 34.0,
        };
        let fraction_bar = BoundingBox {
            x: 11.0,
            y: 20.0,
            x2: 29.0,
            y2: 20.0,
        };
        assert!(flat_curve_formula_score(&fraction_bar, &formula).is_some());
    }

    #[test]
    fn zero_height_rules_only_overlap_nearby_text_compositions() {
        let composition = BoundingBox {
            x: 10.0,
            y: 10.0,
            x2: 30.0,
            y2: 20.0,
        };
        let underline = BoundingBox {
            x: 10.5,
            y: 9.5,
            x2: 29.0,
            y2: 9.5,
        };
        let distant_rule = BoundingBox {
            x: 10.5,
            y: 30.0,
            x2: 29.0,
            y2: 30.0,
        };
        let oversized_rule = BoundingBox {
            x: 0.0,
            y: 9.5,
            x2: 40.0,
            y2: 9.5,
        };
        assert!(flat_curve_overlaps_composition(&underline, &composition));
        assert!(!flat_curve_overlaps_composition(
            &distant_rule,
            &composition
        ));
        assert!(!flat_curve_overlaps_composition(
            &oversized_rule,
            &composition
        ));
    }

    fn rectangle_clip(pool: &mut ClipPool, x: f64, y: f64, x2: f64, y2: f64, parent: Option<ClipId>) -> ClipId {
        pool.push(ClipNode {
            parent,
            path: vec![
                PathOp::MoveTo(Point2D { x, y }),
                PathOp::LineTo(Point2D { x: x2, y }),
                PathOp::LineTo(Point2D { x: x2, y: y2 }),
                PathOp::LineTo(Point2D { x, y: y2 }),
                PathOp::ClosePath,
            ],
            ctm: PdfMatrix { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: 0.0, f: 0.0 },
            evenodd: false,
        })
    }

    fn fraction_bar(clip: Option<ClipId>, x: f64, y: f64, x2: f64) -> babeldoc_ir::ParagraphFinderCurve {
        babeldoc_ir::ParagraphFinderCurve::new(
            BoundingBox { x, y, x2, y2: y },
            GraphicStateId(0),
            clip,
            RenderScope::PageMainStream,
            RenderOrder::Original { order: 29, sub: 0 },
            CtmId(0),
            CurveKind::Path {
                fill_background: false,
                stroke_path: true,
                evenodd: false,
                primitive_rect: None,
                segments: vec![
                    PathOp::MoveTo(Point2D { x, y }),
                    PathOp::LineTo(Point2D { x: x2, y }),
                ],
                render_in_normal_mode: true,
            },
        )
    }

    #[test]
    fn clipped_fraction_keeps_its_expression_and_original_clip() {
        use super::*;
        let (styles, mut characters) = make_line("x5");
        for (glyph, bottom) in characters.iter_mut().zip([2., -9.]) {
            let bounds = BoundingBox { x: 2., y: bottom, x2: 8., y2: bottom + 7. };
            glyph.set_bounding_box(bounds);
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() {
                *visual_bbox = bounds;
            }
        }
        let mut clips = ClipPool::new();
        let full = rectangle_clip(&mut clips, -1., -1., 11., 1., None);
        let partial = rectangle_clip(&mut clips, 3., -1., 6., 1., None);
        let outside = rectangle_clip(&mut clips, 20., -1., 30., 1., None);
        let hidden = rectangle_clip(&mut clips, -1., -1., 11., 1., Some(outside));
        for clip in [None, Some(full), Some(partial), Some(hidden)] {
            let bar = fraction_bar(clip, 2., 0., 8.);
            let paragraphs = classify_sample_paragraphs(styles.clone(), vec![characters.clone()], vec![bar], "plain text");
            let [LocalComposition::Formula(f)] = paragraphs[0].compositions.as_slice()
                else { panic!("fraction was split for {clip:?}") };
            let glyphs = f.characters.iter().cloned().map(to_sf_character).collect::<Vec<_>>();
            let curves = f.curves.iter().cloned().map(to_sf_curve).collect::<Vec<_>>();
            let expression = crate::translation::formula_text::read_expression(&glyphs, &curves, &[], &styles);
            assert_eq!(expression.as_deref(), Some("(x)/(5)"), "{clip:?}");
            assert_eq!(curves.len(), 1);
            assert_eq!(*curves[0].clip(), clip);
        }
    }

    fn make_line(text: &str) -> (StylePool, Vec<ParagraphFinderCharacter>) {
        let mut styles = StylePool::new();
        let style = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0),
            font_key: Some("CMR10".to_owned()),
            font_size: Some(10.0),
        });
        let characters = text
            .chars()
            .enumerate()
            .map(|(index, character)| {
                let bounds = BoundingBox {
                    x: index as f64,
                    y: 0.0,
                    x2: index as f64 + 1.0,
                    y2: 10.0,
                };
                ParagraphFinderCharacter::new(
                    None,
                    None,
                    style,
                    bounds,
                    RenderOrder::Original {
                        order: index as i64,
                        sub: 0,
                    },
                    1.0,
                    false,
                    None,
                    false,
                    None,
                    ParagraphFinderCharacterPayload::SourceGlyph {
                        cid: index as i64,
                        decode: UnicodeDecodeStatus::Decoded {
                            text: character.to_string(),
                        },
                        visual_bbox: bounds,
                        scope: RenderScope::PageMainStream,
                        render_mode: SourceRenderMode::Fill,
                        visibility: SourceVisibilitySignals {
                            ca_zero: false,
                            white_text: false,
                            clipped: false,
                            occluded_by_bg: false,
                        },
                    },
                )
            })
            .collect::<Vec<_>>();
        (styles, characters)
    }

    #[test]
    fn printed_url_must_match_its_uri_across_annotations() {
        let line = |text: &str, id: i64| {
            let (_, mut characters) = make_line(text);
            for ch in &mut characters { ch.set_link_anchor_id(Some(id)); }
            // The printed run may extend past the rounded annotation edge.
            characters.last_mut().unwrap().set_link_anchor_id(None);
            super::LocalComposition::Line { bounding_box: *characters[0].bounding_box(), characters }
        };
        let uri = "https://example.org/paper-a".to_owned();
        let uris = [(1, uri.clone()), (2, uri), (3, "https://journal.example.org/".into())].into();
        let prefix = "h t t p s : / / exa\u{200b}mple.org/pa";
        let lines = [line(prefix, 1), line("per-a.", 2), line("Journal of History", 3)];
        let ranges = super::linked_url_ranges(&lines, &uris);
        assert_eq!(ranges[0], [0..prefix.chars().count()]);
        assert_eq!(ranges[1], [0..5]);
        assert!(ranges[2].is_empty());
        let other = [line("https://example.org/pa", 1), line("Journal of History", 3)];
        assert!(super::linked_url_ranges(&other, &uris).iter().all(Vec::is_empty));
    }

    #[test]
    fn printed_doi_follows_its_resolver_across_lines_without_freezing_a_linked_title() {
        let line = |text: &str, anchor| {
            let (_, mut characters) = make_line(text);
            for glyph in &mut characters { glyph.set_link_anchor_id(Some(anchor)); }
            super::LocalComposition::Line { bounding_box: *characters[0].bounding_box(), characters }
        };
        for resolver in ["https://doi.org/", "http://dx.doi.org/"] {
            let uri = format!("{resolver}10.45678/alpha.42-B");
            let uris = [(31, uri.clone()), (87, uri.clone()), (103, uri.clone())].into();
            let lines = [line("Title of the linked paper", 31), line("doi:10.45678/", 87), line("alpha.42-B (2025).", 103)];
            let ranges = super::linked_url_ranges(&lines, &uris);
            assert!(ranges[0].is_empty());
            assert_eq!(ranges[1], [4..13]);
            assert_eq!(ranges[2], [0..10]);
            let full = [line(&uri, 31)];
            assert_eq!(super::linked_url_ranges(&full, &uris)[0], [0..uri.len()]);
            let different = [line("doi:10.45678/", 87), line("alpha.41-B", 103)];
            assert!(super::linked_url_ranges(&different, &uris).iter().all(Vec::is_empty));
        }
    }

    #[test]
    fn words_with_connectors_need_structural_evidence_to_be_code() {
        for (text, expected) in [
            ("The CNN Model and dense layer with Softmax activation.", vec![]),
            ("Results_and_discussion. The output_layer.", vec![]),
            ("The CNN_Model.", vec![]),
            ("A layer (Dense_3) with Softmax.", vec!["3"]),
            ("The file name (e.g., IMG_1550_9) is a label.", vec!["IMG_1550_9"]),
            ("Use random_state = 42 for the split.", vec!["random_state = 42"]),
            ("A method termed CNN_Model. Compare CNN_Model with the CNN model.", vec![]),
            ("The RNN_Architecture uses a second block (Conv_7).", vec!["7"]),
            ("Use the parameter batch_size and the identifier user_name.", vec![]),
            ("Use `output_layer` and `attention_head`.", vec!["`output_layer`", "`attention_head`"]),
            ("A caption with Sample_2 and Results_summary.", vec!["2"]),
            ("Compare (Output_12) and Port_30 in a 1-dimensional array.", vec!["12", "30", "1"]),
            ("The feature x_i is an input.", vec!["x_i"]),
            ("Open raw_data.csv or log_45_6.tar.gz.", vec!["raw_data.csv", "log_45_6.tar.gz"]),
            ("Pass --max_depth and --batch_size=16 to the program.", vec!["--max_depth", "--batch_size=16"]),
            ("Set learning_rate to 0.01.", vec!["0.01"]),
            ("Set learning_rate to a suitable value.", vec![]),
            ("Use the identifier data__value.", vec![]),
        ] {
            let (styles, chars) = make_line(text);
            assert_eq!(protected_objects(styles, chars), expected, "{text}");
        }
    }

    #[test]
    fn low_ink_alone_does_not_turn_prose_into_math_or_freeze_connectives() {
        for text in ["Review the training_data and ABC_Network.", "Use field cloud_depth and parameter ocean_flow.",
            "Read _prefix and suffix_ with a double__gap.", "Use charge-coupled sensors or air-cooled devices.",
            "The variable Lower_Bound and the path Rain_Forest are discussed."] {
            let (styles, mut chars) = make_line(text);
            for ch in &mut chars {
                if let ParagraphFinderCharacterPayload::SourceGlyph {
                    decode: UnicodeDecodeStatus::Decoded { text }, visual_bbox, ..
                } = ch.payload_mut() && (text == "_" || text == "-") {
                    visual_bbox.y = -2.;
                    visual_bbox.y2 = -1.;
                }
            }
            assert_eq!(protected_objects(styles, chars), Vec::<String>::new(), "{text}");
        }
        let (styles, chars) = make_line("1.5, and12.4");
        let mut protect = vec![true; chars.len()];
        let mut reasons = vec![vec![super::FormulaProtectionReason::FormulaFont]; chars.len()];
        extend_inline_protection(&chars, &mut protect, &vec![false; chars.len()], &styles, false, false, &[], &mut reasons);
        assert_eq!(&protect[5..8], &[false; 3]);
        assert!(protect[8..].iter().all(|p| *p));
        assert!(reasons[5..8].iter().all(Vec::is_empty));
    }

    #[test]
    fn prose_between_numbers_and_method_names_stays_translatable() {
        for (text, expected) in [
            ("Use Runge–Kutta(4, 5) to solve it.", vec!["(4, 5)"]),
            ("A solution of f(x, y) with sin(x).", vec!["f(x, y)", "sin(x)"]),
            ("Values are 24.2598, and12.4486 for each group.", vec!["24.2598", "12.4486"]),
        ] {
            let (styles, chars) = make_line(text);
            assert_eq!(protected_objects(styles, chars), expected, "{text}");
        }
    }

    #[test]
    fn underscore_protection_requires_contiguous_baseline_glyphs() {
        for text in ["Alpha _ Beta", "Alpha__Beta", "Alpha_", "_Beta", "x_(i)"] {
            let (styles, chars) = make_line(text);
            let kept = protected_objects(styles, chars);
            assert!(!kept.iter().any(|s| s.contains("Alpha") || s.contains("Beta")), "{text}");
        }
        let (styles, chars) = make_line("Alpha_Beta = 5");
        assert_eq!(protected_objects(styles, chars), ["Alpha_Beta = 5"]);
        for change in 0..3 {
            let (styles, mut chars) = make_line("Alpha_Beta = 5");
            match change {
                0 => { let b = *chars[6].bounding_box(); chars[6].set_bounding_box(BoundingBox { y: -2., y2: 8., ..b }); },
                1 => { let b = *chars[5].bounding_box(); chars[5].set_bounding_box(BoundingBox { x: 12., x2: 13., ..b }); },
                _ => chars[6].set_link_anchor_id(Some(42)),
            }
            assert!(!protected_objects(styles, chars).iter().any(|s| s.contains("Alpha_Beta")), "case {change}");
        }
    }

    #[test]
    fn caption_and_line_initial_references_leave_sentence_punctuation_in_prose() {
        for (text, role, value) in [
            ("Table 1. The model.", "table_caption", "1"),
            ("Figure 3.", "plain text", "3"),
            ("Fig. 2.4. A sample", "figure_caption", "2.4"),
            ("Table IV. Results", "table_caption", "IV"),
            ("Figure 3(c). Example", "figure_caption", "3(c)"),
            ("Corollary 3.7.1. A statement", "plain text", "3.7.1"),
        ] {
            let (styles, chars) = make_line(text);
            assert_eq!(protected_in_paragraph(styles, vec![chars], role), [value], "{text}");
        }
    }

    #[test]
    fn mixed_identifiers_in_titles_and_prose_preserve_the_name_without_freezing_other_words() {
        for (bibliography, text, expected) in [
            (true, "River15maps: A survey with UV2graph and Arc4Lab.", "River15maps|UV2graph|Arc4Lab"),
            (true, "Ordinary7words in a sentence and the 16th edition of Fig2B.", ""),
            (true, "A 2D image and 4d shapes. In 3DV, 2023a.", "2D|4d|3DV"),
            (true, "Fiber at 1550nm. Journal A17-B, e4521, 76542Q (2018d).", ""),
            (false, "Compare UV2graph and Arc4Lab with a model.", "UV2graph|Arc4Lab"),
            (false, "Shown in Fig2B for 10 samples and12.4486 trials.", "2B|10|12.4486"),
            (false, "Dens1ty of99.63% at20K In30V.", "99.63%|20K|30V"),
        ] {
            let (styles, characters) = make_line(text);
            let mut protected = vec![false; characters.len()];
            extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
                &styles, bibliography, false, &[], &mut vec![Vec::new(); characters.len()]);
            let marked: String = text.chars().zip(protected)
                .map(|(glyph, keep)| if keep { glyph } else { '|' }).collect();
            let spans = marked.split('|').filter(|span| !span.is_empty()).collect::<Vec<_>>();
            assert_eq!(spans.join("|"), expected, "{text}");
        }
    }

    #[test]
    fn a_number_inside_a_continuous_word_is_not_a_separate_formula() {
        for name in ["best1bin", "quill742beam", "mesh42to7grid", "Dens1ty", "word2Vec"] {
            let (styles, chars) = make_line(&format!("Use {name} with 12 samples and 10nm."));
            assert_eq!(protected_objects(styles, chars), ["12", "10nm"], "{name}");
        }
        let (styles, mut chars) = make_line("Read leaf12notes.");
        for glyph in &mut chars["Read leaf".len()..] {
            let b = *glyph.bounding_box();
            let shifted = BoundingBox { x: b.x + 3., x2: b.x2 + 3., ..b };
            glyph.set_bounding_box(shifted);
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() {
                *visual_bbox = shifted;
            }
        }
        assert_eq!(protected_objects(styles, chars), ["12"]);
        let (styles, chars) = make_line("Read version 12.7 and 10nm at https://example.org/flux27band.");
        assert_eq!(protected_objects(styles, chars), ["12.7", "10nm", "https://example.org/flux27band"]);
    }

    #[test]
    fn a_script_link_or_break_does_not_establish_word_continuity() {
        let text = "Use the best1bin strategy.";
        let start = text.find("best1bin").unwrap();
        let digit = start + 4;
        for case in ["rise", "script", "linked digit", "linked word", "bibliography"] {
            let (mut styles, mut chars) = make_line(text);
            let bounds = *chars[digit].bounding_box();
            match case {
                "rise" => chars[digit].set_bounding_box(BoundingBox { y: 2., y2: 12., ..bounds }),
                "script" => chars[digit].set_style(styles.push(CharacterStyle {
                    graphic_state: GraphicStateId(0), font_key: Some("CMR7".into()), font_size: Some(7.),
                })),
                "linked digit" => chars[digit].set_link_anchor_id(Some(7)),
                "linked word" => for glyph in &mut chars[start..start + 8] { glyph.set_link_anchor_id(Some(7)); },
                _ => (),
            }
            let role = if case == "bibliography" { "reference_entry:9:0" } else { "plain text" };
            let kept = protected_in_paragraph(styles, vec![chars], role);
            assert!(!kept.iter().any(|part| part.contains("best1bin")), "{case} in {kept:?}");
            if case != "bibliography" { assert!(kept.iter().any(|part| part.contains('1')), "{case} in {kept:?}"); }
        }
        let (styles, first) = make_line("Use the best1");
        let (_, second) = make_line("bin strategy.");
        assert!(!protected_in_paragraph(styles, vec![first, second], "plain text").iter()
            .any(|part| part.contains("best1bin")));
    }

    #[test]
    fn reference_identifiers_show_dimensions_and_conference_names_to_the_model() {
        for name in ["1D", "3d", "4D", "3DV", "2DNet"] {
            assert!(super::is_named_identifier(name), "{name}");
        }
        for field in ["2023d", "2022a", "87321G", "e5431", "10km", "12th", "Fig3B"] {
            assert!(!super::is_named_identifier(field), "{field}");
        }
    }

    #[test]
    fn a_footnote_between_words_does_not_create_an_identifier() {
        let text = "Observations2Before analysis.";
        let (styles, characters) = make_line(text);
        let scripts = text.chars().map(|glyph| glyph == '2').collect::<Vec<_>>();
        for bibliography in [false, true] {
            let mut protected = scripts.clone();
            extend_inline_protection(&characters, &mut protected, &scripts,
                &styles, bibliography, false, &[], &mut vec![Vec::new(); characters.len()]);
            assert_eq!(protected, scripts);
        }
    }

    #[test]
    fn panel_letters_are_literal_only_in_captions() {
        let text = "(a) a river; b) a delta (data) （C）";
        for (role, expected) in [("figure_caption", "(a)b)（C）"), ("plain text", "")] {
            let (styles, characters) = make_line(text);
            assert_eq!(protected_in_paragraph(styles, vec![characters], role).concat(), expected);
        }
    }

    #[test]
    fn caption_panels_keep_both_ends_and_their_printed_primes() {
        let text = "Images (a), (a′), (a′′), (a–c), (a′–c′), (a′′–c′′) and (D″–F″, h) show g(r,s).";
        let (styles, chars) = make_line(text);
        assert_eq!(protected_in_paragraph(styles, vec![chars], "figure_caption"),
            ["(a)", "(a′)", "(a′′)", "(a–c)", "(a′–c′)", "(a′′–c′′)", "(D″–F″, h)", "g(r,s)"]);
        for text in ["Plot f(a–c) separately.", "The delay (t) = 16 ms.", "Use (x + y) as the argument."] {
            assert!(super::caption_panel_labels(text).is_empty(), "{text}");
        }
    }

    #[test]
    fn one_condition_can_be_explanatory_quoted_or_mathematical() {
        for name in ["x", "xx", "X", "rate", "RATE", "SNR", "Error"] {
            for op in ["<", "<=", "≤", "≠", ">=", "≥", "=", "!="] {
                for space in ["", " "] {
                    let relation = format!("{name}{space}{op}{space}0");
                    let (styles, chars) = make_line(&format!("If {relation}, print \"{relation}\"."));
                    assert_eq!(protected_objects(styles, chars), ["0", &relation], "{relation}");
                    let (styles, chars) = make_line(&relation);
                    assert_eq!(protected_objects(styles, chars), [relation]);
                }
            }
        }
        for expression in ["0 < rate < 1", "0 < x < 1", "x₁ < 0", "x² < 0", "f(x) < 0", "x + y = 2"] {
            let (styles, chars) = make_line(&format!("The proof uses {expression} throughout."));
            assert_eq!(protected_objects(styles, chars), [expression]);
        }
        let (styles, mut chars) = make_line("If x < 0, stop.");
        for glyph in &mut chars[3..8] { glyph.set_formula_layout_id(Some(babeldoc_ir::LayoutId(2))); }
        assert_eq!(protected_objects(styles, chars), ["x < 0"]);
    }

    #[test]
    fn standalone_assignment_keeps_named_operands_in_one_formula() {
        for expression in ["counter = counter + 1", "total=subtotal+delta", "output = input",
            "next_2 = prior_1 − 2.5e-3", "rate = 2 + 3", "R = f(x)"] {
            let (styles, chars) = make_line(expression);
            assert_eq!(protected_objects(styles, chars), [expression], "{expression}");
        }
    }

    #[test]
    fn standalone_assignment_does_not_capture_instructions_or_wrapped_prose() {
        for text in ["Set rate = 2 + 3.", "Initialize counter = 0", "Set counter = counter + 1",
            "counter = counter + 1 then stop", "If loss < tolerance, stop."] {
            let (styles, chars) = make_line(text);
            let spans = protected_in_paragraph(styles, vec![chars], "algorithm_step");
            assert!(!spans.join("").contains(char::is_alphabetic), "{text}: {spans:?}");
        }
        let (styles, prefix) = make_line("Set");
        let (_, tail) = make_line("rate = 2 + 3");
        let spans = protected_in_paragraph(styles, vec![prefix, tail], "plain text");
        assert!(!spans.join("").contains("rate"), "{spans:?}");
    }

    #[test]
    fn standalone_assignment_respects_existing_boxes_links_and_captions() {
        let (styles, mut chars) = make_line("output = input");
        assert_eq!(protected_in_paragraph(styles.clone(), vec![chars.clone()], "figure_caption"), ["="]);
        chars[0].set_link_anchor_id(Some(7));
        assert_eq!(protected_objects(styles.clone(), chars.clone()), ["="]);
        chars[0].set_link_anchor_id(None);
        chars[7].set_formula_layout_id(Some(babeldoc_ir::LayoutId(3)));
        assert_eq!(protected_objects(styles, chars), ["="]);
    }

    #[test]
    fn prose_relations_follow_sentences_across_physical_lines() {
        for (text, expected) in [
            ("Images taken with reference wavelength (λ) = 1500 nm.", "(λ) = 1500 nm"),
            ("Stop when the current loss < tolerance.", ""),
            ("Stop when the current x < 0.", "0"),
            ("The measured temperature = 20 ± 1 °C.", "20 ± 1 °C"),
            ("The wavelength = 1450–1500 nm.", "1450–1500 nm"),
            ("The wall has thickness t = 1120 nm.", "t = 1120 nm"),
            ("Stop if speed <= 3.5 m/s.", "3.5 m/s"),
            ("Allow a ±1 °C deviation.", "±1 °C"),
            ("Allow a ± 1 °C deviation.", "± 1 °C"),
            ("We trained a subset (with validation split = 0.15).", "0.15"),
            ("Selected data (where average error < 0.02) are shown.", "0.02"),
            ("Set (s = 2, t = 9), then compare.", "(s = 2, t = 9)"),
            ("The expression a ± b is unchanged.", "a ± b"),
            ("Consider the following relation. x < 0", "x < 0"),
        ] {
            let (styles, chars) = make_line(text);
            assert_eq!(protected_objects(styles.clone(), chars.clone()).join("|"), expected, "{text}");
            if !text.contains(super::RELATION_SIGNS) { continue; }
            for (i, _) in text.chars().enumerate().filter(|(_, c)| *c == ' ') {
                // A value physically split in two has two source fragments. Check their
                // original glyphs independently, without joining them into one tag.
                let split = text.char_indices().nth(i).unwrap().0;
                let start = text.find(expected).unwrap();
                if expected.starts_with('(') && expected.ends_with(')')
                    && (start..start + expected.len()).contains(&split) { continue; }
                let rows = vec![chars[..i].to_vec(), chars[i+1..].to_vec()];
                let parts = protected_in_paragraph(styles.clone(), rows, "plain text");
                assert_eq!(parts.join(" "), expected, "{text} at {i}");
            }
        }
    }

    #[test]
    fn a_partial_layout_box_limits_inference_to_the_original_glyphs() {
        for (span, expected) in [(5..6, "x"), (7..8, "<"), (9..10, "0"), (5..10, "x < 0")] {
            let (styles, mut chars) = make_line("When x < 0, stop.");
            for c in &mut chars[span] { c.set_formula_layout_id(Some(babeldoc_ir::LayoutId(3))); }
            assert_eq!(protected_objects(styles, chars), [expected]);
        }
    }

    #[test]
    fn font_switches_and_wrapping_keep_styled_comparisons_intact() {
        for op in ["!=", "<=", ">="] {
            let expr = format!("b {op} 6");
            let text = format!("The Python test {expr} returns a Boolean.");
            let (mut styles, mut chars) = make_line(&text);
            let italic = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Italic".into()), font_size: Some(10.),
            });
            chars[text.find(&expr).unwrap()].set_style(italic);
            assert_eq!(protected_objects(styles, chars), [expr]);
        }
        let (mut styles, mut chars) = make_line("If speed <= 25 m/s, continue.");
        let italic = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Italic".into()), font_size: Some(10.),
        });
        for glyph in &mut chars[3..8] { glyph.set_style(italic); }
        assert_eq!(protected_objects(styles, chars), ["25 m/s"]);
    }

    #[test]
    fn font_switches_and_wrapping_preserve_measured_assignments() {
        for (text, expected) in [
            ("When b =6 μm, the mode is cut off.", "b =6 μm"),
            ("The loss at R = 14 cm is small.", "R = 14 cm"),
            ("The core has a = 8 μm and b = 6.2 μm.", "a = 8 μm|b = 6.2 μm"),
            ("The delay (τ) = 2.5 ms was measured.", "(τ) = 2.5 ms"),
            ("Repeat when k = 4 and v = 3 m/s.", "4|v = 3 m/s"),
        ] {
            let (mut styles, mut chars) = make_line(text);
            let variable = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Italic".into()), font_size: Some(10.),
            });
            let symbol = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("SymbolSubset".into()), font_size: Some(10.),
            });
            for (i, c) in text.chars().enumerate() {
                if c == '=' {
                    let index = if text.chars().nth(i - 2) == Some(')') { i - 3 } else { i - 2 };
                    chars[index].set_style(variable);
                    chars[i].set_style(symbol);
                }
            }
            assert_eq!(protected_objects(styles.clone(), chars.clone()).join("|"), expected, "{text}");
            for (i, _) in text.chars().enumerate().filter(|(_, c)| *c == ' ') {
                let lines = vec![chars[..i].to_vec(), chars[i+1..].to_vec()];
                let parts = protected_in_paragraph(styles.clone(), lines, "plain text");
                assert_eq!(parts.join(" "), expected.replace('|', " "), "{text} at {i}");
            }
        }
    }

    #[test]
    fn measured_values_respect_prose_conditions_and_variable_boundaries() {
        for (text, expected) in [
            ("When speed = 4.5 m/s and frequency > 60 Hz, stop.", "4.5 m/s|60 Hz"),
            ("Set P=−3.25dBm and f = 2.4 GHz.", "P=−3.25dBm|f = 2.4 GHz"),
            ("Use τ=3ms and λ = 0.42 µm.", "τ=3ms|λ = 0.42 µm"),
            ("Use thickness (h) = 0.8 ± 0.1 mm.", "(h) = 0.8 ± 0.1 mm"),
            ("Stop if pressure (p) ≤ 7 kPa.", "(p)|7 kPa"),
            ("If the ratio (r) = 0.3, repeat.", "(r)|0.3"),
            ("If x = 4 or y < 5, stop.", "4|5"),
            ("Accept when k = 2 models or t = 3 samples.", "2|3"),
            ("Delay = 32 ms.", "32 ms"),
            ("Thickness (d) = 12 µm.", "(d) = 12 µm"),
        ] {
            let (styles, chars) = make_line(text);
            assert_eq!(protected_objects(styles, chars).join("|"), expected, "{text}");
        }
    }

    #[test]
    fn wrapped_measurements_keep_exact_physical_fragments() {
        for (first, second, expected) in [
            ("Measure h =", "4.2 mm at each point.", ["h =", "4.2 mm"]),
            ("Measure h = 4.2", "mm at each point.", ["h = 4.2", "mm"]),
            ("The delay (τ)", "= 20 ms was recorded.", ["(τ)", "= 20 ms"]),
            ("Use τ = 1.6", "ms for this run.", ["τ = 1.6", "ms"]),
            ("If speed < 12", "m/s, repeat.", ["12", "m/s"]),
            ("The loss remains below 1", "dB/km for each sample.", ["1", "dB/km"]),
            ("Measure at 3.25  ", "  µm before heating.", ["3.25", "µm"]),
            ("The response was 5.4", "nm/RIU at room temperature.", ["5.4", "nm/RIU"]),
            ("Measure at 24", "GHz, then repeat.", ["24", "GHz"]),
            ("Use a speed of 15 m/", "s during the run.", ["15 m/", "s"]),
        ] {
            let (styles, head) = make_line(first);
            let (_, tail) = make_line(second);
            assert_eq!(protected_in_paragraph(styles, vec![head, tail], "plain text"), expected, "{first} / {second}");
        }
    }

    #[test]
    fn wrapped_units_keep_mixed_fonts_and_neighboring_prose_separate() {
        use super::{LocalComposition, formula_text, translatable};
        let (mut styles, head) = make_line("The range extends from ~1.38");
        let (_, mut tail) = make_line("μm to 1.62 μm. Further measurements follow.");
        tail[0].set_style(styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("SymbolSubset".into()), font_size: Some(10.),
        }));
        let original_unit = tail[..2].to_vec();
        let mut paragraphs = classify_sample_page(styles, vec![vec![head, tail]], vec![], "plain text", None);
        translatable(&mut paragraphs).unwrap();
        let formulas = paragraphs[0].compositions.iter().filter_map(|part| match part {
            LocalComposition::Formula(formula) => Some(&formula.characters),
            LocalComposition::Line { .. } => None,
        }).collect::<Vec<_>>();
        let values = formulas.iter().map(|chars| formula_text(chars).unwrap()).collect::<Vec<_>>();
        assert_eq!(values, ["~1.38", "μm", "1.62 μm"]);
        assert_eq!(formulas[1], &original_unit);
    }

    #[test]
    fn wrapped_units_leave_conditions_words_and_caption_labels_independent() {
        for (first, second, role, expected) in [
            ("If x < 3", "samples remain, stop.", "plain text", "3"),
            ("Compare 5", "models under load.", "plain text", "5"),
            ("Measure 3", "milliseconds later.", "plain text", "3"),
            ("Repeat step 2.", "A new run follows.", "plain text", "2"),
            ("Figure 2", "A comparison of the results.", "figure_caption", "2"),
            ("Images (a) taken at 2", "ms and (b) after heating.", "figure_caption", "(a)|2|ms|(b)"),
        ] {
            let (styles, head) = make_line(first);
            let (_, tail) = make_line(second);
            let parts = protected_in_paragraph(styles, vec![head, tail], role);
            assert_eq!(parts.join("|"), expected, "{first} / {second}");
        }
    }

    #[test]
    fn prose_relations_keep_measurements_and_leave_named_labels_translatable() {
        for (text, expected) in [
            ("rate = 0.001, batch size = 20, and beta value = 0.9.", "0.001|20|0.9"),
            ("The reference wavelength (λ) = 1500 nm.", "(λ) = 1500 nm"),
            ("The run (with mean = 4, deviation = 0.3) finished.", "4|0.3"),
            ("The SNR = 10 dB and the amplitude = ±0.5.", "10 dB|±0.5"),
            ("The offset = ± 0.25 V.", "± 0.25 V"),
            ("The threshold = 1.5 × 10⁻³ was used.", "1.5 × 10⁻³"),
            ("A delay (t)=16ms, distance=−2.75 mm and speed <= 0.25 m/s.", "(t)=16ms|−2.75 mm|0.25 m/s"),
            ("Accept batches with loss ≤ 1.25e−3 or error < 0.01.", "1.25e−3|0.01"),
            ("The tolerance = 1.5e\u{ad}3 or 1.5e-3.", "1.5e\u{ad}3|1.5e-3"),
            ("A charge\u{ad}coupled device needs a time-of-flight sensor.", ""),
            ("The reference wavelength = 1500 nm was used.", "1500 nm"),
            ("Use intensity≥-0.2 and count=1,024.", "-0.2|1,024"),
            ("When x = 1550 nm, use g(t) = 4 and x_i = 3.", "x = 1550 nm|g(t) = 4|x_i = 3"),
            ("If x < 0, stop. Otherwise check 0 ≤ t < 10.", "0|0 ≤ t < 10"),
            ("Use random_state = 42 or --max_depth=16.", "random_state = 42|--max_depth=16"),
            ("Use \u{ad}\u{ad}buffer_limit=8 for this run.", "\u{ad}\u{ad}buffer_limit=8"),
        ] {
            let (styles, chars) = make_line(text);
            assert_eq!(protected_objects(styles, chars).join("|"), expected, "{text}");
        }
        let (styles, mut chars) = make_line("Check speed = 20 mm before continuing.");
        for glyph in &mut chars[6..19] { glyph.set_formula_layout_id(Some(babeldoc_ir::LayoutId(2))); }
        assert_eq!(protected_objects(styles, chars), ["speed = 20 mm"]);
    }

    #[test]
    fn caption_labels_respect_parentheses_across_lines_and_keep_function_arguments() {
        for (head, tail, variable) in [
            ("Compare (c, d) with (higher ", "q) using g(r,s).", "q"),
            ("Compare (c, d) with ", "(smaller z) using g(r,s).", "z"),
        ] {
            let (styles, mut characters) = make_line(&format!("{head}{tail}"));
            let mut second_line = characters.split_off(head.len());
            second_line[tail.find(variable).unwrap()].set_formula_layout_id(Some(babeldoc_ir::LayoutId(1)));
            let protected = protected_in_paragraph(styles, vec![characters, second_line], "figure_caption");
            assert_eq!(protected, ["(c, d)", variable, "g(r,s)"]);
        }
    }

    #[test]
    fn list_prefix_protection_keeps_every_word_available_for_translation() {
        for (text, expected) in [
            ("[7]Inspect", "[7]"), ("①Inspect", "①"), ("（二）分析数据", "（二）"),
            ("•second step", "•"), ("Inspect the sensor", ""), ("  (iv) Record", "(iv)"),
        ] {
            let (styles, characters) = make_line(text);
            let mut protected = vec![false; characters.len()];
            let mut protections = vec![Vec::new(); characters.len()];
            extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
                &styles, false, true, &[], &mut protections);
            let marker: String = text.chars().zip(protections).filter_map(|(glyph, reasons)|
                reasons.contains(&super::FormulaProtectionReason::ListMarker).then_some(glyph)).collect();
            assert_eq!(marker, expected, "{text}");
            let literal: String = text.chars().zip(protected)
                .filter_map(|(ch, keep)| keep.then_some(ch)).collect();
            assert_eq!(literal, expected, "{text}");
        }
    }


    fn numbered_line(text: &str, x: f64, y: f64) -> Vec<ParagraphFinderCharacter> {
        let (_, mut characters) = make_line(text);
        for (i, glyph) in characters.iter_mut().enumerate() {
            let left = x + 6. * i as f64;
            let bounds = BoundingBox { x: left, x2: left + 6., y, y2: y + 10. };
            glyph.set_bounding_box(bounds);
            let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut()
                else { unreachable!() };
            *visual_bbox = bounds;
        }
        characters
    }

    fn classified_prefixes(groups: Vec<Vec<Vec<ParagraphFinderCharacter>>>, label: &str) -> Vec<String> {
        use super::*;
        let (styles, _) = make_line("A");
        let paragraphs = classify_sample_page(styles, groups, vec![], label, None);
        paragraphs.iter().map(|p| {
            let ParagraphOrigin::DocumentText { raw_layout_label, .. } = p.source.origin() else { unreachable!() };
            assert_eq!(raw_layout_label, label);
            match p.compositions.first() {
                Some(LocalComposition::Formula(f)) if f.protection_reasons.contains(&FormulaProtectionReason::ListMarker) => {
                    formula_text(&f.characters).unwrap()
                }
                _ => String::new(),
            }
        }).collect()
    }

    #[test]
    fn independent_numbers_follow_the_printed_indent_across_digit_growth() {
        for label in ["plain text", "paragraph_title"] {
            for right in ["10. Collect the leaves", "10. Dry the leaves", "10. Origins of timber"] {
                let groups = vec![
                    vec![numbered_line("9. Collect the seeds", 41., 82.), numbered_line("after rain", 59., 66.)],
                    vec![numbered_line(right, 41., 50.), numbered_line("in the valley", 65., 34.)],
                ];
                assert_eq!(classified_prefixes(groups, label), ["9.", "10."]);
            }
        }
    }

    #[test]
    fn numbered_prefixes_require_a_consistent_gap_and_column() {
        for y in [90., 600., -240.] {
            for (gap, x, keep) in [(4.499, 31., true), (4.5, 31., true), (4.501, 31., false),
                (14., 31., false), (2., 220., false)]
            {
                let next = y - 22. - gap;
                let groups = vec![
                    vec![numbered_line("6. Estimate demand", 31., y), numbered_line("for autumn", 49., y - 12.)],
                    vec![numbered_line("7. Update orders", x, next), numbered_line("for winter", x + 18., next - 12.)],
                ];
                assert_eq!(classified_prefixes(groups, "text"), if keep { ["6.", "7."] } else { ["", ""] });
            }
        }
    }

    #[test]
    fn aligned_sentences_keep_prefixes_while_values_and_notes_stay_unpinned() {
        for (left, right, label, expected) in [
            ("38. Label the cases.", "39. Save the files.", "text", ["38.", "39."]),
            ("６． Drain the tank!", "７． Reset the valve.", "plain text", ["６．", "７．"]),
            ("4. Check the glass.", "6. Inspect the seal.", "text", ["", ""]),
            ("5.2 mm is enough.", "6.2 mm is enough.", "text", ["", ""]),
            ("3. 45 kg of clay.", "4. 20 kg of clay.", "text", ["", ""]),
            ("2016. The rains came.", "2017. The lake rose.", "text", ["", ""]),
            ("1. Hill, J. A study.", "2. Reed, L. A note.", "text", ["", ""]),
            ("8. First source.", "9. Second source.", "page_footnote", ["", ""]),
            ("13. velocity = distance / time.", "14. density = mass / volume.", "text", ["", ""]),
            ("8. f = x.", "9. g = x.", "text", ["", ""]),
        ] {
            let groups = vec![vec![numbered_line(left, 27., 57.)], vec![numbered_line(right, 27., 44.)]];
            assert_eq!(classified_prefixes(groups, label), expected, "{left} {right}");
        }
    }

    #[test]
    fn aligned_parallel_headings_have_fixed_numbers_without_list_roles() {
        use super::*;
        let (styles, _) = make_line("A");
        let groups = vec![
            vec![numbered_line("12. Survey of species", 20., 90.), numbered_line("in the forest", 44., 77.)],
            vec![numbered_line("13. Survey of habitats", 20., 64.), numbered_line("in the mountains", 44., 51.)],
        ];
        let paragraphs = classify_sample_page(styles, groups, vec![], "plain text", None);
        for (paragraph, expected) in paragraphs.iter().zip(["12.", "13."]) {
            let LocalComposition::Formula(f) = &paragraph.compositions[0] else { panic!() };
            assert_eq!(formula_text(&f.characters).unwrap(), expected);
            assert!(f.protection_reasons.contains(&FormulaProtectionReason::NumberedPrefix));
            assert!(!f.protection_reasons.contains(&FormulaProtectionReason::ListMarker));
        }
    }

    #[test]
    fn separate_symbol_fonts_keep_decorative_runs_together() {
        use super::*;
        for (text, end) in [("West ● East", 6), ("West ✁☎✃ East", 8)] {
            let (mut styles, mut chars) = make_line(text);
            let font = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Icons".into()), font_size: Some(10.),
            });
            for glyph in &mut chars[5..end] { glyph.set_style(font); }
            let paragraphs = classify_sample_page(styles, vec![vec![chars]], vec![], "plain text", None);
            let tokens = paragraphs[0].compositions.iter().filter_map(|item| match item {
                LocalComposition::Formula(f) => formula_text(&f.characters).ok(),
                _ => None,
            }).collect::<Vec<_>>();
            assert_eq!(tokens, [text.split_whitespace().nth(1).unwrap()]);
        }
    }

    #[test]
    fn only_matching_hanging_lines_support_a_jump_without_assigning_list_roles() {
        use super::*;
        for (marker, x, y, locked) in [
            ("18.", 21., 63., true), ("13.", 21., 63., false),
            ("18.", 230., 63., false), ("18.", 21., 52., false),
        ] {
            let (styles, _) = make_line("A");
            let groups = vec![
                vec![numbered_line("15. Remove the lid", 21., 89.), numbered_line("from the pan.", 45., 76.)],
                vec![numbered_line(&format!("{marker} Save the oil"), x, y), numbered_line("for later.", x + 24., y - 13.)],
            ];
            let paragraphs = classify_sample_page(styles, groups, vec![], "plain text", None);
            for p in &paragraphs {
                let LocalComposition::Formula(f) = &p.compositions[0] else { panic!() };
                assert!(!f.protection_reasons.contains(&FormulaProtectionReason::ListMarker));
                assert_eq!(f.protection_reasons.contains(&FormulaProtectionReason::NumberedPrefix), locked);
            }
        }
    }

    #[test]
    fn counts_at_the_start_of_a_sentence_are_not_decimal_units() {
        for (first, second, expected) in [
            ("7. 35 participants registered.", "8. 41 participants finished.", ["7.", "8."]),
            ("3. 18 folders opened.", "4. 12 files closed.", ["3.", "4."]),
            ("1. 35 kg of steel.", "2. 41 kg of copper.", ["", ""]),
            ("4. 25 mm of rain.", "5. 50 mm of rain.", ["", ""]),
            ("2018. 12 storms occurred.", "2019. 19 storms occurred.", ["", ""]),
        ] {
            let groups = vec![vec![numbered_line(first, 42., 85.)], vec![numbered_line(second, 42., 72.)]];
            assert_eq!(classified_prefixes(groups, "plain text"), expected, "{first} {second}");
        }
    }

    #[test]
    fn a_numbered_heading_needs_no_neighbor_to_keep_its_number() {
        use super::*;
        for label in ["paragraph_title", "plain text"] {
            let (styles, _) = make_line("A");
            let groups = vec![vec![numbered_line("19. A short history", 42., 75.)]];
            let paragraphs = classify_sample_page(styles, groups, vec![], label, None);
            let LocalComposition::Formula(f) = &paragraphs[0].compositions[0] else { panic!() };
            assert_eq!(f.protection_reasons.contains(&FormulaProtectionReason::NumberedPrefix), label == "paragraph_title");
            assert!(!f.protection_reasons.contains(&FormulaProtectionReason::ListMarker));
        }
    }

    #[test]
    fn list_marker_stays_separate_from_the_first_protected_value() {
        use super::*;
        use babeldoc_ir::{DebugId, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
            ParagraphId, ParagraphLayoutRole, ParagraphOcrState};
        let font = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/typography-metrics.ttf");
        let fonts = vec![("Test".into(), font)];
        let config = StylesAndFormulasConfig::from_font_paths(fonts.clone(), vec![], vec![], fonts, None).unwrap();
        for (label, prefix, value) in [("list_item", "(a)", "H₂O"), ("list_item_hybrid", "1)", " 5 nm")] {
            let text = format!("{prefix}{value}");
            let (styles, characters) = make_line(&text);
            let bounds = *characters[0].bounding_box();
            let page = ParagraphFinderIrPage::new(PageNumber(0), PageObjectId(1), bounds, PageOcrSignals::default(),
                vec![], vec![], vec![], styles, vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let origin = ParagraphOrigin::DocumentText { debug_id: DebugId("list".into()), layout_id: LayoutId(1),
                layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: label.into() };
            let source = ParagraphFinderParagraph::new(vec![], ParagraphId(1), origin, Some(bounds), None, vec![],
                RenderScope::PageMainStream, Some(text), false, false, None, ParagraphOcrState::VisibleVector, None);
            let mut paragraphs = [LocalParagraph { source, has_debug_id: true,
                compositions: vec![LocalComposition::Line { bounding_box: bounds, characters }] }];
            classify(&page, &FontPool::default(), &config, &mut paragraphs, None).unwrap();
            merge_formulas(&mut paragraphs).unwrap();
            let formulas = paragraphs[0].compositions.iter().filter_map(|part| match part {
                LocalComposition::Formula(formula) => Some((formula_text(&formula.characters).unwrap().trim().to_owned(),
                    formula.protection_reasons.contains(&FormulaProtectionReason::ListMarker))),
                LocalComposition::Line { .. } => None,
            }).collect::<Vec<_>>();
            assert_eq!(formulas, [(prefix.to_owned(), true), (value.trim().to_owned(), false)]);
        }
    }

    #[test]
    fn chemical_subscripts_keep_their_original_glyphs_and_leave_prose_translatable() {
        let text = "Mix H₂O and Al₂O₃ with CO₂ gas and RNA.";
        let (styles, characters) = make_line(text);
        let mut protected = vec![false; characters.len()];
        extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
            &styles, false, false, &[], &mut vec![Vec::new(); characters.len()]);
        let literal: String = text.chars().zip(protected)
            .filter_map(|(ch, keep)| keep.then_some(ch)).collect();
        assert_eq!(literal, "H₂OAl₂O₃CO₂");
    }

    #[test]
    fn algorithm_labels_do_not_grow_formula_boundaries() {
        for text in ["Stop when e < 0.01", "Stop when loss < tolerance", "Discard batches with < 5 samples.",
            "Keep samples with 0 < energy < cap.", "Initialize counter = 0", "Set x = 0 and continue."] {
            let (styles, chars) = make_line(text);
            let original = protected_objects(styles.clone(), chars.clone());
            for role in ["algorithm_step", "algorithm_comment"] {
                assert_eq!(protected_in_paragraph(styles.clone(), vec![chars.clone()], role), original, "{text}");
            }
        }
    }

    #[test]
    fn mathematical_conditions_keep_variables_operators_and_operands_together() {
        for (text, expected) in [
            ("Increase U if x > 0 and decrease U if x < 0.", "U|0|U|0"),
            ("Use E=mc² and y = (x + 2)/3.", "E=mc²|y = (x + 2)/3"),
            ("Use y = ((x + 2)/(x - 1))².", "y = ((x + 2)/(x - 1))²"),
            ("Set σ = √(x² + y²) or S = ∑(x_i - y_i)².", "σ = √(x² + y²)|S = ∑(x_i - y_i)²"),
            ("For 0 ≤ i < n, set U = f(i) + 1.", "0 ≤ i < n|U = f(i) + 1"),
            ("When ∆n > 1.0 × 10⁻³ then use λ.", "∆n > 1.0 × 10⁻³|λ"),
            ("Measure ∆ε and ∆T at each step.", "∆ε|∆T"),
            ("Use X = [∆λ1, ∆λ2, ∆λ3]T; H = [h1, h2, h3]T is the output.", "X = [∆λ1, ∆λ2, ∆λ3]T|H = [h1, h2, h3]T"),
            ("Compare U and i in a fiber, x and y radii.", "U|i|x|y"),
            ("Evaluate v(x, y) and φ(x, y, t).", "v(x, y)|φ(x, y, t)"),
            ("Calculate h = f(g(x, y), z + 1) for each point.", "h = f(g(x, y), z + 1)"),
            ("Set v = (x, . . . , z) before projection.", "v = (x, . . . , z)"),
            ("Choose q = Clip(f(x) − f(y)) for this step.", "q = Clip(f(x) − f(y))"),
            ("Use ⟨p,q⟩ or ⟨w_i, w_j⟩ and ∥·∥.", "⟨p,q⟩|⟨w_i, w_j⟩|∥·∥"),
            ("Choose S = {1, 2, 3} or {−1, 0.5, n}.", "S = {1, 2, 3}|{−1, 0.5, n}"),
            ("Use {x : x > 0}, {i | 0 ≤ i < n} and {h(z)(x)}.", "{x : x > 0}|{i | 0 ≤ i < n}|{h(z)(x)}"),
            ("Sample u ∼ V. Then take z ∈ S.", "u ∼ V|z ∈ S"),
            ("Sample on Ω. Then project onto Ξ. Start on the z-axis.", "Ω|Ξ|z"),
            ("The length is measured in the x- and y-directions.", "x|y"),
            ("Names like X-ray and T-cell, and a one-to-one mapping.", ""),
            ("Compare x_i, y² and x₁.", "x_i|y²|x₁"),
            ("A method I use for a fiber’s FEM and XAI models.", ""),
            ("See Fig. B and Section V, then read C. Smith on X-ray images.", ""),
            ("See, e.g., the values of U, i.e., for x > 0.", "U|0"),
            ("Compare x, y, U.", "x|y|U"),
            ("Bada, J.  L. & Protsch, R.  Proc.  natn.  Acad. Set  U.S.A", ""),
            ("Rumelhart, D. E., Hinton, G. E. & Williams, R. J. in Parallel", ""),
            (":N::.:ATU", ""),
            (";Z;; :R:: ,X,...", ""),
            ("See Fig. 2(a), Table V, and [12].", "2(a)|V|[12]"),
        ] {
            let (styles, characters) = make_line(text);
            let mut protected = vec![false; characters.len()];
            extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
                &styles, false, false, &[], &mut vec![Vec::new(); characters.len()]);
            let marked: String = text.chars().zip(protected)
                .map(|(glyph, keep)| if keep { glyph } else { '\0' }).collect();
            let spans = marked.split('\0').filter(|span| !span.is_empty()).collect::<Vec<_>>();
            assert_eq!(spans.join("|"), expected, "{text}");
        }
    }

    #[test]
    fn variable_modifiers_and_index_ranges_keep_their_math_boundaries() {
        for (text, expected) in [
            ("Repeat while δt < δt_min, then increase δt.", "δt < δt_min|δt"),
            ("Let φ′ remain smaller than x″ and use y′′.", "φ′|x″|y′′"),
            ("Use f′(x) = x″ and y′ + z′′.", "f′(x) = x″|y′ + z′′"),
            ("Coordinates (i = 1, 2, ..., n) and (k=0,1,…,m).", "(i = 1, 2, ..., n)|(k=0,1,…,m)"),
            ("Use (a) and (b) in the fiber’s design. Don't edit O'Brien.", ""),
            ("Evaluate dy/dx and dθ/dt in 1D, 2D or 3D.", "dy/dx|dθ/dt|1D|2D|3D"),
            ("We do not extract 3days, 3DV or 2 d as dimension labels.", "3|3|2|d"),
            ("Take {ϕ_k} and {x_i,y_i} from {red, blue}; enter {7:4}.", "{ϕ_k}|{x_i,y_i}|7|4"),
        ] {
            let (styles, characters) = make_line(text);
            let mut protected = vec![false; characters.len()];
            extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
                &styles, false, false, &[], &mut vec![Vec::new(); characters.len()]);
            let marked: String = text.chars().zip(protected)
                .map(|(glyph, keep)| if keep { glyph } else { '|' }).collect();
            let spans = marked.split('|').filter(|span| !span.is_empty()).collect::<Vec<_>>();
            assert_eq!(spans.join("|"), expected, "{text}");
        }
    }

    #[test]
    fn arg_operators_require_a_mathematical_operand() {
        for (expression, limits) in [
            ("ϕmaxΞ = arg maxϕk∥ϕk∥2 Ξ", vec![1..5, 15..17, 19..20, 21..24]),
            ("q = arg min∥y∥", vec![]),
            ("x = argmin f(x)", vec![]),
            ("argmax∥z∥", vec![]),
            ("maxu∈U S(u) ≤ maxv∈V S(v)", vec![3..6, 17..20]),
        ] {
            let text = format!("Use {expression} here.");
            let (styles, characters) = make_line(&text);
            let mut scripts = vec![false; characters.len()];
            for limit in limits {
                scripts[4 + limit.start..4 + limit.end].fill(true);
            }
            let mut protected = scripts.clone();
            extend_inline_protection(&characters, &mut protected, &scripts, &styles, false,
                false, &[], &mut vec![Vec::new(); characters.len()]);
            let retained: String = text.chars().zip(protected)
                .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
            assert_eq!(retained, expression);
        }
        let text = "Compare min and max. Define arg min and argmax in words.";
        let (styles, characters) = make_line(text);
        let mut protected = vec![false; characters.len()];
        extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
            &styles, false, false, &[], &mut vec![Vec::new(); characters.len()]);
        assert!(!protected.contains(&true));
    }

    #[test]
    fn displaced_numeric_indices_belong_to_the_whole_uppercase_symbol() {
        for (word, shift, expected) in [("AB", -1.8, "AB21"), ("XYZ", -2.0, "XYZ21"), ("ABC", 2.0, "21"), ("Word", -1.8, "21")] {
            let text = format!("Use {word}21 modes.");
            let (styles, mut characters) = make_line(&text);
            let start = 4 + word.len();
            let mut scripts = vec![false; characters.len()];
            scripts[start..start + 2].fill(true);
            for glyph in &mut characters[start..start + 2] {
                glyph.set_bounding_box(BoundingBox { y: shift, y2: shift + 7., ..*glyph.bounding_box() });
            }
            let mut protected = scripts.clone();
            extend_inline_protection(&characters, &mut protected, &scripts, &styles, false,
                false, &[], &mut vec![Vec::new(); characters.len()]);
            let retained: String = text.chars().zip(protected)
                .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
            assert_eq!(retained, expected);
        }
    }

    #[test]
    fn lowered_digits_attach_to_mixed_case_chemical_symbols() {
        for (compound, expected) in [("CaCl2", "CaCl2"), ("Al2O3", "Al2O3"), ("Br2/F2/Cl2", "Br2/F2/Cl2"), ("System2", "2")] {
            let (mut styles, mut characters) = make_line(&format!("Apply {compound} to the sample."));
            let subscript = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Small".into()), font_size: Some(6.5),
            });
            for glyph in &mut characters {
                if super::char_unicode_for_formula(glyph).unwrap().starts_with(char::is_numeric) {
                    glyph.set_style(subscript);
                    glyph.set_bounding_box(BoundingBox { y: -2., y2: 4.5, ..*glyph.bounding_box() });
                }
            }
            assert_eq!(protected_objects(styles, characters), [expected], "{compound}");
        }
    }

    #[test]
    fn wrapped_numeric_citation_keeps_only_its_internal_commas() {
        use super::*;
        let (styles, characters) = make_line("32, 17], 2D");
        let mut paragraphs = classify_sample_paragraphs(styles, vec![characters], vec![], "plain text");
        let (_, trailing) = make_line("32, 17], 2D");
        paragraphs[0].compositions = vec![make_local_comp(trailing, true, Some(1), false, vec![]).unwrap()];
        comma_formulas(&mut paragraphs).unwrap();
        let parts = paragraphs[0].compositions.iter().filter_map(|part| match part {
            LocalComposition::Formula(formula) => Some(formula_text(&formula.characters).unwrap()),
            LocalComposition::Line { .. } => None,
        }).collect::<Vec<_>>();
        assert_eq!(parts, ["32, 17]", " 2D"]);
    }

    #[test]
    fn citation_groups_and_linked_bibliography_page_lists_keep_their_own_commas() {
        use super::*;
        let (styles, characters) = make_line("Applied in [8], [11], [12] and [16].");
        assert_eq!(protected_objects(styles, characters), ["[8], [11], [12]", "[16]"]);
        let (styles, mut characters) = make_line("1,2,5");
        for (position, glyph) in characters.iter_mut().enumerate().step_by(2) {
            glyph.set_link_anchor_id(Some(position as i64 + 1));
        }
        let mut paragraphs = classify_sample_paragraphs(styles, vec![characters], vec![], "reference_entry:9:0");
        translatable(&mut paragraphs).unwrap();
        assert!(paragraphs[0].compositions.iter().all(|part| matches!(part, LocalComposition::Line { .. })));
    }

    #[test]
    fn implicit_products_keep_coefficients_and_displaced_powers_after_fractions() {
        for factor in ["µB", "μB", "εP", "ρv"] {
            let text = format!("Take W = 13 {factor}2 in solution.");
            let (styles, characters) = make_line(&text);
            let mut scripts = vec![false; characters.len()];
            scripts[14] = true;
            let mut protected = scripts.clone();
            extend_inline_protection(&characters, &mut protected, &scripts, &styles, false,
                false, &[9..11], &mut vec![Vec::new(); characters.len()]);
            let retained: String = text.chars().zip(protected)
                .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
            assert_eq!(retained, format!("W = 13 {factor}2"));
        }
        let text = "The abbreviation µm denotes a unit.";
        let (styles, characters) = make_line(text);
        let mut protected = vec![false; characters.len()];
        extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
            &styles, false, false, &[], &mut vec![Vec::new(); characters.len()]);
        assert!(!protected.contains(&true));
    }

    #[test]
    fn english_suffixes_after_typeset_apostrophes_remain_prose() {
        for text in ["The model ‘s output varies.", "It ‘d help.", "I ‘m ready.", "We don ‘t know.", "Their model ’ s output varies."] {
            let (styles, characters) = make_line(text);
            assert!(protected_objects(styles, characters).is_empty(), "{text}");
        }
        let (styles, characters) = make_line("The variable s is constant.");
        assert_eq!(protected_objects(styles, characters), ["s"]);
    }

    #[test]
    fn sentence_final_variables_use_their_distinct_math_style() {
        let text = "Choose Q. Then compare with C. Smith.";
        let (mut styles, mut characters) = make_line(text);
        let variable = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Math".into()), font_size: Some(10.0),
        });
        characters[7].set_style(variable);
        let mut protected = vec![false; characters.len()];
        extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
            &styles, false, false, &[], &mut vec![Vec::new(); characters.len()]);
        let retained: String = text.chars().zip(protected)
            .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
        assert_eq!(retained, "Q");
    }

    #[test]
    fn isolated_differentials_need_a_distinct_math_run() {
        for (word, expected) in [("ds", "ds"), ("dl", "dl"), ("dx", "dx"), ("do", ""), ("de", "")] {
            let text = format!("Take {word} and proceed.");
            let (mut styles, mut characters) = make_line(&text);
            let variable = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Italic".into()), font_size: Some(10.0),
            });
            for separate in [false, true] {
                if separate {
                    for glyph in &mut characters[5..7] { glyph.set_style(variable); }
                }
                let mut protected = vec![false; characters.len()];
                extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
                    &styles, false, false, &[], &mut vec![Vec::new(); characters.len()]);
                let retained: String = text.chars().zip(protected)
                    .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
                assert_eq!(retained, if separate { expected } else { "" }, "{text}");
            }
        }
    }

    #[test]
    fn paired_set_braces_enclose_the_elements_and_carry_their_limits() {
        for (text, expected) in [
            ("Use {ϕk}dk=1 in the series.", "{ϕk}dk=1"),
            ("Use {(xi,yi)}Ni=1 in the series.", "{(xi,yi)}Ni=1"),
            ("Use {gj(xi)}Ni=1 in the series.", "{gj(xi)}Ni=1"),
        ] {
            let (styles, characters) = make_line(text);
            let mut scripts = vec![false; characters.len()];
            let closing = text.chars().position(|glyph| glyph == '}').unwrap();
            for (index, glyph) in text.chars().enumerate().take(closing) {
                scripts[index] = "ijk".contains(glyph);
            }
            scripts[closing + 1..closing + 5].fill(true);
            let mut protected = scripts.clone();
            extend_inline_protection(&characters, &mut protected, &scripts, &styles, false,
                false, &[], &mut vec![Vec::new(); characters.len()]);
            let retained: String = text.chars().zip(protected)
                .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
            assert_eq!(retained, expected, "{text}");
        }
    }

    #[test]
    fn fraction_bars_join_interleaved_rows_to_the_surrounding_expression() {
        for (numerator, denominator, scale, base) in [
            ("x", "10", 1.0, 20.0), ("3sin(x)", "x+1", 0.75, 72.0), ("log2(x+1)", "5", 1.5, 470.0),
        ] {
            let width = numerator.len().max(denominator.len()) as f64;
            let mut rows = Vec::new();
            for (expression, elevation) in [(numerator, 0.2), (denominator, -1.2)] {
                for (offset, glyph) in expression.chars().enumerate() {
                    let column = offset as f64 + (width - expression.len() as f64) * 0.5;
                    rows.push((column, elevation, glyph));
                }
            }
            rows.sort_by(|left, right| left.0.total_cmp(&right.0));
            let prefix = "Use f(x) + ";
            let body = rows.iter().map(|row| row.2).collect::<String>();
            let text = format!("{prefix}{body} here");
            let (styles, mut characters) = make_line(&text);
            let range = prefix.len()..prefix.len() + rows.len();
            let bar = BoundingBox { x: 50., x2: 50. + width * scale, y: base, y2: base };
            for (glyph, (column, elevation, _)) in characters[range.clone()].iter_mut().zip(rows) {
                let left = bar.x + column * scale;
                let bottom = bar.y + elevation * scale;
                let bounds = BoundingBox { x: left, y: bottom, x2: left + scale, y2: bottom + scale };
                glyph.set_bounding_box(bounds);
                if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() {
                    *visual_bbox = bounds;
                }
            }
            let fraction = super::fraction_range(&characters, &bar).unwrap();
            assert_eq!(fraction, range);
            let mut protected = vec![false; characters.len()];
            extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
                &styles, false, false, &[fraction], &mut vec![Vec::new(); characters.len()]);
            let retained: String = text.chars().zip(protected).filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
            assert_eq!(retained, format!("f(x) + {body}"));
        }
    }

    #[test]
    fn underlines_header_rules_and_table_gridlines_do_not_create_fractions() {
        let (_, mut characters) = make_line("xy");
        let bar = BoundingBox { x: 10.0, x2: 16.0, y: 50.0, y2: 50.0 };
        for (upper, lower, column, width) in [
            (52.0, 52.0, 10.0, 6.0), (39.0, 39.0, 10.0, 6.0), (45.0, 39.0, 10.0, 6.0),
            (74.0, 39.0, 10.0, 6.0), (52.0, 39.0, 10.0, 36.0), (52.0, 39.0, 23.0, 6.0),
        ] {
            for (glyph, (left, bottom)) in characters.iter_mut().zip([(10.0, upper), (column, lower)]) {
                let bounds = BoundingBox { x: left, x2: left + 6.0, y: bottom, y2: bottom + 10.0 };
                glyph.set_bounding_box(bounds);
                if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() {
                    *visual_bbox = bounds;
                }
            }
            assert_eq!(super::fraction_range(&characters, &BoundingBox { x2: bar.x + width, ..bar }), None);
        }
    }

    #[test]
    fn delta_variables_accept_displaced_indices_with_internal_commas() {
        for (variable, index) in [("∆n", "eff,min"), ("Δp", "avg,ref"), ("∆ε", "signal,peak"), ("δt", "min")] {
            let expression = format!("{variable}{index} > 1.0 × 10⁻³");
            let text = format!("If {expression} then continue.");
            let (mut styles, mut characters) = make_line(&text);
            let small = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("CMR8".into()), font_size: Some(8.5),
            });
            let start = "If ".len() + variable.chars().count();
            for glyph in &mut characters[start..start + index.len()] {
                glyph.set_style(small);
                glyph.set_bounding_box(BoundingBox { y: -1.5, y2: 7.0, ..*glyph.bounding_box() });
            }
            let mut scripts = vec![false; characters.len()];
            let mut protected = scripts.clone();
            super::protect_stacked_scripts(&characters, &mut protected, &mut scripts, &styles);
            extend_inline_protection(&characters, &mut protected, &scripts, &styles, false,
                false, &[], &mut vec![Vec::new(); characters.len()]);
            let retained: String = text.chars().zip(protected).filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
            assert_eq!(retained, expression);
        }
    }

    #[test]
    fn overlaid_lines_do_not_turn_the_first_letter_of_a_word_into_a_variable() {
        for (text, next_letter) in [("c   opyright holder", 4), ("t >io", 3)] {
            let (styles, mut characters) = make_line(text);
            for index in [1, next_letter - 1] {
                if text.as_bytes()[index] == b' ' {
                    let visual_bbox = *characters[index].bounding_box();
                    characters[index].set_payload(ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox });
                }
            }
            characters[2].set_bounding_box(BoundingBox { x: 0., x2: 2., y: -10., y2: 0. });
            for (start, expected) in [(1.16, false), (3.0, true)] {
                characters[next_letter].set_bounding_box(BoundingBox { x: start, x2: start + 1., y: 0., y2: 10. });
                let mut protected = vec![false; characters.len()];
                extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
                    &styles, false, false, &[], &mut vec![Vec::new(); characters.len()]);
                assert_eq!(protected[0], expected, "{text}");
            }
        }
    }

    #[test]
    fn displaced_glyphs_do_not_split_relations_at_the_baseline() {
        let text = "If nexven > 0 then continue.";
        let (styles, characters) = make_line(text);
        let mut scripts = vec![false; characters.len()];
        scripts[4..9].fill(true);
        let mut protected = scripts.clone();
        extend_inline_protection(&characters, &mut protected, &scripts, &styles, false,
            false, &[], &mut vec![Vec::new(); characters.len()]);
        let retained: String = text.chars().zip(protected)
            .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
        assert_eq!(retained, "nexven > 0");
    }

    #[test]
    fn matrix_assignment_keeps_script_commas_and_transpose_with_the_variable() {
        let text = "X = [∆λ1, ∆λ2, ∆λ3]T is the input";
        let (styles, characters) = make_line(text);
        let scripts = text.chars().map(|glyph| "123,T".contains(glyph)).collect::<Vec<_>>();
        let mut protected = scripts.clone();
        extend_inline_protection(&characters, &mut protected, &scripts, &styles, false,
            false, &[], &mut vec![Vec::new(); characters.len()]);
        let retained: String = text.chars().zip(protected)
            .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
        assert_eq!(retained, "X = [∆λ1, ∆λ2, ∆λ3]T");
    }

    #[test]
    fn only_a_displaced_script_joins_the_variable_across_a_synthetic_space() {
        let (mut styles, mut characters) = make_line("C j");
        let smaller = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("CMR7".into()), font_size: Some(7.57),
        });
        let visual_bbox = *characters[1].bounding_box();
        characters[1].set_payload(ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox });
        characters[2].set_style(smaller);
        for (baseline, expected) in [(-1.44, true), (0.0, false)] {
            characters[2].set_bounding_box(BoundingBox { x: 2., x2: 3., y: baseline, y2: baseline + 7.57 });
            let mut protected = [false; 3];
            let mut corners = [false; 3];
            super::protect_stacked_scripts(&characters, &mut protected, &mut corners, &styles);
            assert_eq!(protected, [expected; 3]);
            assert_eq!(corners[2], expected);
        }
    }

    #[test]
    fn caption_subscripts_keep_the_whole_equation_and_leave_normal_words_alone() {
        let text = "(a) Nodd for TE and 3D; r1x = 1.65, then continue.";
        let (mut styles, mut characters) = make_line(text);
        let smaller = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("CMR8".into()), font_size: Some(8.5),
        });
        for (part, baseline) in [("odd", -2.4), ("E", 0.0), ("D", 0.0), ("1x", -1.5)] {
            let start = text.find(part).unwrap();
            for glyph in &mut characters[start..start + part.len()] {
                glyph.set_style(smaller);
                glyph.set_bounding_box(BoundingBox {
                    y: baseline, y2: baseline + 8.5, ..*glyph.bounding_box()
                });
            }
        }
        let mut corners = vec![false; characters.len()];
        let mut protected = vec![false; characters.len()];
        super::protect_stacked_scripts(&characters, &mut protected, &mut corners, &styles);
        let retained = |flags: &[bool]| text.chars().zip(flags)
            .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect::<String>();
        assert_eq!(retained(&corners), "odd1x");
        assert_eq!(retained(&protected), "Noddr1x");
        assert_eq!(protected_in_paragraph(styles, vec![characters], "figure_caption").concat(), "(a)Nodd3Dr1x = 1.65");
    }

    #[test]
    fn detached_operator_follows_its_visible_line_and_original_neighbors() {
        for (symbol, shift, gap, belongs_below) in [
            ('∑', -2.0, false, true), ('∏', -2.0, false, true), ('∫', -2.0, false, true),
            ('∑', 11.0, false, false), ('∑', -2.0, true, false), ('P', -2.0, false, false),
        ] {
            let (_, mut upper) = make_line("of");
            let (_, mut lower) = make_line(&format!("g={symbol}N"));
            let mut operator = lower.remove(2);
            let bounds = *operator.bounding_box();
            operator.set_bounding_box(BoundingBox { y: 8.0, y2: 18.0, ..bounds });
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = operator.payload_mut() {
                *visual_bbox = BoundingBox { y: shift, y2: shift + 10.0, ..bounds };
            }
            upper.insert(1, operator);
            if gap { lower.remove(1); }
            let (_, mut spacing) = make_line(" ");
            let mut space = spacing.remove(0);
            space.set_payload(ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox: bounds });
            lower.insert(lower.len() - 1, space);
            let result = joined_math_lines(upper, lower);
            let expected_upper = if belongs_below { "of".to_owned() } else { format!("o{symbol}f") };
            let expected_lower = if gap { "g N".to_owned() } else if belongs_below { format!("g= {symbol}N") } else { "g= N".to_owned() };
            assert_eq!(super::formula_text(&result[0]).unwrap(), expected_upper);
            assert_eq!(super::formula_text(&result[1]).unwrap(), expected_lower);
        }
    }

    fn joined_math_lines(upper: Vec<ParagraphFinderCharacter>, lower: Vec<ParagraphFinderCharacter>) -> Vec<Vec<ParagraphFinderCharacter>> {
        use super::{LocalComposition, attach_detached_math, make_local_comp};
        let mut lines = vec![make_local_comp(upper, false, None, false, vec![]).unwrap(),
            make_local_comp(lower, false, None, false, vec![]).unwrap()];
        attach_detached_math(&mut lines);
        lines.into_iter().map(|line| {
            let LocalComposition::Line { characters, .. } = line else { unreachable!() };
            characters
        }).collect()
    }

    #[test]
    fn detached_norm_across_paragraphs_belongs_to_one_formula_not_a_list_marker() {
        use super::*;
        let (styles, mut lower) = make_line("∥∥λ∥∥");
        let (_, mut upper) = make_line("new term");
        for (position, destination) in [(3, upper.len()), (0, 0)] {
            let mut top = lower.remove(position);
            let bottom = lower[position].bounding_box();
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = top.payload_mut() {
                *visual_bbox = BoundingBox { y: 9.35, y2: 19.35, ..*bottom };
            }
            upper.insert(destination, top);
        }
        let paragraphs = classify_sample_paragraphs(styles, vec![upper, lower], vec![], "list_item");
        let [LocalComposition::Line { characters, .. }] = paragraphs[0].compositions.as_slice()
            else { panic!("the upper paragraph still contains math") };
        assert_eq!(formula_text(characters).unwrap(), "new term");
        let [LocalComposition::Formula(norm)] = paragraphs[1].compositions.as_slice()
            else { panic!("the norm was split across objects") };
        assert_eq!(formula_text(&norm.characters).unwrap(), "∥∥λ∥∥");
        assert!(!norm.protection_reasons.contains(&FormulaProtectionReason::ListMarker));
    }

    fn classify_sample_paragraphs(styles: StylePool, lines: Vec<Vec<ParagraphFinderCharacter>>,
        curves: Vec<super::ParagraphFinderCurve>, label: &str) -> Vec<super::LocalParagraph> {
        let paragraphs = lines.into_iter().map(|line| vec![line]).collect();
        classify_sample_page(styles, paragraphs, curves, label, None)
    }

    fn classify_sample_page(styles: StylePool, groups: Vec<Vec<Vec<ParagraphFinderCharacter>>>,
        mut curves: Vec<super::ParagraphFinderCurve>, label: &str, previous_page_body: Option<&str>) -> Vec<super::LocalParagraph> {
        use super::*;
        use babeldoc_ir::{DebugId, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
            ParagraphId, ParagraphLayoutRole, ParagraphOcrState};
        let font = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/typography-metrics.ttf");
        let fonts = vec![("Test".into(), font)];
        struct CoverageWithoutSoftHyphen;
        impl fh::FontCoverage for CoverageWithoutSoftHyphen {
            fn has_char(&self, text: &str) -> bool { text != "\u{ad}" }
        }
        let mut config = StylesAndFormulasConfig::from_font_paths(fonts.clone(), vec![], vec![], fonts, None).unwrap();
        config.font_mapper = std::sync::Arc::new(CoverageWithoutSoftHyphen);
        config.previous_page_body = previous_page_body.map(str::to_owned);
        let bounds = BoundingBox { x: 0., y: -20., x2: 100., y2: 20. };
        let mut resources = FontPool::new();
        let italic = resources.push(babeldoc_ir::FontResource {
            id: babeldoc_ir::FontId(0), source_key: "F211".into(), name: "NimbusRomNo9L-ReguItal".into(),
            inferred_equals: None,
            encoding_length: 1, font_subtype: Some("Type1".into()), type3_em_height: None, xref_id: None,
            style_flags: babeldoc_ir::FontStyleFlags { bold: None, italic: Some(true), monospace: None, serif: None },
        });
        let page = ParagraphFinderIrPage::new(PageNumber(0), PageObjectId(1), bounds, PageOcrSignals::default(),
            vec![], vec![], vec![italic], styles, vec![], vec![], vec![], vec![], vec![], curves.clone(), vec![]);
        let mut paragraphs = groups.into_iter().enumerate().map(|(index, lines)| {
            let text = lines.iter().map(|line| formula_text(line).unwrap()).collect::<Vec<_>>().join(" ");
            let compositions = lines.into_iter().map(|characters| make_local_comp(characters, false, None, false, vec![]).unwrap()).collect();
            let origin = ParagraphOrigin::DocumentText { debug_id: DebugId(format!("sample-{index}")), layout_id: LayoutId(1),
                layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: label.into() };
            let source = ParagraphFinderParagraph::new(vec![], ParagraphId(index as u32), origin, Some(bounds), None, vec![],
                RenderScope::PageMainStream, Some(text), false, false, None, ParagraphOcrState::VisibleVector, None);
            LocalParagraph { source, has_debug_id: true, compositions }
        }).collect::<Vec<_>>();
        classify(&page, &resources, &config, &mut paragraphs, None).unwrap();
        comma_formulas(&mut paragraphs).unwrap();
        merge_formulas(&mut paragraphs).unwrap();
        attach_math_rules(&mut paragraphs, &mut curves, &[]);
        paragraphs
    }

    fn protected_objects(styles: StylePool, characters: Vec<ParagraphFinderCharacter>) -> Vec<String> {
        protected_in_paragraph(styles, vec![characters], "plain text")
    }

    #[test]
    fn inline_evidence_missing_soft_hyphen_is_not_an_inline_formula() {
        use crate::translation::ordinary::{character_fragments, compose_input_text};
        for (start, end, expected) in [
            ("computed indepen\u{ad}", "dently", "computed independently"),
            ("the inverse-", "design", "the inverse-design"),
            ("computed indepen-", "dently", "computed indepen-dently"),
            ("subtract x−", "y here", "subtract x− y here"),
        ] {
            let (styles, head) = make_line(start);
            let (_, mut tail) = make_line(end);
            for glyph in &mut tail {
                let bounds = BoundingBox { y: -13., y2: -3., ..*glyph.bounding_box() };
                glyph.set_bounding_box(bounds);
                if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() {
                    *visual_bbox = bounds;
                }
            }
            let chars = head.iter().chain(&tail).cloned().map(super::to_sf_character).collect::<Vec<_>>();
            assert_eq!(compose_input_text(&character_fragments(&chars)), expected);
            if start.ends_with('\u{ad}') {
                assert!(protected_in_paragraph(styles, vec![head, tail], "plain text").is_empty());
            }
        }
    }

    #[test]
    fn inline_evidence_keeps_parenthesized_measurements_across_lines() {
        let (styles, head) = make_line("Use (d = 10.37 μm and d");
        let (_, tail) = make_line("= 13 μm) with care.");
        let parts = protected_in_paragraph(styles, vec![head, tail], "plain text");
        assert_eq!(parts, ["d = 10.37 μm", "d", "= 13 μm"]);
        let (styles, chars) = make_line("Consider (q = 2 cm and p = 3 cm), then f(x = 1, y = 2).");
        assert_eq!(protected_objects(styles, chars), ["q = 2 cm", "p = 3 cm", "f(x = 1, y = 2)"]);
    }

    #[test]
    fn inline_evidence_script_spacing_separates_the_base_from_the_scripts() {
        use super::*;
        use babeldoc_ir::{PageNumber, PageObjectId, PageOcrSignals};
        let (mut styles, _) = make_line("");
        let base = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("CMR10".into()), font_size: Some(100.),
        });
        let bounds = BoundingBox { x: 0., y: 0., x2: 240., y2: 100. };
        let page = ParagraphFinderIrPage::new(PageNumber(0), PageObjectId(1), bounds, PageOcrSignals::default(),
            vec![], vec![], vec![], styles, vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        for (text, gap_at, gap, protected) in [
            ("CO₂", 1, 11., true), ("CO₂", 1, 12., false), ("CO₂", 1, 13., false),
            ("CO₂", 2, 14., true), ("CO₂", 2, 15., true), ("CO₂", 2, 16., false),
            ("S²", 1, 14., true), ("S²", 1, 15., true), ("S²", 1, 16., false),
            ("CO₂₃", 3, 14., true), ("CO₂₃", 3, 15., true), ("CO₂₃", 3, 16., false),
            ("CO₂", 1, -12., false), ("CO₂", 2, -16., false), ("Q₁₂", 2, -16., false),
            ("R²", 1, 0., true), ("Q₁", 1, 0., true), ("x²", 1, 0., true),
            ("Co₂", 1, 0., false), ("co₂", 1, 0., false), ("CO2", 1, 0., false),
        ] {
            let (_, mut characters) = make_line(text);
            for (index, glyph) in characters.iter_mut().enumerate() {
                let x = 50. * index as f64 + if index >= gap_at { gap } else { 0. };
                let b = BoundingBox { x, x2: x + 50., ..bounds };
                glyph.set_style(base);
                glyph.set_bounding_box(b);
                let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() else { panic!() };
                *visual_bbox = b;
            }
            let line = LocalComposition::Line { bounding_box: bounds, characters };
            let result = inline_ranges(&[line], None, false, false, &page, &FontPool::new());
            let expected = if protected { vec![0..text.chars().count()] } else { vec![] };
            assert_eq!(result[0].protected, expected, "{text} gap {gap} at {gap_at}");
        }
    }

    #[test]
    fn inline_evidence_scripted_symbols_leave_the_surrounding_prose_unprotected() {
        for symbol in ["CO₂", "S²", "R²", "Q₁"] {
            let (styles, characters) = make_line(&format!("Use {symbol} in this study."));
            assert_eq!(protected_objects(styles, characters), [symbol]);
        }
    }

    #[test]
    fn inline_evidence_binds_unicode_powers_inside_parentheses() {
        for (text, expected) in [("The coefficient (R²) is known.", "R²"), ("Observe (Q₁) today.", "Q₁")] {
            let (styles, chars) = make_line(text);
            assert_eq!(protected_objects(styles, chars), [expected]);
        }
    }

    #[test]
    fn inline_evidence_binds_scripts_in_reference_titles_only_with_a_symbol_base() {
        for (base, rise, expected) in [("CO", -1.3, "CO2"), ("S", 4.3, "S2"), ("NO", -1.5, "NO2")] {
            let text = format!("A. Author, \"Study of {base}2 imaging,\" Optics 21.");
            let (styles, chars) = scripted_sample(&text, base, "2", rise, 0., false, None);
            assert_eq!(protected_in_paragraph(styles, vec![chars], "reference_entry:4:0"), [expected]);
        }
        for (word, link) in [("Smith", None), ("S", Some(52)), ("use", None)] {
            let text = format!("{word}2 and others");
            let (styles, chars) = scripted_sample(&text, word, "2", 3.5, 0., false, link);
            let parts = protected_in_paragraph(styles, vec![chars], "reference_entry:4:0");
            assert!(!parts.iter().any(|p| p.contains(word)));
        }
        let (styles, chars) = scripted_sample("A. Author, \"Study of S2 imaging,\" Optics 21.", "S", "2", 3.5, 0., false, Some(52));
        assert!(!protected_in_paragraph(styles, vec![chars], "reference_entry:4:0").iter().any(|p| p.contains('S')));
    }

    #[test]
    fn inline_evidence_keeps_matching_italic_products_but_not_words() {
        for role in ["plain text", "figure_caption"] {
            let text = "Reaction term ku is linear and ku3 is cubic. Use it in a box.";
            let (styles, mut chars) = scripted_sample(text, "ku", "3", 3.6, 0., true, None);
            let italic = *chars[text.find("ku3").unwrap()].style();
            for word in ["ku", "it", "in"] {
                let start = text.find(&format!(" {word} ")).unwrap() + 1;
                for ch in &mut chars[start..start+2] { ch.set_style(italic); }
            }
            let mut linked = chars.clone();
            linked[text.find("ku ").unwrap() + 1].set_link_anchor_id(Some(27));
            assert_eq!(protected_in_paragraph(styles.clone(), vec![linked], role), ["ku3"]);
            assert_eq!(protected_in_paragraph(styles, vec![chars], role), ["ku", "ku3"]);
        }
    }

    #[test]
    fn inline_evidence_separates_variables_from_articles_and_prose_conditions() {
        let text = "Choose a value, namely a and b. The effect of a on a beam grows as a grows. N is the count (in this case, N = 3: total). Use the i-th value.";
        let (mut styles, mut chars) = make_line(text);
        let italic = styles.push(CharacterStyle { graphic_state: GraphicStateId(0), font_key: Some("F211".into()), font_size: Some(10.) });
        for phrase in ["a and b", "b.", "a on", "a grows", "N is", "N =", "i-th"] {
            chars[text.find(phrase).unwrap()].set_style(italic);
        }
        assert_eq!(protected_objects(styles, chars), ["a", "b", "a", "a", "N", "N = 3", "i"]);
        let (styles, chars) = make_line("A method I use for a fiber. If x = 4, compare X-ray and T-cell.");
        assert_eq!(protected_objects(styles, chars), ["4"]);
    }

    #[test]
    fn inline_evidence_recovers_spacing_for_a_separately_styled_variable() {
        for (gap, expected) in [(3.34, "smaller l now"), (0.2, "smallerl now")] {
            let (mut styles, mut chars) = make_line("smallerlnow");
            let italic = styles.push(CharacterStyle { graphic_state: GraphicStateId(0), font_key: Some("F211".into()), font_size: Some(10.) });
            chars[7].set_style(italic);
            for (i, ch) in chars.iter_mut().enumerate().skip(7) {
                let mut b = *ch.bounding_box();
                let shift = gap + if i > 7 { 3.56 } else { 0. };
                b.x += shift;
                b.x2 += shift;
                ch.set_bounding_box(b);
            }
            let bounds = BoundingBox { x: 0., y: 0., x2: 20., y2: 10. };
            let mut lines = vec![babeldoc_ir::ParagraphFinderLine::new(bounds, chars)];
            crate::stages::paragraph_finder::add_spaces_to_lines(&mut lines).unwrap();
            assert_eq!(super::formula_text(lines[0].characters()).unwrap(), expected);
        }
    }

    #[test]
    fn inline_evidence_keeps_appendix_identifiers_and_panel_lists() {
        let text = "Fig. C.9. Results in Appendix C. (D, E, and F) or (A and B) show curves.";
        let (styles, chars) = make_line(text);
        let protected = protected_in_paragraph(styles, vec![chars], "figure_caption");
        assert_eq!(protected, ["C.9", "C", "(D, E, and F)", "(A and B)"]);
        let (styles, mut chars) = make_line("See Appendix B and Fig. D.10.");
        for ch in &mut chars[4..12] { ch.set_link_anchor_id(Some(10)); }
        chars[13].set_link_anchor_id(Some(11));
        assert_eq!(protected_objects(styles, chars), ["B", "D.10"]);
    }

    #[test]
    fn inline_evidence_small_caps_check_the_first_pair_and_remaining_letters() {
        use super::*;
        let (mut styles, _) = make_line("");
        let mut style = |font: &str, size| styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some(font.into()), font_size: Some(size),
        });
        let initial = style("CMR10", 100.);
        let small = style("CMR10", 80.);
        let other_font = style("Other", 80.);
        let other_size = style("CMR10", 81.);
        let sizes = [78., 79., 80., 94., 95.].map(|size| style("CMR10", size));
        let check = |text: &str, index: usize, letter_style, gap: f64, rise: f64, link| {
            let (_, mut letters) = make_line(text);
            for (i, glyph) in letters.iter_mut().enumerate() {
                glyph.set_style(if i == index { letter_style } else if i == 0 { initial } else { small });
                glyph.set_link_anchor_id(if i == index { link } else { Some(7) });
                let x = 50. * i as f64 + if i >= index { gap } else { 0. };
                let y = if i == index { rise } else { 0. };
                let b = BoundingBox { x, x2: x + 50., y, y2: y + 100. };
                glyph.set_bounding_box(b);
                let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() else { panic!() };
                *visual_bbox = b;
            }
            let word = letters.into_iter().map(to_sf_character).collect::<Vec<_>>();
            small_caps_initial(&word, &styles, &GraphicStatePool::new(), &GraphicOpPool::new()).unwrap()
        };
        for (style, valid) in sizes.into_iter().zip([false, true, true, true, false]) {
            assert_eq!(check("SP", 1, style, 0., 0., Some(7)), valid.then_some(style));
        }
        for text in ["S", "sP", "Sp", "S1", "SPe"] {
            assert_eq!(check(text, 1, small, 0., 0., Some(7)), None, "{text}");
        }
        assert_eq!(check("SP.a", 1, small, 0., 0., Some(7)), Some(small));
        assert_eq!(check("SP", 1, initial, 0., 0., Some(7)), None);
        assert_eq!(check("SPE", 2, other_size, 0., 0., Some(7)), None);
        for index in [1, 2] {
            assert_eq!(check("SPE", index, small, 15., 5., Some(7)), Some(small));
            assert_eq!(check("SPE", index, small, -15., -5., Some(7)), Some(small));
            assert_eq!(check("SPE", index, small, 16., 0., Some(7)), None);
            assert_eq!(check("SPE", index, small, 0., -6., Some(7)), None);
            assert_eq!(check("SPE", index, small, 0., 0., Some(8)), None);
            assert_eq!(check("SPE", index, other_font, 0., 0., Some(7)), None);
        }
    }

    #[test]
    fn inline_evidence_small_caps_keep_title_words_whole_and_preserve_source_sizes() {
        use super::*;
        use babeldoc_ir::{DebugId, LayoutId, PageNumber, PageObjectId, PageOcrSignals, ParagraphId,
            ParagraphLayoutRole, ParagraphOcrState, StylesAndFormulasParagraph};
        let text = "SPECTRAL RESPONSE";
        let (mut styles, mut chars) = make_line(text);
        let small = styles.push(CharacterStyle { graphic_state: GraphicStateId(0), font_key: Some("CMR10".into()), font_size: Some(8.) });
        for (i, ch) in chars.iter_mut().enumerate() {
            if i != 0 && i != 9 { ch.set_style(small); }
        }
        let mut raised = chars[2].clone();
        raised.set_bounding_box(BoundingBox { y: 3., y2: 11., ..*raised.bounding_box() });
        let bounds = BoundingBox { x: 0., y: 0., x2: 100., y2: 20. };
        let origin = ParagraphOrigin::DocumentText { debug_id: DebugId("caps".into()), layout_id: LayoutId(1),
            layout_role: ParagraphLayoutRole::Title, raw_layout_label: "title".into() };
        let group = style_group(chars.into_iter().map(to_sf_character).collect(), StyleId(0), false).unwrap();
        let paragraph = StylesAndFormulasParagraph::new(vec![], ParagraphId(1), origin, Some(bounds), None,
            vec![group], RenderScope::PageMainStream, Some(text.into()), false, false, None, ParagraphOcrState::VisibleVector, None, None);
        let body_origin = ParagraphOrigin::DocumentText { debug_id: DebugId("body".into()), layout_id: LayoutId(2),
            layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "plain text".into() };
        let body = StylesAndFormulasParagraph::new(vec![], ParagraphId(2), body_origin, Some(bounds), None,
            paragraph.content().clone(), RenderScope::PageMainStream, Some(text.into()), false, false, None,
            ParagraphOcrState::VisibleVector, None, None);
        let StylesAndFormulasParagraphContent::StyledSourceText { value } = &paragraph.content()[0] else { panic!() };
        let original = value.characters().clone();
        let mut page = StylesAndFormulasIrPage::new(PageNumber(0), PageObjectId(1), bounds, PageOcrSignals::default(),
            vec![], vec![], styles, FormulaPool::new(), vec![], vec![], vec![], vec![paragraph], vec![], vec![], vec![]);
        page.paragraphs_mut().push(body);
        run_styles(&mut page, &GraphicStatePool::new(), &GraphicOpPool::new()).unwrap();
        let runs = page.paragraphs()[0].content();
        assert_eq!(runs.len(), 1);
        let StylesAndFormulasParagraphContent::StyledSourceText { value } = &runs[0] else { panic!() };
        assert_eq!(*value.characters()[0].style(), StyleId(0));
        assert_eq!(*value.characters()[1].style(), small);
        assert_eq!(*value.style(), small);
        assert_eq!(value.characters(), &original);
        let mut body_styles = Vec::new();
        let mut body_glyphs = Vec::new();
        for run in page.paragraphs()[1].content() {
            let StylesAndFormulasParagraphContent::StyledSourceText { value } = run else { panic!() };
            body_styles.push(*value.style());
            body_glyphs.extend_from_slice(value.characters());
        }
        assert_eq!(body_styles, [StyleId(0), small, StyleId(0), small]);
        assert_eq!(body_glyphs, original);
        let mut word = value.characters()[..8].to_vec();
        let initial = |w: &[StylesAndFormulasCharacter]| {
            small_caps_initial(w, page.styles(), &GraphicStatePool::new(), &GraphicOpPool::new()).unwrap()
        };
        word[2].set_link_anchor_id(Some(24));
        assert_eq!(initial(&word), None);
        word[2] = to_sf_character(raised);
        assert_eq!(initial(&word), None);
    }

    fn protected_in_paragraph(styles: StylePool, lines: Vec<Vec<ParagraphFinderCharacter>>, role: &str) -> Vec<String> {
        let mut paragraphs = classify_sample_page(styles, vec![lines], vec![], role, None);
        super::translatable(&mut paragraphs).unwrap();
        paragraphs[0].compositions.iter().filter_map(|part| match part {
            super::LocalComposition::Formula(formula) => {
                Some(super::formula_text(&formula.characters).unwrap().trim().to_owned())
            }
            super::LocalComposition::Line { .. } => None,
        }).collect()
    }

    #[test]
    fn interleaved_parenthesized_powers_leave_no_letters_in_prose() {
        for script in ["p( ek a) r", "( p h a) se", "(m)last"] {
            let expression = format!("z{script} − w");
            let (mut styles, mut characters) = make_line(&format!("Use {expression}, then stop."));
            let small = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Index".into()), font_size: Some(7.),
            });
            for (offset, (glyph, symbol)) in characters[5..].iter_mut().zip(script.chars()).enumerate() {
                if symbol == ' ' {
                    glyph.set_payload(ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox: *glyph.bounding_box() });
                    continue;
                }
                let baseline = if "()khm".contains(symbol) { 5. } else { -2. };
                glyph.set_style(small);
                let left = 5. + offset as f64 * 0.6;
                glyph.set_bounding_box(BoundingBox { x: left, x2: left + 1., y: baseline, y2: baseline + 7. });
            }
            assert_eq!(protected_objects(styles, characters), [expression]);
        }
    }

    #[test]
    fn math_runs_derive_operator_references_from_calls_in_the_same_scope() {
        use super::*;
        for (left, right) in [("warp", "project"), ("fold", "trace"), ("sin", "log")] {
            let prose = format!("Use ({left},{right} separately) and {right} the result. Keep emphasis here.");
            let equation = format!("Set y = {left}(z) + {right}(x,w), then stop.");
            let (mut styles, mut mentions) = make_line(&prose);
            let (_, mut definition) = make_line(&equation);
            let operator = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Operators".into()), font_size: Some(10.),
            });
            for name in [left, right, "emphasis"] {
                let begin = prose.find(name).unwrap();
                for glyph in &mut mentions[begin..begin + name.len()] { glyph.set_style(operator); }
            }
            for name in [left, right] {
                let begin = equation.find(name).unwrap();
                for glyph in &mut definition[begin..begin + name.len()] { glyph.set_style(operator); }
            }
            let paragraphs = classify_sample_paragraphs(styles, vec![mentions, definition], vec![], "plain text");
            let formulas = |paragraph: &LocalParagraph| paragraph.compositions.iter().filter_map(|part| match part {
                LocalComposition::Formula(formula) => Some(formula_text(&formula.characters).unwrap().trim().to_owned()),
                LocalComposition::Line { .. } => None,
            }).collect::<Vec<_>>();
            assert_eq!(formulas(&paragraphs[0]), [left, right]);
            assert_eq!(formulas(&paragraphs[1]), [format!("y = {left}(z) + {right}(x,w)")]);
        }
        let (mut styles, mut characters) = make_line("We log the result with emphasis. Compare author(s) and figure(s).");
        let emphasis = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Italic".into()), font_size: Some(10.),
        });
        for glyph in &mut characters[3..6] { glyph.set_style(emphasis); }
        assert!(protected_objects(styles, characters).is_empty());
    }

    #[test]
    fn math_runs_keep_delimited_entries_with_scripts_and_nested_calls() {
        for expression in ["[q1,W,∆3, ∆8, β]", "[h1, …, h8]", "[h1, h2,.., h8]", "[g(z),warp(q1,u),g(v)]", "[q1, [z,r], ∆3]"] {
            let text = format!("Use {expression}, with x and y.");
            let (mut styles, mut characters) = make_line(&text);
            let small = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Index".into()), font_size: Some(7.),
            });
            for (glyph, letter) in characters.iter_mut().zip(text.chars()) {
                if letter.is_numeric() {
                    glyph.set_style(small);
                    glyph.set_bounding_box(BoundingBox { y: -2., y2: 5., ..*glyph.bounding_box() });
                }
            }
            assert_eq!(protected_objects(styles, characters), [expression, "x", "y"]);
        }
    }

    #[test]
    fn math_runs_match_nested_argument_delimiters_and_assignments() {
        for expression in ["h[η[z′]] < h[η[z]]", "r[q[x″],y] = w", "r[x] ≥ g(y)", "v′ ← v", "q ← h[z]", "g[x,y] = f(t)"] {
            let (styles, characters) = make_line(&format!("Consider {expression}, then proceed."));
            assert_eq!(protected_objects(styles, characters), [expression], "{expression}");
        }
        let (styles, characters) = make_line("See the proof [12] and compare x [13].");
        assert_eq!(protected_objects(styles, characters), ["[12]", "x", "[13]"]);
    }

    #[test]
    fn math_runs_keep_linked_citations_outside_calls_and_prose() {
        for (text, expected) in [
            ("In [27] we compare both methods.", vec!["[27]"]),
            ("Use u[27] as a reference.", vec!["u", "[27]"]),
            ("Apply k[z][27] next.", vec!["k[z]", "[27]"]),
        ] {
            let (styles, mut characters) = make_line(text);
            for (glyph, symbol) in characters.iter_mut().zip(text.chars()) {
                if symbol.is_ascii_digit() { glyph.set_link_anchor_id(Some(12)); }
                if symbol == ' ' {
                    glyph.set_payload(ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox: *glyph.bounding_box() });
                }
            }
            assert_eq!(protected_objects(styles, characters), expected, "{text}");
        }
        let (styles, characters) = make_line("Compute k [η] and v = [1, 2, 3].");
        assert_eq!(protected_objects(styles, characters), ["k [η]", "v = [1, 2, 3]"]);
    }

    #[test]
    fn cmsy_averages_keep_the_original_glyphs_in_one_formula() {
        use super::*;
        use babeldoc_ir::{DebugId, FontId, FontResource, FontStyleFlags, LayoutId, PageNumber,
            PageObjectId, PageOcrSignals, ParagraphId, ParagraphLayoutRole, ParagraphOcrState};
        let font = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/typography-metrics.ttf");
        let paths = vec![("Test".into(), font)];
        let config = StylesAndFormulasConfig::from_font_paths(paths.clone(), vec![], vec![], paths, None).unwrap();
        let mut fonts = FontPool::new();
        let symbol = fonts.push(FontResource {
            id: FontId(0), source_key: "math".into(), name: "BFIOQI+CMSY10".into(),
            inferred_equals: None,
            encoding_length: 1, font_subtype: Some("Type1".into()), type3_em_height: None, xref_id: None,
            style_flags: FontStyleFlags { bold: None, italic: None, monospace: None, serif: None },
        });
        for interior in ["I", ". . . "] {
            let (mut styles, mut characters) = make_line(&format!("Mean <{interior}>, then continue."));
            let math = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("math".into()), font_size: Some(10.4),
            });
            let last = 6 + interior.len();
            for (i, code) in [(5, 104), (last, 105)] {
                characters[i].set_style(math);
                let ParagraphFinderCharacterPayload::SourceGlyph { cid, decode, .. } = characters[i].payload_mut() else { unreachable!() };
                *cid = code;
                *decode = UnicodeDecodeStatus::FallbackCid { cid: code as u32 };
            }
            for glyph in &mut characters[6..last] {
                if glyph.char_unicode_cow().as_deref() == Some(" ") {
                    glyph.set_payload(ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox: *glyph.bounding_box() });
                }
            }
            let original = characters[5..=last].to_vec();
            let bounds = *characters[0].bounding_box();
            let page = ParagraphFinderIrPage::new(PageNumber(0), PageObjectId(1), bounds, PageOcrSignals::default(),
                vec![], vec![], vec![symbol], styles, vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let origin = ParagraphOrigin::DocumentText { debug_id: DebugId("mean".into()), layout_id: LayoutId(1),
                layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "plain text".into() };
            let source = ParagraphFinderParagraph::new(vec![], ParagraphId(1), origin, Some(bounds), None, vec![],
                RenderScope::PageMainStream, Some(formula_text(&characters).unwrap()), false, false, None,
                ParagraphOcrState::VisibleVector, None);
            let mut paragraphs = [LocalParagraph { source, has_debug_id: true,
                compositions: vec![LocalComposition::Line { bounding_box: bounds, characters }] }];
            classify(&page, &fonts, &config, &mut paragraphs, None).unwrap();
            comma_formulas(&mut paragraphs).unwrap();
            merge_formulas(&mut paragraphs).unwrap();
            translatable(&mut paragraphs).unwrap();
            let expected = if interior == "I" { "⟨I⟩" } else { "⟨…⟩" };
            let Some(mean) = paragraphs[0].compositions.iter().find_map(|part| match part {
                LocalComposition::Formula(formula)
                    if cmsy_average(&formula.characters, &page, &fonts).is_some() => Some(formula),
                _ => None,
            }) else { panic!("average delimiters were not kept in one formula for {interior}") };
            assert_eq!(cmsy_average(&mean.characters, &page, &fonts), Some((original.len(), expected.into())));
            assert_eq!(cmsy_average(&mean.characters, &page, &FontPool::default()), None);
            assert_eq!(cmsy_average(&mean.characters[..original.len() - 1], &page, &fonts), None);
            assert_eq!(mean.characters, original);
        }
    }

    #[test]
    fn signed_abbreviations_include_the_period_but_not_sentence_punctuation() {
        for (text, expected) in [
            ("Use Ex.+, then Ex.-.", vec!["Ex.+", "Ex.-"]),
            ("Compare Ab.− with ID.+.", vec!["Ab.−", "ID.+"]),
        ] {
            let (mut styles, mut characters) = make_line(text);
            let small = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Small".into()), font_size: Some(7.),
            });
            for (glyph, value) in characters.iter_mut().zip(text.chars()) {
                if matches!(value, '+' | '-' | '−') {
                    glyph.set_style(small);
                    glyph.set_bounding_box(BoundingBox { y: 3.6, y2: 10.6, ..*glyph.bounding_box() });
                }
            }
            assert_eq!(protected_objects(styles, characters), expected, "{text}");
        }
    }

    #[test]
    fn signed_abbreviations_require_an_attached_unlinked_superscript() {
        for (prefix, rise, gap, link) in [
            ("End.", 3.6, 0., None), ("Ex. ", 3.6, 0., None), ("Ex.", 0., 0., None),
            ("Ex.", -2., 0., None), ("Ex.", 3.6, 3., None), ("Ex.", 3.6, 0., Some(13)),
        ] {
            let (mut styles, mut characters) = make_line(&format!("Use {prefix}+ now."));
            let small = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Small".into()), font_size: Some(7.),
            });
            let sign = &mut characters[4 + prefix.len()];
            sign.set_style(small);
            sign.set_link_anchor_id(link);
            let b = *sign.bounding_box();
            sign.set_bounding_box(BoundingBox { x: b.x + gap, x2: b.x2 + gap, y: rise, y2: rise + 7. });
            let kept = protected_objects(styles, characters);
            assert!(!kept.iter().any(|s| s.contains(prefix.trim())), "{prefix} {rise} {gap} {link:?} {kept:?}");
        }
    }

    fn scripted_sample(text: &str, base: &str, suffix: &str, rise: f64, gap: f64, italic: bool, link: Option<i64>)
        -> (StylePool, Vec<ParagraphFinderCharacter>) {
        let (mut styles, mut cs) = make_line(text);
        let math = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("F211".into()), font_size: Some(10.),
        });
        let small = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Roman".into()), font_size: Some(7.),
        });
        let start = text.find(&format!("{base}{suffix}")).unwrap();
        let script = start + base.len();
        for (i, g) in cs.iter_mut().enumerate().skip(start) {
            let mut b = *g.bounding_box();
            b.x += gap;
            b.x2 += gap;
            if i < script && italic && text.as_bytes()[i].is_ascii_alphabetic() { g.set_style(math); }
            if (script..script + suffix.len()).contains(&i) {
                g.set_style(small);
                g.set_link_anchor_id(link);
                b.y = rise;
                b.y2 = rise + 7.;
            }
            g.set_bounding_box(b);
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = g.payload_mut() { *visual_bbox = b; }
        }
        (styles, cs)
    }

    #[test]
    fn a_two_letter_symbol_stays_with_its_attached_superscript() {
        for (role, text) in [("plain text", "Reaction term ku is linear. Compare ku3"),
            ("figure_caption", "Reaction term ku3 is cubic, while ku is linear."),
            ("plain text", "For this case we use ku3.")] {
            let (styles, characters) = scripted_sample(text, "ku", "3", 3.6, 0., true, None);
            assert_eq!(protected_in_paragraph(styles, vec![characters], role), ["ku3"], "{text}");
        }
    }

    #[test]
    fn two_letter_symbol_grouping_requires_a_word_boundary_and_rise() {
        for (base, suffix, rise, italic, link) in [
            ("notebook", "3", 3.6, true, None), ("ku", "3", 0., true, None), ("ku", "3", 3.6, false, None),
            ("ku", "3", 3.6, true, Some(31)), ("ku", "23", 3.6, true, None), ("ku", "7", 3.6, true, None),
            ("is", "3", 3.6, true, None), ("of", "2", 3.6, true, None), ("to", "3", 3.6, false, None),
        ] {
            let text = format!("The {base}{suffix} remains prose.");
            let (styles, cs) = scripted_sample(&text, base, suffix, rise, 0., italic, link);
            let protected = protected_objects(styles, cs);
            assert!(!protected.iter().any(|part| part.chars().any(char::is_alphabetic)), "{text} {protected:?}");
        }
    }

    #[test]
    fn italic_calls_keep_their_lowered_labels_but_not_the_preceding_word_or_comma() {
        for (word, label, tail) in [("function", "test", " and"), ("functions", "train", ", defined by")] {
            let text = format!("The {word}l(x){label}{tail}");
            let (styles, cs) = scripted_sample(&text, "l(x)", label, -1.5, 3., true, None);
            let start = text.find("l(x)").unwrap();
            let end = start + 4 + label.len();
            let paragraphs = classify_sample_paragraphs(styles, vec![cs.clone()], vec![], "plain text");
            let formula_index = paragraphs[0]
                .compositions
                .iter()
                .position(|part| matches!(part, super::LocalComposition::Formula(_)))
                .unwrap_or_else(|| panic!("missing formula for {text}"));
            let super::LocalComposition::Formula(formula) = &paragraphs[0].compositions[formula_index]
                else { unreachable!() };
            assert_eq!(formula.characters.as_slice(), &cs[start..end]);
            let line_text = |parts: &[super::LocalComposition]| {
                parts
                    .iter()
                    .filter_map(|part| match part {
                        super::LocalComposition::Line { characters, .. } => {
                            Some(super::formula_text(characters).unwrap())
                        }
                        super::LocalComposition::Formula(_) => None,
                    })
                    .collect::<String>()
            };
            assert_eq!(line_text(&paragraphs[0].compositions[..formula_index]).trim_end(), format!("The {word}"));
            assert_eq!(line_text(&paragraphs[0].compositions[formula_index + 1..]), tail);
        }
        for (rise, gap, italic, link) in [(0., 3., true, None), (-1.5, 0., true, None),
            (-1.5, 3., false, None), (-1.5, 3., true, Some(9))] {
            let (styles, cs) = scripted_sample("The functionl(x)test, defined by", "l(x)", "test", rise, gap, italic, link);
            assert!(!protected_objects(styles, cs).iter().any(|s| s.contains("l(x)test")));
        }
    }

    #[test]
    fn math_runs_distinguish_citation_superscripts_from_powers() {
        for (linked, expected) in [(true, vec!["h[z]", "23"]), (false, vec!["h[z]23"])] {
            let (mut styles, mut characters) = make_line("Use h[z]23.");
            let small = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Roman".into()), font_size: Some(7.),
            });
            for glyph in &mut characters[8..10] {
                glyph.set_style(small);
                glyph.set_bounding_box(BoundingBox { y: 4., y2: 11., ..*glyph.bounding_box() });
                if linked { glyph.set_link_anchor_id(Some(13)); }
            }
            assert_eq!(protected_objects(styles, characters), expected, "linked {linked}");
        }
    }

    #[test]
    fn math_runs_measurements_use_the_raised_digit_as_a_unit_power() {
        for quantity in ["42 µm2", "12 cm3", "8 m/s2", "0.23 μm2"] {
            let prefix = format!("Measure {quantity}");
            let (mut styles, mut characters) = make_line(&format!("{prefix}, then repeat."));
            let exponent = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Roman".into()), font_size: Some(7.),
            });
            let number = &mut characters[prefix.chars().count() - 1];
            number.set_style(exponent);
            number.set_bounding_box(BoundingBox { y: 4., y2: 11., ..*number.bounding_box() });
            assert_eq!(protected_objects(styles, characters), [quantity], "{quantity}");
        }
    }

    #[test]
    fn math_runs_allow_products_of_varying_length_and_symbols_without_consuming_words() {
        for expression in ["y = 5ωRz", "G = VΣWU", "h(x) = [warp(2μu),fold(3σw)]", "project(α, β) = u"] {
            let (styles, characters) = make_line(&format!("Set {expression}, and compare the results."));
            assert_eq!(protected_objects(styles, characters), [expression], "{expression}");
        }
    }

    #[test]
    fn math_runs_keep_series_endpoints_and_leave_prose_separators_outside() {
        for series in ["r = 2, …, k − 3", "p = 4, . . . , n/3", "x, ..., z"] {
            let (styles, characters) = make_line(&format!("Take {series}, then compare f(x), g(y)."));
            assert_eq!(protected_objects(styles, characters), [series, "f(x)", "g(y)"]);
        }
        let (styles, characters) = make_line("Use words, ..., and examples. Choose x, y, z.");
        assert_eq!(protected_objects(styles, characters), ["x", "y", "z"]);
    }

    #[test]
    fn math_runs_do_not_share_operator_evidence_between_font_scopes() {
        use super::*;
        let (mut styles, mut words) = make_line("We trace the output.");
        let (_, mut equation) = make_line("Use u = trace(z).");
        let operator = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Operator".into()), font_size: Some(10.),
        });
        for glyph in words[3..8].iter_mut().chain(&mut equation[8..13]) { glyph.set_style(operator); }
        let mut body = classify_sample_paragraphs(styles.clone(), vec![words], vec![], "plain text");
        let mut separate = classify_sample_paragraphs(styles, vec![equation], vec![], "plain text");
        separate[0].source.set_scope(RenderScope::FormXobject { xobj_id: babeldoc_ir::XobjId(12) });
        body.append(&mut separate);
        protect_operator_references(&mut body).unwrap();
        assert!(body[0].compositions.iter().all(|part| matches!(part, LocalComposition::Line { .. })));
        body[1].source.set_scope(RenderScope::PageMainStream);
        protect_operator_references(&mut body).unwrap();
        assert!(body[0].compositions.iter().any(|part| matches!(part, LocalComposition::Formula(_))));
    }

    #[test]
    fn consecutive_factors_keep_powers_on_both_sides_of_the_relation() {
        let expression = "e−q = Pe−rPT";
        let (mut styles, mut characters) = make_line(&format!("Set {expression}, then stop."));
        let power = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Index".into()), font_size: Some(7.),
        });
        for (glyph, symbol) in characters[4..].iter_mut().zip(expression.chars()) {
            if "−qrT".contains(symbol) {
                glyph.set_style(power);
                glyph.set_bounding_box(BoundingBox { y: 4., y2: 11., ..*glyph.bounding_box() });
            }
        }
        assert_eq!(protected_objects(styles, characters), [expression]);
    }

    #[test]
    fn vector_entries_named_operators_and_matrix_products_keep_their_outer_relation() {
        for expression in ["h(x) = [tan(3πx), sin(3πx)]", "ρ(w) = [cos 2πw, sin 2πw]",
            "R = PΣP", "tan(γ − ξ) = sin γ cos ξ + cos γ sin ξ", "g = f(z; θ)", "|P(x − y)|"] {
            let (styles, characters) = make_line(&format!("Set {expression}, then compare."));
            assert_eq!(protected_objects(styles, characters), [expression], "{expression}");
        }
        let (styles, characters) = make_line("See [12, 14] and [the next example]. Keep sin and log in prose.");
        assert_eq!(protected_objects(styles, characters), ["[12, 14]", "[", "]"]);
    }

    #[test]
    fn indexed_calls_keep_accents_nested_arguments_and_outer_relations() {
        for expression in ["EΩ(g,g˜) = 0", "Qθ(h(x,y),uˆ)>7", "Kβ(α,β˜)+h(z,w)", "Sδ(u,v) = (x−y)∥z∥²"] {
            let text = format!("Given {expression}, compare k(q,p), h(q,p) and r(u,v).");
            let (mut styles, mut characters) = make_line(&text);
            let subscript = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Math".into()), font_size: Some(7.0),
            });
            let index = &mut characters[7];
            index.set_style(subscript);
            index.set_bounding_box(BoundingBox { y: -1.5, y2: 5.5, ..*index.bounding_box() });
            assert_eq!(protected_objects(styles, characters), [expression, "k(q,p)", "h(q,p)", "r(u,v)"], "{text}");
        }
    }

    #[test]
    fn only_an_explicit_equation_prefix_protects_a_page_initial_label() {
        use super::*;
        for (left, right, expected) in [
            ("We apply Equation", "(23b) to get an estimate.", "(23b)"),
            ("参照公式", "（2.3）即可。", "（2.3）"),
            ("We use", "(7) trials.", "7"),
            ("We compare with Table", "(7) in another section.", "7"),
        ] {
            let (styles, characters) = make_line(right);
            let paragraphs = classify_sample_page(styles, vec![vec![characters]], vec![], "plain text", Some(left));
            let LocalComposition::Formula(label) = paragraphs[0].compositions.iter().find(|part| matches!(part, LocalComposition::Formula(_))).unwrap()
                else { unreachable!() };
            assert_eq!(formula_text(&label.characters).unwrap(), expected, "{left} {right}");
        }
    }

    #[test]
    fn an_explicit_reference_can_continue_in_a_neighboring_paragraph() {
        use super::*;
        for (label, marker) in [("plain text", false), ("list_item", true)] {
            let (styles, first) = make_line("Using Eq.");
            let (_, second) = make_line("(8) we determine the ratio.");
            let paragraphs = classify_sample_paragraphs(styles, vec![first, second], vec![], label);
            let LocalComposition::Formula(number) = paragraphs[1].compositions.iter().find(|part| matches!(part, LocalComposition::Formula(_))).unwrap()
                else { unreachable!() };
            assert_eq!(formula_text(&number.characters).unwrap(), "(8)", "{label}");
            assert_eq!(number.protection_reasons.contains(&FormulaProtectionReason::ListMarker), marker);
        }
    }

    #[test]
    fn linked_equation_mentions_keep_each_label_with_both_parentheses() {
        let (styles, mut characters) = make_line("Equations (9) and (2):");
        for glyph in &mut characters[..13] { glyph.set_link_anchor_id(Some(4)); }
        for glyph in &mut characters[18..21] { glyph.set_link_anchor_id(Some(5)); }
        assert_eq!(protected_objects(styles, characters), ["(9)", "(2)"]);
        let (styles, characters) = make_line("Use Eqs. (12a), (3.2) and (6) with caution.");
        assert_eq!(protected_objects(styles, characters), ["(12a)", "(3.2)", "(6)"]);
    }

    #[test]
    fn a_link_on_the_digits_preserves_the_parenthesized_label_without_a_prefix() {
        let (styles, mut characters) = make_line("The estimate (23) holds with equality.");
        for glyph in &mut characters[14..16] { glyph.set_link_anchor_id(Some(8)); }
        assert_eq!(protected_objects(styles, characters), ["(23)"]);
        let (styles, characters) = make_line("The estimate (23) holds with equality.");
        assert_eq!(protected_objects(styles, characters), ["23"]);
    }

    #[test]
    fn values_quantities_and_prose_have_independent_boundaries() {
        for (text, expected) in [
            ("I propose a new method. A new model is introduced.", ""),
            ("Smith¹ proposed this algorithm.", "¹"),
            ("The finite element method (FEM) is used.", ""),
            ("A CO-based reaction was studied under grant ZX-74.", "-74"),
            ("Figure 2(a) shows the result.", "2(a)"),
            ("The values are 0.950, 0.960 and 0.970.", "0.950|0.960|0.970"),
            ("Compare 1,3 and 7, then repeat.", "1|3|7"),
            ("The current I increases with U.", "I|U"),
            ("When x = 1550 nm, the transmission increases.", "x = 1550 nm"),
            ("Use U = IR at 25 °C.", "U = IR|25 °C"),
            ("Measure 10 ± 0.5 mm, 5–10 GHz and 3.2 m/s².", "10 ± 0.5 mm|5–10 GHz|3.2 m/s²"),
            ("A device of 2.8 × 5.5 μm with a spacing of 7 × 10⁻³ m.", "2.8 × 5.5 μm|7 × 10⁻³ m"),
            ("When x = 1,000, y = −3.25 and z = 95%, proceed.", "1,000|−3.25|z = 95%"),
            ("Use f(x,y), g(x,y) and h(x,y) separately.", "f(x,y)|g(x,y)|h(x,y)"),
            ("The functions f(x,y), g(x,y) and h(x,y) are evaluated separately.", "f(x,y)|g(x,y)|h(x,y)"),
        ] {
            let (styles, characters) = make_line(text);
            assert_eq!(protected_objects(styles, characters).join("|"), expected, "{text}");
        }
    }

    #[test]
    fn raised_letters_beside_a_drop_cap_remain_prose() {
        let (mut styles, mut characters) = make_line("PROBABILITY Theory (PT) is useful.");
        let initial = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Title".into()), font_size: Some(28.0),
        });
        let bounds = BoundingBox { x: -22.0, x2: 1.0, y: -10.0, y2: 18.0 };
        characters[0].set_style(initial);
        characters[0].set_bounding_box(bounds);
        if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = characters[0].payload_mut() {
            *visual_bbox = bounds;
        }
        assert!(protected_objects(styles, characters).is_empty());
    }

    #[test]
    fn a_surname_footnote_does_not_make_the_final_letter_a_power_base() {
        let (mut styles, mut characters) = make_line("Smith1 proposed this algorithm.");
        let footnote = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Roman".into()), font_size: Some(7.0),
        });
        let number = &mut characters[5];
        number.set_style(footnote);
        number.set_bounding_box(BoundingBox { y: 4.0, y2: 11.0, ..*number.bounding_box() });
        assert_eq!(protected_objects(styles, characters), ["1"]);
    }

    #[test]
    fn line_final_operator_stays_attached_to_a_complete_function_call() {
        for expression in ["F(u,v) =", "p(x,y) +", "z = a + b −", "K = f(x,"] {
            let (styles, characters) = make_line(&format!("Consider {expression}"));
            assert_eq!(protected_objects(styles, characters), [expression]);
        }
    }

    #[test]
    fn closing_delimiters_follow_wrapped_arguments_but_leave_sentence_punctuation() {
        use super::*;
        for (head, tail, lower) in [
            ("Set (s = 2, t =", "9), then compare.", "9)"),
            ("Use F = g(x,", "y) before continuing.", "y)"),
            ("Choose Q = k(h(x,", "z)) as the output.", "z))"),
            ("Set F = g(x,", "y,z), then stop.", "y,z)"),
            ("Use k[h[x,", "z′]], then evaluate.", "z′]]"),
        ] {
            let (styles, mut first) = make_line(&format!("{head}{tail}"));
            let mut second = first.split_off(head.chars().count());
            for (position, glyph) in second.iter_mut().enumerate() {
                let bounds = BoundingBox { x: position as f64, x2: position as f64 + 1., y: -13., y2: -3. };
                glyph.set_bounding_box(bounds);
                if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() {
                    *visual_bbox = bounds;
                }
            }
            let mut paragraphs = classify_sample_page(styles, vec![vec![first, second]], vec![], "plain text", None);
            translatable(&mut paragraphs).unwrap();
            let formulas = paragraphs[0].compositions.iter().filter_map(|part| match part {
                LocalComposition::Formula(formula) => Some(formula),
                LocalComposition::Line { .. } => None,
            }).collect::<Vec<_>>();
            let found = formulas.iter().map(|formula| formula_text(&formula.characters).unwrap()).collect::<Vec<_>>();
            assert_eq!(formulas.len(), 2, "{head} {tail}: {found:?}");
            assert!(continues_inline_formula(formulas[0], formulas[1]).unwrap(), "{head} {tail}: {found:?}");
            assert_eq!(formula_text(&formulas[1].characters).unwrap(), lower, "{head} {tail}");
        }
    }

    #[test]
    fn continuation_requires_both_math_and_adjacent_line_evidence() {
        use super::*;
        let make_rows = |head: &str, tail: &str| {
            let (_, mut first) = make_line(&format!("{head}{tail}"));
            let mut second = first.split_off(head.chars().count());
            for (position, glyph) in second.iter_mut().enumerate() {
                let bounds = BoundingBox { x: position as f64, x2: position as f64 + 1., y: -13., y2: -3. };
                glyph.set_bounding_box(bounds);
                if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() {
                    *visual_bbox = bounds;
                }
            }
            let row = |characters, index| {
                let LocalComposition::Formula(row) = make_local_comp(characters, true, Some(index), false, vec![]).unwrap()
                    else { unreachable!() };
                row
            };
            (row(first, 0), row(second, 1))
        };
        for (head, tail) in [("F(u,v) =", "(x−y)∥z∥²"), ("q = f(x,", "y)"), ("x = a + b", "+ c"), ("Ξ =", "[0.5, 1]")] {
            let (upper, lower) = make_rows(head, tail);
            assert!(continues_inline_formula(&upper, &lower).unwrap(), "{head} {tail}");
        }
        let (upper, lower) = make_rows("F(u,v) = 0", "g(x) = 2");
        assert!(!continues_inline_formula(&upper, &lower).unwrap());
        let (upper, mut lower) = make_rows("G(x) =", "[22]");
        for glyph in &mut lower.characters { glyph.set_link_anchor_id(Some(5)); }
        assert!(!continues_inline_formula(&upper, &lower).unwrap());
        let (upper, mut lower) = make_rows("G(x) =", "2");
        lower.line_id = Some(0);
        assert!(!continues_inline_formula(&upper, &lower).unwrap());
        lower.line_id = Some(2);
        assert!(!continues_inline_formula(&upper, &lower).unwrap());
        lower.line_id = Some(1);
        lower.bounding_box.x = 500.;
        lower.bounding_box.x2 = 506.;
        assert!(!continues_inline_formula(&upper, &lower).unwrap());
    }

    #[test]
    fn adjacent_assignment_and_decimal_continue_only_with_one_source_space() {
        use super::*;
        let pair = |head: &str, tail: &str, gap: usize| {
            let (_, mut upper_chars) = make_line(&format!("{head}{}{tail}", " ".repeat(gap - 1)));
            let split = head.chars().count();
            let mut lower_chars = upper_chars.split_off(split + gap - 1);
            upper_chars.truncate(split);
            for (index, glyph) in lower_chars.iter_mut().enumerate() {
                let bounds = BoundingBox { x: index as f64, x2: index as f64 + 1., y: -13., y2: -3. };
                glyph.set_bounding_box(bounds);
                if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() { *visual_bbox = bounds; }
            }
            let upper = match make_local_comp(upper_chars, true, Some(0), true, vec![]).unwrap() { LocalComposition::Formula(f) => f, _ => unreachable!() };
            let lower = match make_local_comp(lower_chars, true, Some(1), true, vec![]).unwrap() { LocalComposition::Formula(f) => f, _ => unreachable!() };
            (upper, lower)
        };
        let (upper, lower) = pair("RI₂ =", "1.449008", 2);
        assert!(continues_inline_formula(&upper, &lower).unwrap());
        let (upper, lower) = pair("RI₂ =", "1.449008", 3);
        assert!(!continues_inline_formula(&upper, &lower).unwrap());
        let (upper, lower) = pair("RI₂", "1.449008", 2);
        assert!(!continues_inline_formula(&upper, &lower).unwrap());
        let (upper, lower) = pair("RI₂ =", "1.449", 2);
        assert!(continues_inline_formula(&upper, &lower).unwrap());
        let (upper, lower) = pair("RI₂ =", "1.4x9008", 2);
        assert!(!continues_inline_formula(&upper, &lower).unwrap());
    }

    #[test]
    fn intervals_and_function_mappings_keep_their_outer_bounds() {
        for expression in ["Ω = [−1, 0.5)", "Ξ = [1.5π, 2π]", "f : Ω → Ξ", "g(x, u): ℝ² → ℝ",
            "χ(x, y): \u{f054}² → \u{f054}", "x ∈ (0, 1]", "y ∈ [0, 1)"] {
            let (styles, characters) = make_line(&format!("Choose {expression}, then compare results."));
            assert_eq!(protected_objects(styles, characters), [expression]);
        }
    }

    #[test]
    fn an_indexed_argument_slot_includes_both_parentheses() {
        for slot in ["(.)", "(·)"] {
            let (mut styles, mut characters) = make_line(&format!("Use {slot}y to project."));
            let script = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: Some("Math".into()), font_size: Some(7.),
            });
            let index = &mut characters[7];
            index.set_style(script);
            index.set_bounding_box(BoundingBox { y: -1.5, y2: 5.5, ..*index.bounding_box() });
            assert_eq!(protected_objects(styles, characters), [format!("{slot}y")]);
        }
    }

    #[test]
    fn fraction_keeps_the_inner_product_comma_and_the_fraction_bar() {
        use super::*;
        use babeldoc_ir::{CurveKind, CtmId};
        let (styles, mut characters) = make_line("∥⟨x1∥,2Ly⟩2");
        let positions = [(0., -7.), (2., 2.), (4., -7.), (5., 2.), (8., -7.), (9., 2.),
            (12., -4.), (12., -9.), (12., 2.), (16., 2.), (16., -10.)];
        for (glyph, (left, bottom)) in characters.iter_mut().zip(positions) {
            let height = if matches!(left, 12. | 16.) && bottom < 0. { 4. } else { 7. };
            let bounds = BoundingBox { x: left, y: bottom, x2: left + 4., y2: bottom + height };
            glyph.set_bounding_box(bounds);
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() {
                *visual_bbox = bounds;
            }
        }
        let bar = BoundingBox { x: 1., y: 0., x2: 21., y2: 0. };
        assert_eq!(fraction_range(&characters, &bar), Some(0..characters.len()));
        let curve = ParagraphFinderCurve::new(bar, GraphicStateId(0), None, RenderScope::PageMainStream,
            RenderOrder::Original { order: 22, sub: 0 }, CtmId(0), CurveKind::Path { fill_background: false,
                stroke_path: true, evenodd: false, primitive_rect: None, segments: vec![], render_in_normal_mode: true });
        let paragraphs = classify_sample_paragraphs(styles, vec![characters], vec![curve], "plain text");
        let [LocalComposition::Formula(fraction)] = paragraphs[0].compositions.as_slice()
            else { panic!("a comma split the fraction") };
        assert_eq!(fraction.curves.len(), 1);
        assert_eq!(formula_text(&fraction.characters).unwrap(), "∥⟨x1∥,2Ly⟩2");
    }

    #[test]
    fn inner_product_keeps_its_comma_but_not_the_following_separator() {
        use super::*;
        let (styles, characters) = make_line("Take ⟨u, v⟩, then proceed.");
        let paragraphs = classify_sample_paragraphs(styles, vec![characters], vec![], "plain text");
        let formulas = paragraphs[0].compositions.iter().filter_map(|part| match part {
            LocalComposition::Formula(formula) => Some(formula_text(&formula.characters).unwrap()),
            LocalComposition::Line { .. } => None,
        }).collect::<Vec<_>>();
        assert_eq!(formulas, ["⟨u, v⟩"]);
    }

    #[test]
    fn detached_norm_joins_both_halves_in_original_order() {
        let (_, mut upper) = make_line("defining");
        let (_, mut lower) = make_line("∥∥ϕ∥∥");
        for (position, destination) in [(3, upper.len()), (0, 0)] {
            let mut top = lower.remove(position);
            let bottom = lower[position].bounding_box();
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = top.payload_mut() {
                *visual_bbox = BoundingBox { y: 9.35, y2: 19.35, ..*bottom };
            }
            upper.insert(destination, top);
        }
        let result = joined_math_lines(upper, lower);
        assert_eq!(super::formula_text(&result[0]).unwrap(), "defining");
        assert_eq!(super::formula_text(&result[1]).unwrap(), "∥∥ϕ∥∥");
        for (index, glyph) in result[1].iter().enumerate() {
            assert_eq!(*glyph.render_order(), RenderOrder::Original { order: index as i64, sub: 0 });
        }
    }

    #[test]
    fn detached_norm_does_not_move_prose_or_unrelated_strokes() {
        for (text, offset, height) in [("||", 0., 9.35), ("ff", 0., 9.35), ("∥x∥", 0., 9.35),
            ("∥∥", 0., 12.), ("∥∥", 1., 9.35), ("∥∥", 0., 0.)] {
            let (_, mut lower) = make_line(text);
            let mut top = lower.remove(0);
            let bottom = lower.last().unwrap().bounding_box();
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = top.payload_mut() {
                *visual_bbox = BoundingBox { x: bottom.x + offset, x2: bottom.x2 + offset, y: height, y2: height + 10.0 };
            }
            assert_eq!(joined_math_lines(vec![top], lower).len(), 2, "{text}");
        }
    }

    #[test]
    fn detached_hats_follow_the_letter_below_them_without_splitting_text_above() {
        for (upper_text, lower_text, accent_index, expected) in [
            ("ˆ", "ki and ki", 0, vec!["ki and kˆi"]),
            ("sect\u{302}ion", "Xi", 4, vec!["section", "X\u{302}i"]),
        ] {
            let (_, mut upper) = make_line(upper_text);
            let (_, lower) = make_line(lower_text);
            let target = lower[lower.len() - 2].bounding_box();
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = upper[accent_index].payload_mut() {
                *visual_bbox = BoundingBox { y: 10.4, y2: 11.5, ..*target };
            }
            let texts = joined_math_lines(upper, lower).iter().map(|characters|
                super::formula_text(characters).unwrap()).collect::<Vec<_>>();
            assert_eq!(texts, expected);
        }
    }

    #[test]
    fn spaced_decimal_after_a_comparison_keeps_its_point_with_the_digits() {
        for (text, expected) in [
            ("The score is exceeding 0. 950. And this shows", "0. 950"),
            ("The score is greater than 0. 85, so", "0. 85"),
            ("The score is above 0. 2023 was different.", "02023"),
            ("The score is above 0. 950 samples passed.", "0950"),
            ("We set it to 0. 125 samples remain.", "0125"),
            ("0. 950 samples", "0950"),
            ("See Fig. 10. 950 trials.", "10950"),
            ("The score is below 0.950.", "0.950"),
        ] {
            let (styles, characters) = make_line(text);
            let mut protected = vec![false; characters.len()];
            let mut reasons = vec![Vec::new(); characters.len()];
            extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
                &styles, false, false, &[], &mut reasons);
            assert_eq!(reasons.iter().flatten().any(|reason| *reason == super::FormulaProtectionReason::SpacedDecimal),
                expected.contains(". "), "{text}");
            let literal: String = text.chars().zip(protected)
                .filter_map(|(glyph, keep)| keep.then_some(glyph)).collect();
            assert_eq!(literal, expected, "{text}");
        }
    }

    #[test]
    fn inline_quantity_is_protected_without_marking_neighboring_prose() {
        let text = "Plain 10 × 10⁻³ scale of99.63% and 0.12 ± 0.03% at 380 ns with 5,100.5nm/RIU, 140 g / L, 3 ps/nm/km and 2 models [21–23]";
        let (styles, characters) = make_line(text);
        let mut is_formula = vec![false; characters.len()];
        extend_inline_protection(
            &characters,
            &mut is_formula,
            &vec![false; characters.len()],
            &styles,
            false,
            false,
            &[],
            &mut vec![Vec::new(); characters.len()],
        );

        let protected = text
            .chars()
            .enumerate()
            .filter_map(|(index, character)| is_formula[index].then_some(character))
            .collect::<String>();
        assert_eq!(protected, "10 × 10⁻³99.63%0.12 ± 0.03%380 ns5,100.5nm/RIU140 g / L3 ps/nm/km2[21–23]");
        assert!(!is_formula[0]);
        assert!(is_formula[text.chars().count() - 1]);
    }
}
