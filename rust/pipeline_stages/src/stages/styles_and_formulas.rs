//! Serial formula/style classification over `babeldoc-ir`.
use super::styles_and_formulas_config::StylesAndFormulasConfig;
use super::tree_metrics::*;
use crate::shared::formula_helper as fh;
use crate::shared::layout_helper::{
    self as lh, CharacterLike, LEFT_BRACKET, LayoutIndex, RIGHT_BRACKET, calculate_iou_for_boxes,
    flat_curve_overlaps_box, is_bullet_point, is_same_graphic_state, is_same_style,
};
use crate::{StageContext, StageError};
use babeldoc_ir::{
    BoundingBox, CharacterStyle, FontPool, Formula, FormulaId, FormulaPool,
    FormulaProtectionReason, GraphicOpPool, GraphicState, GraphicStateId, GraphicStatePool,
    ParagraphFinderCharacter, ParagraphFinderCharacterPayload, ParagraphFinderCurve,
    ParagraphFinderFormInstance, ParagraphFinderIrDocument, ParagraphFinderIrPage,
    ParagraphFinderParagraph, ParagraphFinderParagraphContent, ParagraphOrigin, RenderScope,
    StyleId, StylePool, StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload,
    StylesAndFormulasCurve, StylesAndFormulasFormInstance, StylesAndFormulasIrDocument,
    StylesAndFormulasIrPage, StylesAndFormulasParagraphContent, StylesAndFormulasStyledSourceText,
    graphic_states_equivalent,
};
use log::debug;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::LazyLock;

const LOG_TARGET: &str = "babeldoc.format.pdf.document_il.midend.styles_and_formulas";
static COMMA_FORMULA_REMOVE_PATTERN: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r"[0-9\[\],\s]").expect("literal formula cleanup regex"));
static TRANSLATABLE_FORMULA_PATTERN: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"^[, .]+$").expect("literal translatable punctuation regex")
});
static INLINE_PROTECTED_RUN: LazyLock<regex::Regex> = LazyLock::new(|| {
    let decimal = r"[+−±-]?\d+(?:,\d{3})*(?:\s*\.\s*\d+)?(?:[Ee][+−-]?\d+)?";
    let power = r"10\s*(?:\^?\s*[−+-]\s*\d+|\^\s*\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)";
    let product = format!(r"{decimal}\s*×(?:\s*(?:{power}|{decimal}))?");
    let unit = crate::translation::ordinary::measurement_unit_pattern();
    let quantity = format!(r"{decimal}(?:\s*±\s*{decimal})?\s*{unit}");
    let equation_quantity = format!(
        r"(?:[\p{{L}}_][\p{{L}}\p{{N}}_]*(?:[₀₁₂₃₄₅₆₇₈₉]+)?\s*[=≈≤≥]\s*)?{quantity}"
    );
    let bounded = r"(?i:(?:\b(?:min|max)\s*)?)[|∣]\s*[\p{L}\p{N}_]+(?:\s+[\p{L}\p{N}_]+)*\s*[|∣]";
    let relation = format!(r"{bounded}(?:\s*[=≈≤≥]\s*(?:{product}|{power}|{decimal}))?");
    regex::Regex::new(&format!(
        r"{relation}|{product}|\b{power}|{equation_quantity}|[+−-]?\d+(?:,\d{{3}})*(?:\.\d+)?(?:[Ee][+−-]?\d+)?",
    ))
    .expect("protected inline formula runs")
});
static INLINE_ARGUMENTS: LazyLock<regex::Regex> = LazyLock::new(|| {
    let value = r"[+−±-]?\s*(?:\p{L}[\p{N}_]*|\d+(?:\s*\.\s*\d+)?)";
    let expression = format!(r"{value}(?:\s*[-+−±×*/=<>≤≥≈]\s*{value})*");
    regex::Regex::new(&format!(
        r"^\s*\(\s*{expression}(?:\s*[,;]\s*{expression})*\s*\)"
    ))
    .expect("inline formula arguments")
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

/// An upper and a lower script may have the same x origin. After x sorting
/// their letters interleave, even with synthetic gaps inside one script. Keep
/// the complete cluster as source glyphs so both baselines survive reflow.
fn protect_stacked_scripts(
    characters: &[ParagraphFinderCharacter],
    is_formula: &mut [bool],
    corners: &mut [bool],
    styles: &StylePool,
) {
    for (index, base) in characters.iter().enumerate() {
        if corners[index] || !base.char_unicode_cow().is_some_and(|s| s.chars().count() == 1 && s.starts_with(char::is_alphabetic)) {
            continue;
        }
        let em = styles.get(*base.style()).font_size.unwrap_or_default();
        if em <= 0.0 { continue; }
        let origin = base.bounding_box();
        let mut right = origin.x2;
        let mut above = false;
        let mut below = false;
        let mut end = index + 1;
        for (i, ch) in characters.iter().enumerate().skip(index + 1) {
            if ch.is_synthetic_space() { continue; }
            let b = ch.bounding_box();
            let dy = (b.y - origin.y) / em;
            if b.x - right > em * 0.25 || b.x < origin.x2 - 0.3 * em
                || !(0.12..=0.95).contains(&dy.abs())
                || !styles.get(*ch.style()).font_size.is_some_and(|size| size <= 0.92 * em)
                || !ch.char_unicode_cow().is_some_and(|s| s.starts_with(char::is_alphanumeric))
            { break; }
            if b.x - origin.x2 <= 0.35 * em {
                above |= dy > 0.0;
                below |= dy < 0.0;
            }
            right = right.max(b.x2);
            end = i + 1;
        }
        if above && below {
            is_formula[index..end].fill(true);
            corners[index + 1..end].fill(true);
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

fn extend_inline_protection(
    characters: &[ParagraphFinderCharacter],
    is_formula: &mut [bool],
    is_corner_mark: &[bool],
    styles: &StylePool,
    bibliography: bool,
    caption: bool,
    list_reasons: Option<&mut [Vec<FormulaProtectionReason>]>,
) {
    let mut text = String::new();
    let mut offsets = Vec::with_capacity(characters.len() + 1);
    for character in characters {
        offsets.push(text.len());
        text.push_str(character.char_unicode_cow().as_deref().unwrap_or_default());
    }
    offsets.push(text.len());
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
    if let Some(reasons) = list_reasons
        && let Some(marker) = super::paragraph_finder::list_marker_range(&text)
    {
        let start = offsets.partition_point(|offset| *offset < marker.start);
        let end = offsets.partition_point(|offset| *offset < marker.end);
        is_formula[start..end].fill(true);
        for glyph in &mut reasons[start..end] { glyph.push(FormulaProtectionReason::ListMarker); }
    }
    if caption {
        // Panel letters, including a standalone “a”, are identifiers. Leave
        // the surrounding caption prose available for translation.
        static PANEL: LazyLock<regex::Regex> = LazyLock::new(|| {
            regex::Regex::new(r"[（(]\s*[A-Za-z]\s*[)）]|\b[A-Za-z][)）]").unwrap()
        });
        for panel in PANEL.find_iter(&text) {
            let start = offsets.partition_point(|offset| *offset < panel.start());
            let end = offsets.partition_point(|offset| *offset < panel.end());
            is_formula[start..end].fill(true);
        }
    }
    static SUBSCRIPT_FORMULA: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\b(?:[A-Z][a-z]?)+[₀-₉]+(?:[A-Z][a-z]?[₀-₉]*)*").unwrap()
    });
    let chemical = SUBSCRIPT_FORMULA.find_iter(&text)
        .filter(|m| !text[m.end()..].starts_with(char::is_alphanumeric))
        .map(|m| m.range());
    let quantities = INLINE_PROTECTED_RUN.find_iter(&text).map(|m| m.range());
    let references = crate::translation::reference::inline_references(&text).map(|r| r.identifier);
    let name = crate::translation::author_names::biography_name(&text);
    for run in chemical.chain(quantities).chain(references).chain(name) {
        let start = offsets.partition_point(|offset| *offset < run.start);
        let end = offsets.partition_point(|offset| *offset < run.end);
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
        if !is_corner_mark[index]
            || is_corner_mark[index - 1]
            || !single_letter
            || (index >= 2 && alphanumeric(index - 2) && !is_formula[index - 2])
        {
            continue;
        }
        is_formula[index - 1] = true;
        let size = styles
            .get(*base.style())
            .font_size
            .unwrap_or_default();
        let displaced = (base.bounding_box().y - characters[index].bounding_box().y).abs()
            > size * 0.08;
        if !displaced {
            continue;
        }
        let script_end =
            index + is_corner_mark[index..].iter().take_while(|&&script| script).count();
        if let Some(args) = INLINE_ARGUMENTS.find(&text[offsets[script_end]..]) {
            let end = offsets.partition_point(|start| *start < offsets[script_end] + args.end());
            is_formula[index - 1..end].fill(true);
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
    caption: bool,
    list_start: bool,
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
            character_formula = mapped && !in_formula_state;
            if !character_formula {
                let middle = fh::start_char_with_matcher(
                    unicode,
                    &config.font_mapper,
                    hit,
                    config.formula_matcher.as_deref(),
                )? || unicode.starts_with(',');
                character_formula = middle && in_formula_state;
            }
        }
        let visual = need(character.char_visual_bbox(), "visual_bbox.box")?;
        let actual = *character.bounding_box();
        let style = styles.get(*character.style());
        let font_formula = style
            .font_key
            .as_ref()
            .is_some_and(|id| formula_font_ids.contains(id));
        let vertical_formula = *character.vertical();
        let bbox_mismatch = actual.x > visual.x2
            || actual.x2 < visual.x
            || actual.y > visual.y2
            || actual.y2 < visual.y;
        let mut is_formula = character_formula
            || font_formula
            || vertical_formula
            || (unicode_owned.is_none() && in_formula_state)
            || bbox_mismatch;

        let previous = index.checked_sub(1).map(|idx| &characters[idx]);
        let next = characters.get(index + 1);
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
    extend_inline_protection(characters, &mut is_formula_tags, &corner_mark_flags, styles,
        bibliography, caption, list_start.then_some(char_reasons.as_mut_slice()));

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

fn expanded_box(formula_box: &BoundingBox, tolerance: f64) -> BoundingBox {
    BoundingBox {
        x: formula_box.x - tolerance,
        y: formula_box.y - tolerance,
        x2: formula_box.x2 + tolerance,
        y2: formula_box.y2 + tolerance,
    }
}

fn calculate_element_formula_iou(
    element_box: &BoundingBox,
    formula_box: &BoundingBox,
    tolerance: f64,
) -> Result<f64, StageError> {
    let expanded = expanded_box(formula_box, tolerance);
    calculate_iou_for_boxes(element_box, &expanded).map_err(failed)
}

fn is_element_contained_exact(
    element_box: &BoundingBox,
    formula_box: &BoundingBox,
    threshold: f64,
) -> Result<bool, StageError> {
    Ok(calculate_iou_for_boxes(element_box, formula_box).map_err(failed)? >= threshold)
}

fn is_element_contained_in_formula(
    element_box: &BoundingBox,
    formula_box: &BoundingBox,
) -> Result<bool, StageError> {
    Ok(calculate_element_formula_iou(element_box, formula_box, 2.0)? >= 0.95)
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

fn calculate_element_formula_distance(element_box: &BoundingBox, formula_box: &BoundingBox) -> f64 {
    let dx = if element_box.x2 < formula_box.x {
        formula_box.x - element_box.x2
    } else if element_box.x > formula_box.x2 {
        element_box.x - formula_box.x2
    } else {
        0.0
    };
    let dy = if element_box.y2 < formula_box.y {
        formula_box.y - element_box.y2
    } else if element_box.y > formula_box.y2 {
        element_box.y - formula_box.y2
    } else {
        0.0
    };
    (dx * dx + dy * dy).sqrt()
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
    f.bounding_box = fh::compute_formula_bounding_box(&f.characters).map_err(failed)?;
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
        if !uri.starts_with("https://") && !uri.starts_with("http://") { continue; }
        for (offset, _) in compact.match_indices(uri) {
            let start = positions.partition_point(|p| p.0 < offset);
            let end = positions.partition_point(|p| p.0 < offset + uri.len());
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

fn classify(
    page: &ParagraphFinderIrPage,
    fonts: &FontPool,
    config: &StylesAndFormulasConfig,
    paragraphs: &mut [LocalParagraph],
) -> Result<(), StageError> {
    if paragraphs.is_empty() {
        return Ok(());
    }
    let (page_ids, xs) = font_ids(page, fonts, config)?;
    for p in paragraphs {
        if *p.source.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        let mut out = Vec::new();
        let mut first_bullet = false;
        let ids = match p.source.scope() {
            RenderScope::FormXobject { xobj_id } => xs.get(&xobj_id.0).unwrap_or(&page_ids),
            RenderScope::PageMainStream => &page_ids,
        };
        let existing = std::mem::take(&mut p.compositions);
        let layout = match p.source.origin() {
            ParagraphOrigin::DocumentText { raw_layout_label, .. } => Some(raw_layout_label.as_str()),
            ParagraphOrigin::ContentFilterHint { .. } => None,
        };
        let bibliography = lh::reference_entry_label(layout).is_some();
        let list_item = lh::is_list_item(layout);
        let caption = matches!(layout, Some("figure_caption" | "figure_title" | "table_caption"
            | "caption" | "caption_hybrid" | "image_caption"));
        let urls = linked_url_ranges(&existing, &config.link_uris);
        for (index, comp) in existing.into_iter().enumerate() {
            let LocalComposition::Line {
                bounding_box,
                characters,
            } = comp
            else {
                out.push(comp);
                continue;
            };
            let (mut tags, bullet) = classify_characters_in_composition(
                config,
                &characters,
                page.styles(),
                ids,
                first_bullet,
                bibliography,
                caption,
                list_item && index == 0,
            )?;
            for range in &urls[index] {
                for tag in &mut tags[range.clone()] { tag.0 = true; }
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
            let mut marker = tags[0].2.contains(&FormulaProtectionReason::ListMarker);
            for (glyph, (formula, is_corner, protections)) in characters.into_iter().zip(tags) {
                let is_marker = protections.contains(&FormulaProtectionReason::ListMarker);
                if formula != tag || is_marker != marker {
                    out.push(make_local_comp(
                        std::mem::take(&mut current),
                        tag,
                        Some(index as i64),
                        corner,
                        std::mem::take(&mut reasons),
                    )?);
                    corner = false;
                    tag = formula;
                    marker = is_marker;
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
    }
    Ok(())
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
        let existing = std::mem::take(&mut p.compositions);
        let mut out = Vec::new();
        for comp in existing {
            let LocalComposition::Formula(f) = comp else {
                out.push(comp);
                continue;
            };
            let text = formula_text(&f.characters)?;
            if formula_layout(&f.characters)
                || !text.contains(',')
                // A thousands separator belongs to the same protected measurement.
                || INLINE_PROTECTED_RUN.find(text.trim()).is_some_and(|m| m.as_str() == text.trim())
                || COMMA_FORMULA_REMOVE_PATTERN
                    .replace_all(&text, "")
                    .is_empty()
            {
                out.push(LocalComposition::Formula(f));
                continue;
            }
            let mut current = Vec::new();
            let mut level = 0usize;
            let line_id = f.line_id;
            let reasons = f.protection_reasons;
            let protected_commas = script_commas(&f.characters);
            for (index, ch) in f.characters.into_iter().enumerate() {
                let text = ch.char_unicode_cow();
                let s = text.as_deref();
                if s.is_some_and(|s| LEFT_BRACKET.contains(&s)) {
                    level += 1;
                    current.push(ch);
                } else if s.is_some_and(|s| RIGHT_BRACKET.contains(&s)) {
                    level = level.saturating_sub(1);
                    current.push(ch);
                } else if s == Some(",") && level == 0 && !protected_commas.contains(&index) {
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
                if a.line_id != b.line_id
                    || a.protection_reasons.contains(&FormulaProtectionReason::ListMarker)
                    || b.protection_reasons.contains(&FormulaProtectionReason::ListMarker)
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

fn linked_numeric_source(character: &StylesAndFormulasCharacter) -> bool {
    let Some(anchor) = *character.link_anchor_id() else {
        return false;
    };
    let text = character.char_unicode_cow().unwrap_or_default();
    !text.is_empty()
        && *character.link_anchor_id() == Some(anchor)
        && text.chars().all(|ch| {
            ch.is_ascii_digit() || ch.is_whitespace() || "[]()–—-.,;".contains(ch)
        })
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

fn assign_elements(
    paragraphs: &mut [LocalParagraph],
    curves: &mut Vec<ParagraphFinderCurve>,
    forms: &mut Vec<ParagraphFinderFormInstance>,
) -> Result<(), StageError> {
    let mut formula_locs: Vec<(usize, usize, BoundingBox, RenderScope)> = Vec::new();
    for (p_idx, p) in paragraphs.iter().enumerate() {
        if *p.source.ocr_state() != babeldoc_ir::ParagraphOcrState::VisibleVector {
            continue;
        }
        for (c_idx, comp) in p.compositions.iter().enumerate() {
            if let LocalComposition::Formula(f) = comp {
                formula_locs.push((p_idx, c_idx, f.bounding_box, p.source.scope().clone()));
            }
        }
    }
    let curve_len = curves.len();
    let form_len = forms.len();
    let mut remove_curve = BTreeSet::new();
    let mut remove_form = BTreeSet::new();
    let mut assignments: BTreeMap<usize, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
    let mut assignment_order = Vec::new();

    for (is_curve, n) in [(true, curve_len), (false, form_len)] {
        for i in 0..n {
            let (b, scope) = if is_curve {
                (*curves[i].bounding_box(), curves[i].scope().clone())
            } else {
                (*forms[i].bounding_box(), forms[i].scope().clone())
            };
            let mut candidates = Vec::new();
            for (j, (_, _, fb, owner_scope)) in formula_locs.iter().enumerate() {
                if scope != *owner_scope {
                    continue;
                }
                if is_element_contained_exact(&b, fb, 0.95)? {
                    candidates.push((j, 0, lh::calculate_iou_for_boxes(&b, fb)?));
                } else if is_element_contained_in_formula(&b, fb)? {
                    let distance = calculate_element_formula_distance(&b, fb);
                    candidates.push((j, 1, 0.5 + 0.4 * (1. - distance / 100.).max(0.)));
                } else if is_curve && let Some(score) = flat_curve_formula_score(&b, fb) {
                    candidates.push((j, 2, score));
                }
            }
            candidates.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.total_cmp(&a.2)));
            if let Some((j, _, _)) = candidates.first() {
                let entry = assignments.entry(*j).or_insert_with(|| {
                    assignment_order.push(*j);
                    (Vec::new(), Vec::new())
                });
                if is_curve {
                    entry.0.push(i);
                } else {
                    entry.1.push(i);
                }
            }
        }
    }

    for j in assignment_order {
        let (cis, fis) = assignments
            .remove(&j)
            .ok_or_else(|| StageError::failed("formula assignment"))?;
        let (p_idx, c_idx, _, _) = formula_locs[j];
        let LocalComposition::Formula(f) = &mut paragraphs[p_idx].compositions[c_idx] else {
            unreachable!();
        };
        for i in cis {
            f.curves.push(curves[i].clone());
            remove_curve.insert(i);
        }
        for i in fis {
            f.forms.push(forms[i].clone());
            remove_form.insert(i);
        }
    }

    let mut remaining_curves = Vec::with_capacity(curve_len - remove_curve.len());
    for (i, c) in std::mem::take(curves).into_iter().enumerate() {
        if !remove_curve.contains(&i) {
            remaining_curves.push(c);
        }
    }
    *curves = remaining_curves;

    let mut remaining_forms = Vec::with_capacity(form_len - remove_form.len());
    for (i, f) in std::mem::take(forms).into_iter().enumerate() {
        if !remove_form.contains(&i) {
            remaining_forms.push(f);
        }
    }
    *forms = remaining_forms;
    Ok(())
}

fn remove_lines(
    layouts: &[babeldoc_ir::ParagraphFinderLayoutRegion],
    paragraphs: &[LocalParagraph],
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
    for curve in std::mem::take(curves) {
        let b = *curve.bounding_box();
        let protected =
            lh::is_curve_in_figure_table_layout_with_threshold(Some(&b), &index, &map, protection)?;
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

#[derive(Clone, Copy)]
enum State {
    Selected(GraphicStateId),
    Absent,
}

enum Base {
    Selected(StyleId),
    New {
        font_key: Option<String>,
        font_size: Option<f64>,
        state: Option<State>,
    },
}

impl Base {
    fn font_key(&self, styles: &StylePool) -> Option<String> {
        match self {
            Self::Selected(id) => styles.get(*id).font_key.clone(),
            Self::New { font_key, .. } => font_key.clone(),
        }
    }
    fn size(&self, styles: &StylePool) -> Option<f64> {
        match self {
            Self::Selected(id) => styles.get(*id).font_size,
            Self::New { font_size, .. } => *font_size,
        }
    }
    fn state(&self, styles: &StylePool) -> Option<State> {
        match self {
            Self::Selected(id) => Some(State::Selected(styles.get(*id).graphic_state)),
            Self::New { state, .. } => *state,
        }
    }
    fn resolve_graphic_state(
        self,
        styles: &StylePool,
        graphic_states: &mut GraphicStatePool,
    ) -> GraphicStateId {
        match self {
            Self::Selected(id) => styles.get(id).graphic_state,
            Self::New { state, .. } => match state {
                Some(State::Selected(id)) => id,
                Some(State::Absent) | None => graphic_states.push(GraphicState::Absent),
            },
        }
    }
}

fn state_matches(
    left: State,
    right: State,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<bool, StageError> {
    let left_gs = match left {
        State::Selected(id) => graphic_states.get(id),
        State::Absent => &GraphicState::Absent,
    };
    let right_gs = match right {
        State::Selected(id) => graphic_states.get(id),
        State::Absent => &GraphicState::Absent,
    };
    Ok(graphic_states_equivalent(left_gs, right_gs, graphic_ops)?)
}

fn merge_base(
    first: Base,
    second: StyleId,
    styles: &StylePool,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<Base, StageError> {
    let a = first.size(styles);
    if a.is_none() {
        return Ok(Base::Selected(second));
    }
    let b = styles.get(second).font_size;
    if b.is_none() {
        return Ok(first);
    }
    let fid = first.font_key(styles);
    let sfid = styles.get(second).font_key.clone();
    let state1 = first.state(styles);
    let state2 = Some(State::Selected(styles.get(second).graphic_state));
    let state = match (state1, state2) {
        (None, s) | (s, None) => s,
        (Some(a), Some(b)) => Some(if state_matches(a, b, graphic_states, graphic_ops)? {
            a
        } else {
            State::Absent
        }),
    };
    Ok(Base::New {
        font_key: if fid == sfid { fid } else { None },
        font_size: if (a.unwrap() - b.unwrap()).abs() < 0.02 {
            a
        } else {
            None
        },
        state,
    })
}

fn mode<T: Clone + PartialEq>(values: &[T]) -> Option<T> {
    let mut best = None;
    let mut count = 0;
    for x in values {
        let n = values.iter().filter(|y| *y == x).count();
        if n > count {
            count = n;
            best = Some(x.clone());
        }
    }
    best
}

fn mode_option_string<T: std::borrow::Borrow<Option<String>>>(
    values: &[T],
) -> Option<Option<String>> {
    let mut counts = HashMap::<Option<&str>, (usize, usize)>::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        let entry = counts
            .entry(value.borrow().as_deref())
            .or_insert((0, index));
        entry.0 += 1;
    }
    counts
        .into_iter()
        .max_by_key(|(_, (count, first_index))| (*count, std::cmp::Reverse(*first_index)))
        .map(|(value, _)| value.map(str::to_owned))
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

fn run_styles(
    page: &mut StylesAndFormulasIrPage,
    graphic_states: &mut GraphicStatePool,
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
        let mut source = Vec::new();
        for comp in page.paragraphs()[p_idx].content() {
            if let StylesAndFormulasParagraphContent::StyledSourceText { value } = comp {
                for ch in value.characters() {
                    source.push(*ch.style());
                }
            }
        }
        let base_id = if let Some(&first) = source.first() {
            let mut base = Base::Selected(first);
            for &style_id in source.iter().skip(1) {
                base = merge_base(base, style_id, page.styles(), graphic_states, graphic_ops)?;
            }
            // Resolve font_key and font_size modes before pushing into the deduplicating StylePool
            // so shared character styles are never aliased or mutated in place.
            let mut font_key = base.font_key(page.styles());
            let mut font_size = base.size(page.styles());
            let graphic_state = base.resolve_graphic_state(page.styles(), graphic_states);
            if font_key.is_none() {
                let values = source
                    .iter()
                    .map(|id| page.styles().get(*id).font_key.clone())
                    .collect::<Vec<_>>();
                font_key = mode_option_string(&values).flatten();
            }
            if font_size.is_none() {
                let values = source
                    .iter()
                    .map(|id| page.styles().get(*id).font_size)
                    .collect::<Vec<_>>();
                font_size = mode(&values).flatten();
            }
            Some(page.styles_mut().push(CharacterStyle {
                graphic_state,
                font_key,
                font_size,
            }))
        } else {
            None
        };
        page.paragraphs_mut()[p_idx].set_style(base_id);

        let in_bibliography = matches!(
            page.paragraphs()[p_idx].origin(),
            ParagraphOrigin::DocumentText { raw_layout_label, .. }
                if lh::reference_entry_label(Some(raw_layout_label)).is_some()
        );
        let existing = std::mem::take(page.paragraphs_mut()[p_idx].content_mut());
        let mut out = Vec::new();
        let mut current = Vec::new();
        let mut current_style: Option<StyleId> = None;
        let mut current_literal = false;
        let mut current_link = None;
        for comp in existing {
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
                        let style = if i == 0 && current.is_empty() && out.is_empty()
                            && let Some(next) = value.characters().get(1)
                            && lh::drop_cap_pair(&ch, next)
                        { *next.style() } else { *ch.style() };
                        let anchor = ch.link_anchor_id().filter(|id| *id > 0);
                        // Keep every text-link boundary attached to its source glyphs. A
                        // translated rich-text segment inherits this anchor in Translation.
                        let literal = !(in_bibliography && anchor.is_some())
                            && linked_numeric_source(&ch);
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
        page.paragraphs_mut()[p_idx].set_content(out);
    }
    let _ = is_same_graphic_state;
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
    let mut graphic_states = std::mem::take(document.graphic_states_mut());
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

        classify(&pf_page, document.fonts(), config, &mut local_paras)?;
        comma_formulas(&mut local_paras)?;
        merge_formulas(&mut local_paras)?;
        if !config.skip_formula_offset_calculation {
            offsets(&mut local_paras)?;
        }
        translatable(&mut local_paras)?;
        update_all(&mut local_paras)?;
        assign_elements(&mut local_paras, &mut curves, &mut forms)?;
        if config.remove_non_formula_lines {
            remove_lines(pf_page.layouts(), &local_paras, &mut curves, config)?;
        }
        if !config.skip_formula_offset_calculation {
            offsets(&mut local_paras)?;
        }
        update_all(&mut local_paras)?;

        // Freeze finalized formulas into page-local FormulaPool (`F1`, line_id kept stage-local).
        let mut formula_pool = FormulaPool::new();
        let mut sf_paragraphs = Vec::with_capacity(local_paras.len());
        for p in local_paras {
            let mut content = Vec::with_capacity(p.compositions.len());
            for comp in p.compositions {
                match comp {
                    LocalComposition::Formula(f) => {
                        let formula = Formula {
                            bounding_box: f.bounding_box,
                            characters: f.characters.into_iter().map(to_sf_character).collect(),
                            curves: f.curves.into_iter().map(to_sf_curve).collect(),
                            forms: f.forms.into_iter().map(to_sf_form).collect(),
                            x_offset: f.x_offset,
                            y_offset: f.y_offset,
                            x_advance: f.x_advance,
                            protection_reasons: f.protection_reasons,
                        };
                        let id: FormulaId = formula_pool.push(formula);
                        content.push(StylesAndFormulasParagraphContent::Formula { id });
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
            sf_paragraphs.push(p.source.into_styles_and_formulas(content));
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

        run_styles(&mut sf_page, &mut graphic_states, document.graphic_ops())?;
        sf_pages.push(sf_page);
        context.report_progress(1, Some(total))?;
    }

    document.set_graphic_states(graphic_states);
    Ok(document.into_styles_and_formulas(sf_pages))
}

#[cfg(test)]
mod layout_regression_tests {
    use babeldoc_ir::{
        BoundingBox, CharacterStyle, GraphicStateId, ParagraphFinderCharacter,
        ParagraphFinderCharacterPayload, RenderOrder, RenderScope, SourceRenderMode,
        SourceVisibilitySignals, StylePool, UnicodeDecodeStatus,
    };
    use super::{
        extend_inline_protection, flat_curve_formula_score, flat_curve_overlaps_composition,
    };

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
    fn panel_letters_are_literal_only_in_captions() {
        let text = "(a) a river; b) a delta (data) （C）";
        let (styles, characters) = make_line(text);
        for caption in [true, false] {
            let mut protected = vec![false; characters.len()];
            extend_inline_protection(&characters, &mut protected, &vec![false; characters.len()],
                &styles, false, caption, None);
            let literal: String = text.chars().zip(protected)
                .filter_map(|(ch, keep)| keep.then_some(ch)).collect();
            assert_eq!(literal, if caption { "(a)b)（C）" } else { "" });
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
                &styles, false, false, Some(&mut protections));
            let marker: String = text.chars().zip(protections).filter_map(|(glyph, reasons)|
                reasons.contains(&super::FormulaProtectionReason::ListMarker).then_some(glyph)).collect();
            assert_eq!(marker, expected, "{text}");
            let literal: String = text.chars().zip(protected)
                .filter_map(|(ch, keep)| keep.then_some(ch)).collect();
            assert_eq!(literal, expected, "{text}");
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
            classify(&page, &FontPool::default(), &config, &mut paragraphs).unwrap();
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
            &styles, false, false, None);
        let literal: String = text.chars().zip(protected)
            .filter_map(|(ch, keep)| keep.then_some(ch)).collect();
        assert_eq!(literal, "H₂OAl₂O₃CO₂");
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
            None,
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

