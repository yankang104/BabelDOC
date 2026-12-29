//! Serial paragraph construction over `babeldoc-ir`.
use super::paragraph_finder_inputs::{DebugIdSource, ParagraphFinderInputs};
use super::invisible_text_filter::{normalize_box, outside_crop};
use super::tree_metrics::*;
use crate::shared::layout_helper::{
    self as lh, CharacterLike, HEIGHT_NOT_USFUL_CHAR_IN_CHAR, Layout, LayoutIndex, SPACE_REGEX,
    UnicodePart,
};
use crate::shared::style::{INDIGO, PaletteColor};
use crate::translation::paragraph_helpers::{preserve_source_text, sentence_continues};
use crate::{StageContext, StageError};
use babeldoc_ir::{
    BoundingBox, DebugId, DebugRectangleGeometry, FontPool, GraphicOpPool, GraphicStateId,
    GraphicStatePool, LayoutId, LayoutParserIrDocument, LayoutParserIrPage,
    ParagraphFinderCharacter, ParagraphFinderCharacterPayload, ParagraphFinderDebugRectangle,
    ParagraphFinderIrDocument, ParagraphFinderIrPage, ParagraphFinderLayoutRegion,
    ParagraphFinderLine, ParagraphFinderParagraph, ParagraphFinderParagraphContent, ParagraphId,
    ParagraphLayoutRole, ParagraphOrigin, RenderOrder, RenderScope, UnicodeDecodeStatus,
};
use log::{error, warn};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

mod algorithm;
mod caption_lines;
mod lists;
mod page_roles;
mod section_body;
mod spacing;
mod table_headers;
#[cfg(test)]
mod math_row_tests;
#[cfg(test)]
mod table_header_tests;
pub(crate) use lists::numbered_prefixes;
#[cfg(test)]
pub(crate) use lists::list_marker_range;

const LOG_TARGET: &str = "babeldoc.format.pdf.document_il.midend.paragraph_finder";
static CID_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\(cid:\d+\)$").expect("literal CID regex"));
static DOTS_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\.{20,}").expect("literal dots regex"));

fn median(xs: &[f64]) -> f64 {
    match xs.len() {
        0 => 0.,
        n if n % 2 == 1 => xs[n / 2],
        n => (xs[n / 2 - 1] + xs[n / 2]) / 2.,
    }
}

fn python_space(c: char) -> bool {
    matches!(
        c as u32,
        0x09..=0x0d
            | 0x1c..=0x20
            | 0x85
            | 0xa0
            | 0x1680
            | 0x2000..=0x200a
            | 0x2028..=0x2029
            | 0x202f
            | 0x205f
            | 0x3000
    )
}

fn space(s: &str) -> bool {
    !s.is_empty() && s.chars().all(python_space)
}

fn id(ids: &mut dyn DebugIdSource) -> Result<String, StageError> {
    let id = ids.next_id()?;
    if id.len() != 5
        || !id
            .chars()
            .all(|c| "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz".contains(c))
    {
        return Err(StageError::failed(
            "injected debug ID must be five Base58 characters",
        ));
    }
    Ok(id)
}

fn char_visual(c: &ParagraphFinderCharacter) -> Result<BoundingBox, StageError> {
    need(c.char_visual_bbox(), "character.visual_bbox")
}

fn char_scope(c: &ParagraphFinderCharacter) -> Option<&RenderScope> {
    match c.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { scope, .. } => Some(scope),
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => None,
    }
}

fn visible_source_ink(ch: &ParagraphFinderCharacter) -> Option<(&BoundingBox, &RenderScope)> {
    use babeldoc_ir::SourceRenderMode;
    let ParagraphFinderCharacterPayload::SourceGlyph {
        visual_bbox: ink, scope, render_mode, visibility, ..
    } = ch.payload() else { return None; };
    if ink.x2 <= ink.x || ink.y2 <= ink.y || visibility.ca_zero || visibility.clipped
        || visibility.occluded_by_bg || matches!(render_mode, SourceRenderMode::Invisible | SourceRenderMode::ClipOnly)
    {
        return None;
    }
    Some((ink, scope))
}

fn is_skipped_cid_122_125(c: &ParagraphFinderCharacter) -> bool {
    match c.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { decode, .. } => match decode {
            UnicodeDecodeStatus::FallbackCid { cid } => matches!(cid, 122..=125),
            UnicodeDecodeStatus::Decoded { text } => {
                matches!(
                    text.as_str(),
                    "(cid:122)" | "(cid:123)" | "(cid:124)" | "(cid:125)"
                )
            }
        },
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => false,
    }
}

fn is_cid_character(c: &ParagraphFinderCharacter) -> bool {
    match c.payload() {
        ParagraphFinderCharacterPayload::SourceGlyph { decode, .. } => match decode {
            UnicodeDecodeStatus::FallbackCid { .. } => true,
            UnicodeDecodeStatus::Decoded { text } => CID_PATTERN.is_match(text),
        },
        ParagraphFinderCharacterPayload::SyntheticSpace { .. } => false,
    }
}

fn text_chars(cs: &[ParagraphFinderCharacter]) -> String {
    let mut out = String::new();
    for c in cs {
        if let Some(s) = c.char_unicode_cow() {
            out.push_str(&s);
        }
    }
    out
}

fn layout_role_from_label(label: &str) -> ParagraphLayoutRole {
    if is_body_layout_label(label) || lh::is_list_item(Some(label)) {
        return ParagraphLayoutRole::LlmBody;
    }
    match label {
        "title" => ParagraphLayoutRole::Title,
        _ => ParagraphLayoutRole::OtherText {
            label: label.to_owned(),
        },
    }
}

fn is_body_layout_label(label: &str) -> bool {
    matches!(label, "text" | "plain text" | "paragraph_hybrid")
        || label.starts_with("cross_column_body:")
}

fn paragraph_text(paragraph: &WorkingParagraph) -> String {
    if let Some(text) = &paragraph.unicode {
        return text.clone();
    }
    paragraph
        .lines
        .iter()
        .map(|line| text_chars(line.characters()))
        .collect::<Vec<_>>()
        .join(" ")
}

fn typical_character_height(paragraph: &WorkingParagraph) -> Option<f64> {
    let mut heights = paragraph
        .lines
        .iter()
        .flat_map(|line| line.characters())
        .filter_map(|character| {
            let text = character.char_unicode_cow()?;
            text.chars()
                .any(char::is_alphanumeric)
                .then(|| {
                    let bounds = character.bounding_box();
                    bounds.y2 - bounds.y
                })
        })
        .filter(|height| height.is_finite() && *height > 0.0)
        .collect::<Vec<_>>();
    if heights.is_empty() {
        return None;
    }
    heights.sort_by(f64::total_cmp);
    Some(heights[heights.len() / 2])
}

fn is_cross_column_continuation(
    first: &WorkingParagraph,
    second: &WorkingParagraph,
) -> bool {
    if !is_body_layout_label(&first.raw_layout_label)
        || !is_body_layout_label(&second.raw_layout_label)
        || first.raw_layout_label.starts_with("cross_column_body:")
        || second.raw_layout_label.starts_with("cross_column_body:")
        || first.vertical
        || second.vertical
        || first.scope != second.scope
    {
        return false;
    }
    let (Some(first_box), Some(second_box)) = (first.bounding_box, second.bounding_box) else {
        return false;
    };
    let first_text = paragraph_text(first);
    let second_text = paragraph_text(second);
    let (Some(first_height), Some(second_height)) = (
        typical_character_height(first),
        typical_character_height(second),
    ) else {
        return false;
    };
    let first_width = first_box.x2 - first_box.x;
    let second_width = second_box.x2 - second_box.x;

    first_box.x2 + 8.0 < second_box.x
        && second_box.y2 - first_box.y > 20.0
        && first_width > 0.0
        && second_width > 0.0
        && (first_width - second_width).abs() <= 0.3 * first_width.max(second_width)
        && (first_height - second_height).abs() <= 0.2 * first_height.max(second_height)
        && first_text.chars().count() >= 8
        && !preserve_source_text(&first_text)
        && !preserve_source_text(&second_text)
        && sentence_continues(&first_text, &second_text)
}

// A PDF content stream can paint the right column before the left. Only
// rotate contiguous runs when geometry AND a continuation agree. Leave
// figures, full-width headings, unrelated regions and drawing order alone.
fn order_reversed_columns(rows: &mut [WorkingParagraph]) {
    let in_column = |p: &WorkingParagraph, column: BoundingBox| {
        !p.vertical && (is_body_layout_label(&p.raw_layout_label)
            || matches!(p.raw_layout_label.as_str(), "title" | "title_hybrid" | "paragraph_title"))
            && p.bounding_box.is_some_and(|b| b.x >= column.x - 5. && b.x2 <= column.x2 + 5.)
    };
    for left in 1..rows.len() {
        let Some(l) = rows[left].bounding_box else { continue };
        if !is_body_layout_label(&rows[left].raw_layout_label) || rows[left].vertical
            || rows.get(left + 1).is_some_and(|p| in_column(p, l)) { continue; }
        let mut middle = left;
        while middle > 0 && in_column(&rows[middle - 1], l) { middle -= 1; }
        if middle == 0 { continue; }
        let Some(r) = rows[middle - 1].bounding_box else { continue };
        if r.x <= l.x2 + 8. || r.y >= l.y2 { continue; }
        let mut right = middle;
        while right > 0 && in_column(&rows[right - 1], r) { right -= 1; }
        if right < middle && is_cross_column_continuation(&rows[left], &rows[right])
            && rows[right..=left].iter().all(|p| p.scope == rows[left].scope)
        {
            rows[right..=left].rotate_left(middle - right);
        }
    }
}

fn mark_cross_column_continuations(paragraphs: &mut [WorkingParagraph]) {
    order_reversed_columns(paragraphs);
    let body_indices = paragraphs
        .iter()
        .enumerate()
        .filter_map(|(index, paragraph)| {
            (is_body_layout_label(&paragraph.raw_layout_label)
                && !preserve_source_text(&paragraph_text(paragraph))).then_some(index)
        })
        .collect::<Vec<_>>();
    let mut group = 0usize;
    for pair in body_indices.windows(2) {
        let (first_index, second_index) = (pair[0], pair[1]);
        if !paragraphs[first_index + 1..second_index].iter().any(|p| matches!(p.raw_layout_label.as_str(),
            "title" | "doc_title" | "paragraph_title" | "title_hybrid")) && is_cross_column_continuation(
            &paragraphs[first_index],
            &paragraphs[second_index],
        ) {
            paragraphs[first_index].raw_layout_label =
                format!("cross_column_body:{group}:start");
            paragraphs[second_index].raw_layout_label =
                format!("cross_column_body:{group}:continuation");
            group += 1;
        }
    }
}

fn order_horizontal_line(mut cs: Vec<ParagraphFinderCharacter>) -> Vec<ParagraphFinderCharacter> {
    if cs.iter().any(|ch| *ch.vertical() || ch.char_unicode_cow().is_some_and(|text| {
        text.chars().any(|c| matches!(c, '\u{0590}'..='\u{08ff}' | '\u{200f}' | '\u{202b}' | '\u{202e}' | '\u{2067}' | '\u{fb1d}'..='\u{fdff}' | '\u{fe70}'..='\u{feff}' | '\u{10800}'..='\u{10fff}' | '\u{1e800}'..='\u{1efff}'))
    })) { return cs; }
    cs.sort_by(|a,b| a.bounding_box().x.total_cmp(&b.bounding_box().x));
    // Some producers paint a blank at a text anchor on top of the first
    // letter. It has no horizontal extent between letters, but sorting can
    // move it inside a word and its font can trigger a false superscript.
    cs.dedup_by(|ch, previous| {
        if ch.char_unicode_cow().as_deref() != Some(" ")
            || !previous.char_unicode_cow().is_some_and(|s| s.ends_with(char::is_alphanumeric))
            || (ch.link_anchor_id().is_some() && ch.link_anchor_id() != previous.link_anchor_id())
        { return false; }
        let a = previous.bounding_box();
        let b = ch.bounding_box();
        let width = b.x2 - b.x;
        width > 0. && b.x - a.x <= 0.1 * width && b.x2 <= a.x2 + 0.1 * width
            && (a.y2.min(b.y2) - a.y.max(b.y)) >= 0.75 * (a.y2 - a.y).min(b.y2 - b.y)
    });
    cs
}

fn identifier_underscore_bands(cs: &[ParagraphFinderCharacter], bounds: &mut [(f64, f64)]) {
    if !cs.iter().any(|c| c.char_unicode_cow().as_deref() == Some("_")) { return; }
    let symbol = |c: &ParagraphFinderCharacter| {
        let s = c.char_unicode_cow()?;
        let [b] = s.as_bytes() else { return None; };
        (b.is_ascii_alphanumeric() || *b == b'_').then_some(*b)
    };
    // A letter anywhere in the same uninterrupted identifier licenses its
    // internal separators. Compare against one baseline to avoid gradual drift.
    let mut start = 0;
    while start < cs.len() {
        let first = &cs[start];
        let base = first.bounding_box();
        let em = base.y2 - base.y;
        let mut end = start;
        let mut has_letter = false;
        while let Some(ch) = cs.get(end) {
            let Some(b) = symbol(ch) else { break; };
            let RenderOrder::Original { order, .. } = *ch.render_order() else { break; };
            let other = ch.bounding_box();
            if *ch.vertical() || ch.formula_layout_id().is_some() || char_scope(ch).is_none()
                || char_scope(ch) != char_scope(first) || ch.style() != first.style()
                || ch.link_anchor_id() != first.link_anchor_id() || em <= 0.
                || (other.y - base.y).abs() > 0.05 * em || (other.y2 - base.y2).abs() > 0.05 * em
            { break; }
            if end > start {
                let prev = &cs[end - 1];
                if !matches!(prev.render_order(), RenderOrder::Original { order: n, .. } if n.checked_add(1) == Some(order))
                    || (other.x - prev.bounding_box().x2).abs() >= 0.12 * em
                { break; }
            }
            has_letter |= b.is_ascii_alphabetic();
            end += 1;
        }
        if has_letter {
            let mut left: Option<usize> = None;
            for right in start..end {
                if symbol(&cs[right]) == Some(b'_') { continue; }
                if let Some(i) = left && i + 1 < right {
                    let (a, b) = (bounds[i], bounds[right]);
                    let band = (a.0.max(b.0), a.1.min(b.1));
                    if band.0 < band.1 {
                        for ink in &mut bounds[i + 1..right] {
                            if ink.1 < a.0.min(b.0) { *ink = band; }
                        }
                    }
                }
                left = Some(right);
            }
        }
        start = end.max(start + 1);
    }
}

fn split_overlapping_lines(cs: Vec<ParagraphFinderCharacter>, styles: &babeldoc_ir::StylePool, label: &str) -> Vec<Vec<ParagraphFinderCharacter>> {
    if cs.iter().any(|ch| *ch.vertical()) { return vec![cs]; }
    let bibliography = lh::reference_entry_label(Some(label)).is_some();
    let caption = crate::translation::llm_only::is_caption(Some(label));
    let mut letters = cs.iter().filter(|ch| ch.char_unicode_cow().is_some_and(|s| !s.is_empty()
        && s.chars().all(|c| c.is_alphabetic() || ((bibliography || ch.link_anchor_id().is_some()) && c.is_ascii_digit()))))
        .filter_map(|ch| Some((ch.bounding_box().y, styles.get(*ch.style()).font_size?))).collect::<Vec<_>>();
    letters.sort_by(|a,b| b.0.total_cmp(&a.0));
    let mut bands=Vec::<(f64,f64,usize)>::new();
    // Use a representative size. One oversized initial can share the second
    // baseline and would otherwise make the first two lines inseparable.
    let mut sizes = Vec::new();
    for (y,size) in letters {
        if let Some(band)=bands.last_mut().filter(|band| band.0-y<=0.25) {band.2+=1;}
        else {bands.push((y,size,1));}
        sizes.push(size);
    }
    let mut remaining = sizes.as_mut_slice();
    for (_, size, count) in &mut bands {
        let (row, rest) = remaining.split_at_mut(*count);
        *size = *row.select_nth_unstable_by(*count / 2, f64::total_cmp).1;
        remaining = rest;
    }
    let peers = bands.iter().copied().filter(|band| band.2 >= 4).collect::<Vec<_>>();
    if bands.len() < 2 { return vec![cs]; }
    let glyphs_at = |baseline: f64| {
        let mut glyphs = cs.iter().filter(|glyph| (glyph.bounding_box().y - baseline).abs() <= 0.25).collect::<Vec<_>>();
        glyphs.sort_by(|left, right| left.bounding_box().x.total_cmp(&right.bounding_box().x));
        glyphs
    };
    // An assignment at the end of a prose line may continue with a
    // decimal and a second variable on an otherwise letter-poor line.
    // Only recover the lower baseline adjacent to an established text row.
    static DECIMAL_HEAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*[0-9]+\.[0-9]{3,}(?:\s|,|;|$)").unwrap());
    let mut continued_assignments = HashSet::new();
    if is_body_layout_label(label) {
        for (index, pair) in bands.windows(2).enumerate() {
            let [(upper_y, upper_size, upper_count), (lower_y, lower_size, lower_count)] = pair else { continue; };
            if *upper_count < 4 || *lower_count > 2 || (upper_size - lower_size).abs() > 0.12 * upper_size
                || !(0.9 * upper_size..=1.8 * upper_size).contains(&(upper_y - lower_y)) { continue; }
            let lower = glyphs_at(*lower_y);
            let text = lower.iter().filter_map(|g| g.char_unicode_cow()).collect::<String>();
            if !DECIMAL_HEAD.is_match(&text) { continue; }
            let upper = glyphs_at(*upper_y);
            if upper.iter().rev().filter_map(|g| g.char_unicode_cow()).find(|t| !t.trim().is_empty())
                .is_some_and(|t| t.trim_end().ends_with('='))
                && upper.first().zip(lower.first()).is_some_and(|(a, b)| {
                    char_scope(a) == char_scope(b) && (a.bounding_box().x - b.bounding_box().x).abs() <= 0.5 * upper_size
                })
            {
                continued_assignments.insert(index + 1);
            }
        }
    }
    let last_band = bands.len() - 1;
    bands = bands.into_iter().enumerate().filter_map(|(index, (baseline, size, count))| {
        if count >= 4 || continued_assignments.contains(&index) { return Some((baseline, size, count)); }
        let nearby = peers.iter().any(|&(other, peer_size, _)| {
            (size - peer_size).abs() <= 0.12 * peer_size
                && (0.9 * peer_size..=1.8 * peer_size).contains(&(baseline - other).abs())
        });
        if !nearby || count == 3 { return nearby.then_some((baseline, size, count)); }
        let glyphs = glyphs_at(baseline);
        if caption && count == 2 && index == last_band
            && caption_lines::is_short_symbol_tail(&glyphs)
            && let Some(&(other, peer_size, _)) = peers.last()
            && (size - peer_size).abs() <= 0.12 * peer_size
            && (0.9 * peer_size..=1.8 * peer_size).contains(&(other - baseline))
            && let Some(first) = glyphs_at(other).into_iter().find(|g| !g.char_unicode_cow().is_some_and(|t| space(&t)))
            && let Some(tail) = glyphs.iter().find(|g| !g.char_unicode_cow().is_some_and(|t| space(&t)))
            && char_scope(first) == char_scope(tail)
            && (first.bounding_box().x - tail.bounding_box().x).abs() <= 0.5 * peer_size
        {
            return Some((baseline, size, count));
        }
        let row = glyphs.into_iter().filter_map(|glyph| glyph.char_unicode_cow()).collect::<String>();
        crate::translation::ordinary::starts_with_measurement(row.trim_start_matches([' ', '<', '>', '≈', '≤', '≥']))
            .then_some((baseline, size, count))
    }).collect();
    bands.sort_by_key(|band|std::cmp::Reverse(band.2));
    let mut baselines=Vec::<(f64,f64)>::new();
    for (y,size,_) in bands { if baselines.iter().all(|&(oy,os)| (y-oy).abs()>=0.8*size.max(os)) {baselines.push((y,size));} }
    if baselines.len()<2 {return vec![cs];}
    baselines.sort_by(|a,b|b.0.total_cmp(&a.0));let mut lines=vec![vec![];baselines.len()];
    // Decide ownership while the original paint sequence is still available,
    // then move the glyphs without cloning their drawing data.
    let rows = cs.iter().map(|ch| {
        let origin = ch.bounding_box().y;
        let index = baselines.partition_point(|&(y, _)| y > origin).clamp(1, baselines.len() - 1);
        let row = if (baselines[index - 1].0 - origin).abs() <= (baselines[index].0 - origin).abs() {
            index - 1
        } else {
            index
        };
        top_anchored_math_row(ch, &cs, &baselines, row, styles).unwrap_or(row)
    }).collect::<Vec<_>>();
    for (ch, row) in cs.into_iter().zip(rows) {
        lines[row].push(ch);
    }
    lines
}

fn top_anchored_math_row(
    glyph: &ParagraphFinderCharacter,
    characters: &[ParagraphFinderCharacter],
    baselines: &[(f64, f64)],
    origin_row: usize,
    styles: &babeldoc_ir::StylePool,
) -> Option<usize> {
    if *glyph.vertical()
        || glyph.link_anchor_id().is_some()
        || glyph.formula_layout_id().is_some()
        || !glyph.char_unicode_cow().is_some_and(|text| matches!(text.as_ref(), "[" | "]" | "√"))
    {
        return None;
    }
    let RenderOrder::Original { order, .. } = glyph.render_order() else {
        return None;
    };
    let (ink, scope) = visible_source_ink(glyph)?;
    // A top-anchored extension paints down into the next row. A normal
    // bracket rising above its own baseline, or a delimiter enclosing both
    // rows, must not be reassigned by the position of its center alone.
    let &(lower, _) = baselines.get(origin_row + 1)?;
    if ink.y2 >= baselines[origin_row].0 || ink.y > lower || ink.y2 <= lower {
        return None;
    }
    // If the ink also reaches the following baseline, assigning this glyph
    // to either lower row from its midpoint would be ambiguous.
    if baselines.get(origin_row + 2).is_some_and(|&(y, _)| ink.y <= y) {
        return None;
    }
    let center = (ink.y + ink.y2) * 0.5;
    let target_row = baselines
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| {
            (left.0 - center).abs().total_cmp(&(right.0 - center).abs())
        })?
        .0;
    if target_row != origin_row + 1
        || (baselines[target_row].0 - center).abs() + 1.0
            >= (baselines[origin_row].0 - center).abs()
    {
        return None;
    }
    let size = styles.get(*glyph.style()).font_size?;
    let bounds = glyph.bounding_box();
    let mut first_support = None;
    for peer in characters {
        let RenderOrder::Original { order: peer_order, .. } = peer.render_order() else {
            continue;
        };
        if !(1..=2).contains(&order.abs_diff(*peer_order))
            || *peer.vertical()
            || (peer.bounding_box().y - lower).abs() > 0.25
            || !matches!(visible_source_ink(peer), Some((_, peer_scope)) if scope == peer_scope)
        {
            continue;
        }
        let peer_bounds = peer.bounding_box();
        let gap = if bounds.x2 < peer_bounds.x {
            peer_bounds.x - bounds.x2
        } else if peer_bounds.x2 < bounds.x {
            bounds.x - peer_bounds.x2
        } else {
            0.
        };
        let peer_size = styles.get(*peer.style()).font_size.unwrap_or(size);
        if gap <= 0.75 * size.max(peer_size) {
            if first_support.is_some_and(|prior| prior != *peer_order) {
                return Some(target_row);
            }
            first_support = Some(*peer_order);
        }
    }
    None
}

/// Stage-local working paragraph before freezing into `ParagraphFinderParagraph`.
#[derive(Clone)]
struct WorkingParagraph {
    debug_id: String,
    layout_id: LayoutId,
    raw_layout_label: String,
    direct_chars: Vec<ParagraphFinderCharacter>,
    lines: Vec<ParagraphFinderLine>,
    bounding_box: Option<BoundingBox>,
    scope: RenderScope,
    unicode: Option<String>,
    vertical: bool,
    first_line_indent: bool,
    render_order: Option<i64>,
}

impl WorkingParagraph {
    fn all_chars(&self) -> Vec<&ParagraphFinderCharacter> {
        let mut out = Vec::new();
        for line in &self.lines {
            out.extend(line.characters().iter());
        }
        out.extend(self.direct_chars.iter());
        out
    }

    fn update(&mut self, unicode: bool) -> Result<(), StageError> {
        if self.lines.is_empty() && self.direct_chars.is_empty() {
            return Ok(());
        }
        let (computed_unicode, b, vertical, scope, indent) = {
            let cs = self.all_chars();
            if cs.is_empty() {
                error!(
                    target: LOG_TARGET,
                    "Unexpected empty composition in WorkingParagraph."
                );
                return Ok(());
            }
            let computed_unicode = if unicode {
                // A synthetic bold title can contain two nearly coincident prints of
                // every glyph. Keep both source prints for passthrough, read one.
                let overprinted = matches!(self.raw_layout_label.as_str(), "title" | "title_hybrid" | "doc_title")
                    && !self.lines.is_empty() && self.lines.iter().all(page_roles::overprinted_line);
                let parts = cs
                    .iter()
                    .step_by(if overprinted { 2 } else { 1 })
                    .map(|c| UnicodePart::Character(*c))
                    .collect::<Vec<_>>();
                Some(lh::get_char_unicode_string(&parts)?)
            } else {
                None
            };
            let boxes = cs
                .iter()
                .map(|c| char_visual(c))
                .collect::<Result<Vec<_>, _>>()?;
            let b = union_boxes(&boxes)?;
            let first = cs[0];
            let vertical = *first.vertical();
            let scope = char_scope(first).cloned();
            let indent = if let Some(first_line) = self.lines.first() {
                match first_line.characters().first() {
                    Some(c) => char_visual(c)?.x - b.x > 1.,
                    None => false,
                }
            } else {
                false
            };
            (computed_unicode, b, vertical, scope, indent)
        };
        if let Some(u) = computed_unicode {
            self.unicode = Some(u);
        }
        self.vertical = vertical;
        if let Some(scope) = scope {
            self.scope = scope;
        }
        self.first_line_indent = indent;
        self.bounding_box = Some(b);
        Ok(())
    }

    fn split_lines(&mut self, styles: &babeldoc_ir::StylePool) -> Result<(), StageError> {
        if self.direct_chars.is_empty() {
            return Ok(());
        }
        let cs = std::mem::take(&mut self.direct_chars);
        let mut bounds = cs
            .iter()
            .map(|c| {
                let b = char_visual(c)?;
                Ok((b.y, b.y2))
            })
            .collect::<Result<Vec<_>, StageError>>()?;
        // An underscore can be entirely below the ink of its own line. Use
        // the neighbors' shared band for line detection only, retaining its ink.
        identifier_underscore_bands(&cs, &mut bounds);
        let min = bounds.iter().map(|b| b.0).fold(f64::INFINITY, f64::min);
        let max = bounds.iter().map(|b| b.1).fold(f64::NEG_INFINITY, f64::max);
        let step = 0.25;
        let m = ((max - min) / step).ceil() as usize;
        let mut separators = vec![];
        if max - min >= 5. && m > 0 {
            let mut hist = vec![0i32; m + 1];
            for (lo, hi) in &bounds {
                let start = ((max as f32 - *hi as f32) / step as f32).floor() as i32;
                let end = (((max as f32 - *lo as f32) / step as f32).floor() as i32 + 1)
                    .clamp(0, m as i32);
                for (i, delta) in [(start, 1i32), (end, -1i32)] {
                    let i = if i < 0 { i + (m + 1) as i32 } else { i };
                    if i >= 0 && (i as usize) <= m {
                        hist[i as usize] = hist[i as usize].wrapping_add(delta);
                    }
                }
            }
            let mut sum = 0i32;
            let mut gap = None;
            for (i, h) in hist[..m].iter().enumerate() {
                sum = sum.wrapping_add(*h);
                if sum < 1 && gap.is_none() {
                    gap = Some(i);
                } else if sum >= 1 {
                    if let Some(start) = gap.take() {
                        separators.push(max - start as f64 * step);
                    }
                }
            }
            if let Some(start) = gap {
                separators.push(max - start as f64 * step);
            }
            separators.sort_by(|a, b| b.total_cmp(a));
        }
        let mut lists = vec![vec![]; separators.len() + 1];
        for (ch, b) in cs.into_iter().zip(bounds) {
            let center = (b.0 + b.1) / 2.;
            let mut slot = 0;
            for sep in &separators {
                if center > *sep {
                    break;
                }
                slot += 1;
            }
            lists[slot].push(ch);
        }
        let mut existing = std::mem::take(&mut self.lines);
        for cs in lists {
            if !cs.is_empty() {
                for row in split_overlapping_lines(cs, styles, &self.raw_layout_label) {
                    let ordered=order_horizontal_line(row);
                    let b=union_boxes(&ordered.iter().map(char_visual).collect::<Result<Vec<_>,_>>()?)?;
                    self.lines.push(ParagraphFinderLine::new(b,ordered));
                }
            }
        }
        self.lines.append(&mut existing);
        if is_body_layout_label(&self.raw_layout_label)
            && let [first, second, ..] = self.lines.as_mut_slice()
            && let (Some(head), [initial, continuation, ..]) = (first.characters().first(), second.characters().as_slice())
            && !*initial.vertical() && lh::drop_cap_pair(initial, head)
            && (head.bounding_box().x - continuation.bounding_box().x).abs() < 0.4 * (head.bounding_box().y2 - head.bounding_box().y)
        {
            let initial = second.characters_mut().remove(0);
            first.characters_mut().insert(0, initial);
            for line in [first, second] {
                line.set_bounding_box(union_boxes(&line.characters().iter().map(char_visual).collect::<Result<Vec<_>, _>>()?)?);
            }
        }
        self.update(false)
    }

    fn spacing(&mut self) -> Result<(), StageError> {
        let existing = std::mem::take(&mut self.lines);
        for line in existing {
            let cs = line.characters();
            let text = text_chars(cs);
            if text.trim_matches(python_space).is_empty() {
                continue;
            }
            let mut kept = vec![];
            for ch in cs {
                if !space(ch.char_unicode_cow().as_deref().unwrap_or("")) || !kept.is_empty() {
                    kept.push(ch.clone());
                }
            }
            while let Some(c) = kept.last() {
                if !space(c.char_unicode_cow().as_deref().unwrap_or("")) {
                    break;
                }
                kept.pop();
            }
            if !kept.is_empty() {
                let b = union_boxes(
                    &kept.iter().map(char_visual).collect::<Result<Vec<_>, _>>()?,
                )?;
                self.lines.push(ParagraphFinderLine::new(b, kept));
            }
        }
        self.update(false)
    }
}

// Numbered pseudocode is often one body region. Preserve the indentation and
// math of loop statements while keeping prose steps and comments translatable.
fn split_algorithms(paragraphs: Vec<WorkingParagraph>, ids: &mut dyn DebugIdSource)
    -> Result<Vec<WorkingParagraph>, StageError>
{
    algorithm::split(paragraphs, ids)
}

/// PDF glyph streams often omit the spaces between words. Match the fixed label
/// by its letters, but return a glyph index so the publisher's linked text can
/// be replayed with its original geometry and annotation ID.
fn masthead_prefix(line: &ParagraphFinderLine) -> Option<(&'static str, usize)> {
    let compact = |text: &str| text.chars().filter(|c| !c.is_whitespace())
        .map(|c| c.to_ascii_lowercase()).collect::<String>();
    let text = compact(&text_chars(line.characters()));
    let canonical = if text == "contentslistsavailableatsciencedirect" {
        "Contents lists available at"
    } else {
        let address = text.strip_prefix("journalhomepage:")?;
        if !["www.", "http://", "https://"].iter().any(|s| address.starts_with(s)) {
            return None;
        }
        "journal homepage:"
    };
    let mut remaining = compact(canonical).len();
    for (index, character) in line.characters().iter().enumerate() {
        remaining = remaining.checked_sub(compact(&character.char_unicode_cow()?).len())?;
        if remaining == 0 {
            return Some((canonical, index + 1));
        }
    }
    None
}

fn masthead_title_index(
    paragraph: &WorkingParagraph,
    prefixes: &[Option<(&'static str, usize)>],
) -> Option<usize> {
    let first = prefixes.iter().position(|prefix| {
        matches!(prefix, Some(("Contents lists available at", _)))
    })?;
    let last = prefixes.iter().rposition(|prefix| {
        matches!(prefix, Some(("journal homepage:", _)))
    })?;
    if last <= first {
        return None;
    }
    let bounds = paragraph.bounding_box?;
    let center = (bounds.x + bounds.x2) / 2.0;
    let tolerance = ((bounds.x2 - bounds.x) * 0.08).max(8.0);
    let candidates = (first + 1..last)
        .filter(|index| prefixes[*index].is_none())
        .filter(|index| {
            let line = &paragraph.lines[*index];
            if line
                .characters()
                .iter()
                .any(|character| character.link_anchor_id().is_some())
            {
                return false;
            }
            let text = text_chars(line.characters());
            let words = text.split_whitespace().collect::<Vec<_>>();
            words.len() >= 2
                && text.chars().any(char::is_uppercase)
                && text.chars().all(|character| {
                    character.is_alphabetic()
                        || character.is_whitespace()
                        || matches!(character, '-' | '&' | '\'' | '’')
                })
                && (((line.bounding_box().x + line.bounding_box().x2) / 2.0 - center).abs()
                    <= tolerance)
        })
        .collect::<Vec<_>>();
    if candidates.len() == 1 {
        candidates.first().copied()
    } else {
        None
    }
}

fn extract_masthead_labels(
    paragraphs: Vec<WorkingParagraph>,
    replay: &mut Vec<ParagraphFinderCharacter>,
    ids: &mut dyn DebugIdSource,
) -> Result<Vec<WorkingParagraph>, StageError> {
    let mut result = Vec::with_capacity(paragraphs.len());
    for mut paragraph in paragraphs {
        if paragraph.raw_layout_label != "abandon" || paragraph.vertical {
            result.push(paragraph);
            continue;
        }
        let labels = paragraph.lines.iter().map(masthead_prefix).collect::<Vec<_>>();
        if labels.iter().all(Option::is_none) {
            result.push(paragraph);
            continue;
        }
        let title_index = masthead_title_index(&paragraph, &labels);
        let mut original_id = Some(paragraph.debug_id.clone());
        for (line_index, (mut line, prefix)) in std::mem::take(&mut paragraph.lines)
            .into_iter()
            .zip(labels)
            .enumerate()
        {
            let Some((canonical, end)) = prefix else {
                if Some(line_index) == title_index {
                    let source_text = text_chars(line.characters()).trim().to_owned();
                    let mut label = paragraph.clone();
                    label.debug_id = match original_id.take() {
                        Some(value) => value,
                        None => id(ids)?,
                    };
                    label.raw_layout_label = "journal_masthead_title".into();
                    label.lines = vec![line];
                    label.update(false)?;
                    label.unicode = Some(source_text);
                    result.push(label);
                    continue;
                }
                replay.append(line.characters_mut());
                continue;
            };
            replay.extend(line.characters_mut().split_off(end));
            let bounds = union_boxes(&line.characters().iter().map(char_visual).collect::<Result<Vec<_>, _>>()?)?;
            line.set_bounding_box(bounds);
            let mut label = paragraph.clone();
            label.debug_id = match original_id.take() { Some(value) => value, None => id(ids)? };
            label.raw_layout_label = "journal_masthead_label".into();
            label.lines = vec![line];
            label.update(false)?;
            label.unicode = Some(canonical.into());
            result.push(label);
        }
    }
    Ok(result)
}

fn dummy(source: &ParagraphFinderCharacter, b: BoundingBox) -> ParagraphFinderCharacter {
    ParagraphFinderCharacter::new(
        None, None,
        *source.style(),
        b,
        RenderOrder::OcrForeground { sub: 0 },
        b.x2 - b.x,
        *source.vertical(),
        *source.scale(),
        false,
        None,
        ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox: b },
    )
}

/// Inserts synthetic whitespace characters inside and across lines.
pub fn add_spaces_to_lines(lines: &mut [ParagraphFinderLine]) -> Result<(), StageError> {
    add_spaces_for_layout(lines, false)
}

fn add_spaces_for_layout(lines: &mut [ParagraphFinderLine], caption: bool) -> Result<(), StageError> {
    for line in lines.iter_mut() {
        let cs = line.characters();
        let mut distances = vec![];
        for pair in cs.windows(2) {
            let d = pair[1].bounding_box().x - pair[0].bounding_box().x2;
            if d > 1. {
                distances.push(d);
            }
        }
        distances.sort_by(f64::total_cmp);
        distances.dedup_by(|a, b| a == b);
        let med = match distances.as_slice() {
            [] => 1.,
            [one] => *one,
            many => many[1],
        };
        let mut out = Vec::with_capacity(cs.len());
        for (i, ch) in cs.iter().enumerate() {
            out.push(ch.clone());
            if let Some(next) = cs.get(i + 1) {
                let bb = *ch.bounding_box();
                let d = next.bounding_box().x - bb.x2;
                // Fractional glyph advances can make two identical word spaces
                // differ by hundredths of a point. Keep both sides of "0.37 mm and"
                // separate without admitting the sub-point gaps inside words.
                let prose_gap = spacing::justified_word_gap(d, med, bb.y2 - bb.y)
                    && ch.style() == next.style() && ch.link_anchor_id().is_none()
                    && next.link_anchor_id().is_none()
                    && ch.char_unicode_cow().is_some_and(|s| s.ends_with(|c: char| c.is_ascii_lowercase()))
                    && next.char_unicode_cow().is_some_and(|s| s.starts_with(|c: char| c.is_ascii_lowercase()));
                if (spacing::is_word_gap(d, med, caption) || prose_gap || Layout::is_newline(Some(ch), next)
                    || cs.get(i + 2).is_some_and(|right| spacing::isolated_letter_gap(ch, next, right, med)))
                    && !(i == 0 && lh::drop_cap_pair(ch, next)) {
                    let x = bb.x2;
                    out.push(dummy(
                        ch,
                        BoundingBox {
                            x,
                            y: bb.y,
                            x2: x + d.abs().min(med),
                            y2: bb.y2,
                        },
                    ));
                }
            }
        }
        line.set_characters(out);
    }
    for idx in 0..lines.len().saturating_sub(1) {
        let last = lines[idx].characters().last().cloned();
        let next = lines[idx + 1].characters().first().cloned();
        let (Some(last), Some(next)) = (last, next) else {
            continue;
        };
        let a = *last.bounding_box();
        let b = *next.bounding_box();
        let d = b.x - a.x2;
        if d > 1. {
            let x = a.x2;
            lines[idx].characters_mut().push(dummy(
                &last,
                BoundingBox {
                    x,
                    y: a.y,
                    x2: x + d,
                    y2: a.y2,
                },
            ));
        }
    }
    Ok(())
}

struct Palette {
    colors: HashMap<usize, GraphicStateId>,
}

impl Palette {
    fn graphic_state(
        &mut self,
        color: &'static PaletteColor,
        ops: &mut GraphicOpPool,
        pool: &mut GraphicStatePool,
    ) -> GraphicStateId {
        *self
            .colors
            .entry(color as *const _ as usize)
            .or_insert_with(|| color.push_graphic_state(ops, pool))
    }
}

pub fn process_with(
    inputs: &mut ParagraphFinderInputs<'_>,
    mut document: LayoutParserIrDocument,
    context: &mut StageContext<'_>,
) -> Result<ParagraphFinderIrDocument, StageError> {
    let mut graphic_ops = std::mem::take(document.graphic_ops_mut());
    let mut graphic_states = std::mem::take(document.graphic_states_mut());
    let raw_pages = std::mem::take(document.pages_mut());
    let total = raw_pages.len() as u64;
    let mut palette = Palette {
        colors: HashMap::new(),
    };
    let mut pf_pages = Vec::with_capacity(raw_pages.len());
    let mut coverage = TextCoverage::default();
    for page in raw_pages {
        context.check_cancelled()?;
        let mut page = process_page(
            page,
            document.fonts(),
            &mut graphic_ops,
            &mut graphic_states,
            inputs,
            &mut palette,
            &mut coverage,
        )?;
        if let Some(previous) = pf_pages.last() {
            restore_page_continuation(previous, &mut page);
        }
        pf_pages.push(page);
        context.report_progress(1, Some(total))?;
    }
    document.set_graphic_ops(graphic_ops);
    document.set_graphic_states(graphic_states);
    if total == 0 {
        return Ok(document.into_paragraph_finder(pf_pages));
    }
    babeldoc_ir::known_wrong!(
        id = "H2",
        stage = "ParagraphFinder",
        summary = "Skips (cid:122)..=(cid:125) characters and rejects documents where >80% of paragraphs exceed the 80% CID heuristic",
        stage2_note = "Separate decode failure status from extraction policy in M4",
    );
    let mut count = 0usize;
    let mut cid_count = 0usize;
    for page in &pf_pages {
        for p in page.paragraphs() {
            count += 1;
            let mut total_chars = 0usize;
            let mut n = 0usize;
            for comp in p.content() {
                let ParagraphFinderParagraphContent::Line { value } = comp;
                for c in value.characters() {
                    total_chars += 1;
                    if is_cid_character(c) {
                        n += 1;
                    }
                }
            }
            if n as f64 > total_chars as f64 * 0.8 {
                cid_count += 1;
            }
        }
    }
    if count == 0 {
        let has_display_math = pf_pages.iter().any(|page| {
            page.layouts().iter().any(|region| {
                let bounds = region.bounding_box();
                region.class_name() == "isolate_formula"
                    && page.ungrouped_characters().iter().any(|glyph| {
                        let area = glyph.bounding_box();
                        area.x < bounds.x2 && area.x2 > bounds.x
                            && area.y < bounds.y2 && area.y2 > bounds.y
                            && !is_cid_character(glyph)
                            && glyph.char_unicode_cow().is_some_and(|text| !text.trim().is_empty())
                    })
            })
        });
        if has_display_math || coverage.readable_table || (coverage.cropped && !coverage.visible) {
            return Ok(document.into_paragraph_finder(pf_pages));
        }
        return Err(StageError::ExtractText(
            "The document contains no paragraphs.".into(),
        ));
    }
    if cid_count as f64 / count as f64 > 0.8 {
        return Err(StageError::ExtractText(
            "The document contains too many CID paragraphs.".into(),
        ));
    }
    Ok(document.into_paragraph_finder(pf_pages))
}

fn restore_page_continuation(previous: &ParagraphFinderIrPage, page: &mut ParagraphFinderIrPage) {
    let Some(first) = page.paragraphs().first() else { return; };
    if !matches!(first.origin(), ParagraphOrigin::DocumentText { raw_layout_label, .. } if raw_layout_label == "abandon")
        || *first.vertical() || page.page_number().0 != previous.page_number().0 + 1
    {
        return;
    }
    let (Some(text), Some(bounds)) = (first.unicode(), first.bounding_box()) else { return; };
    let height = bounds.y2 - bounds.y;
    if !text.trim_end().ends_with([',', ':', '，', '：']) || preserve_source_text(text)
        || !page.layouts().iter().any(|region| {
            let display = region.bounding_box();
            region.class_name() == "isolate_formula" && display.x < bounds.x2 && display.x2 > bounds.x
                && (0.0..=2.0 * height).contains(&(bounds.y - display.y2))
        })
    {
        return;
    }
    let last = previous.paragraphs().iter().rev().find(|paragraph| {
        matches!(paragraph.origin(), ParagraphOrigin::DocumentText { raw_layout_label, .. }
            if !crate::translation::llm_only::preserve_source_layout(Some(raw_layout_label)))
    });
    if let Some(last) = last
        && matches!(last.origin(), ParagraphOrigin::DocumentText { raw_layout_label, .. } if is_body_layout_label(raw_layout_label))
        && let Some(ending) = last.unicode()
        && sentence_continues(ending, text)
        && let ParagraphOrigin::DocumentText { layout_role, raw_layout_label, .. } = page.paragraphs_mut()[0].origin_mut()
    {
        *layout_role = ParagraphLayoutRole::LlmBody;
        *raw_layout_label = "plain text".into();
    }
}

fn split_margin_role<'page>(line: &BoundingBox, layouts: &'page [ParagraphFinderLayoutRegion]) -> Option<&'page str> {
    let mut regions = Vec::new();
    for layout in layouts {
        let label = layout.class_name().as_str();
        if label == "fallback_line" { continue; }
        let bounds = layout.bounding_box();
        let overlap = line.x2.min(bounds.x2) - line.x.max(bounds.x);
        let height = line.y2.min(bounds.y2) - line.y.max(bounds.y);
        if overlap <= 0. || height <= 0.5 * (line.y2 - line.y).min(bounds.y2 - bounds.y) { continue; }
        if !matches!(label, "abandon" | "header" | "page_header" | "page_header_hybrid" |
            "footer" | "page_footer" | "page_footer_hybrid") {
            return None;
        }
        if overlap > 0.5 * (bounds.x2 - bounds.x) {
            regions.push((bounds, label));
        }
    }
    let left = regions.iter().min_by(|first, second| first.0.x2.total_cmp(&second.0.x2))?;
    regions.iter().any(|(bounds, _)| bounds.x >= left.0.x2).then_some(left.1)
}

fn clipped_line_layouts(layouts: &[ParagraphFinderLayoutRegion], crop: &BoundingBox) -> HashMap<LayoutId, Layout> {
    let semantic = layouts.iter().filter(|layout| matches!(layout.class_name().as_str(),
        "figure_caption" | "table_caption" | "caption" | "caption_hybrid" | "title" | "doc_title" |
        "paragraph_title" | "title_hybrid" | "abandon" | "header" | "page_header" | "page_header_hybrid" |
        "footer" | "page_footer" | "page_footer_hybrid")).collect::<Vec<_>>();
    let margin = (crop.y2 - crop.y) * 0.05;
    layouts.iter().filter(|layout| layout.class_name() == "fallback_line").filter_map(|line| {
        let b = line.bounding_box();
        if b.x2 <= b.x || b.y2 <= b.y { return None; }
        if (b.y2 > crop.y2 - margin || b.y < crop.y + margin)
            && let Some(role) = split_margin_role(b, layouts)
        {
            return Some((*line.id(), Layout::new(*line.id(), role)));
        }
        let target = semantic.iter().filter_map(|layout| {
            let a = layout.bounding_box();
            let width = b.x2.min(a.x2) - b.x.max(a.x);
            let height = b.y2.min(a.y2) - b.y.max(a.y);
            // A running header may be detected only at the page number on the same row.
            let margin_row = (b.y > crop.y2 - margin || b.y2 < crop.y + margin)
                && crate::translation::llm_only::preserve_source_layout(Some(layout.class_name()));
            ((margin_row || width > 0.5 * (b.x2 - b.x)) && height >= 0.85 * (b.y2 - b.y))
                .then_some((*layout, width * height))
        }).max_by(|a,b| a.1.total_cmp(&b.1)).map(|(layout, _)| layout).or_else(|| {
            // The detector sometimes trims a few letters from a body region.
            // Only reattach a row with one unambiguous, nearly full-width owner.
            let h = b.y2 - b.y;
            if b.y > crop.y2 - margin || b.y2 < crop.y + margin { return None; }
            let mut candidates = layouts.iter().filter(|layout| {
                let a = layout.bounding_box();
                is_body_layout_label(layout.class_name()) && a.x < b.x2 && a.x2 > b.x
                    && b.y2.min(a.y2) - b.y.max(a.y) >= 0.85 * h
            });
            let body = candidates.next()?;
            let a = body.bounding_box();
            (candidates.next().is_none() && a.x - b.x <= 2.5 * h && b.x2 - a.x2 <= 2.5 * h
                && b.x2.min(a.x2) - b.x.max(a.x) >= 0.8 * (b.x2 - b.x)).then_some(body)
        })?;
        Some((*line.id(), Layout::new(*target.id(), target.class_name().clone())))
    }).collect()
}

// Both glyphs must be horizontal, on one baseline and separated by less
// than a normal word space. Never undo a formula or font transition.
fn cut_inside_word(a: &WorkingParagraph, b: &WorkingParagraph) -> bool {
    let (Some(last), Some(first)) = (a.direct_chars.last(), b.direct_chars.first()) else {
        return false;
    };
    let (l, r) = (last.bounding_box(), first.bounding_box());
    let em = l.y2 - l.y;
    em > 0. && (l.y - r.y).abs() <= 0.05 * em && (r.x - l.x2).abs() < 0.12 * em
        && !*first.vertical() && !*last.vertical() && first.style() == last.style()
        && first.formula_layout_id().is_none() && last.formula_layout_id().is_none()
        && first.char_unicode_cow().is_some_and(|s| s.len() == 1 && s.as_bytes()[0].is_ascii_lowercase())
        && last.char_unicode_cow().is_some_and(|s| s.ends_with(|c: char| c.is_ascii_alphabetic()))
}

fn separates_inline_indices(head: &WorkingParagraph, part: &WorkingParagraph, tail: &WorkingParagraph) -> bool {
    let (Some(left), [separator], Some(right)) = (
        head.direct_chars.last(), part.direct_chars.as_slice(), tail.direct_chars.first(),
    ) else { return false; };
    if separator.char_unicode_cow().as_deref() != Some(",") || *separator.vertical()
        || !is_body_layout_label(&head.raw_layout_label) || !is_body_layout_label(&part.raw_layout_label)
    {
        return false;
    }
    let bounds = separator.bounding_box();
    let size = bounds.y2 - bounds.y;
    let aligned = |glyph: &ParagraphFinderCharacter, gap: f64| {
        let neighbor = glyph.bounding_box();
        !*glyph.vertical() && gap.abs() < 0.12 * size
            && (neighbor.y - bounds.y).abs() <= 0.05 * size
            && (neighbor.y2 - bounds.y2).abs() <= 0.05 * size
            && glyph.char_unicode_cow().is_some_and(|text| text.chars().all(char::is_alphanumeric))
    };
    aligned(left, bounds.x - left.bounding_box().x2) && aligned(right, right.bounding_box().x - bounds.x2)
}

fn aligned_wrap(prev: &WorkingParagraph, part: &WorkingParagraph, indent: f64) -> bool {
    let (Some(end), Some(start)) = (prev.direct_chars.last(), part.direct_chars.first()) else {
        return false;
    };
    let (previous_end, next_start) = (end.bounding_box(), start.bounding_box());
    let em = next_start.y2 - next_start.y;
    if em <= 0. || !(0.7 * em..=1.8 * em).contains(&(previous_end.y - next_start.y))
        || *end.vertical() || *start.vertical() || end.style() != start.style()
    {
        return false;
    }
    let previous_start = prev.direct_chars.iter().rev()
        .take_while(|c| (c.bounding_box().y - previous_end.y).abs() <= 0.5 * em)
        .last();
    previous_start.is_some_and(|glyph| {
        (-0.5 * em..=indent * em).contains(&(glyph.bounding_box().x - next_start.x))
    })
}

fn clipped_line_length(
    head: &WorkingParagraph,
    fragments: &[WorkingParagraph],
    layouts: &[ParagraphFinderLayoutRegion],
) -> usize {
    let line = &fragments[0];
    if line.raw_layout_label != "fallback_line" || !is_body_layout_label(&head.raw_layout_label)
        || head.scope != line.scope || !aligned_wrap(head, line, 2.5)
    {
        return 0;
    }
    let start = line.direct_chars[0].bounding_box();
    let size = start.y2 - start.y;
    let center = (start.y2 + start.y) / 2.;
    let Some(owner) = layouts.iter().find(|region| *region.id() == head.layout_id) else { return 0; };
    let bounds = owner.bounding_box();
    if !(bounds.y..=bounds.y2).contains(&center) || line.direct_chars.last().unwrap().bounding_box().x2 > bounds.x
        || !sentence_continues(&text_chars(&head.direct_chars), &text_chars(&line.direct_chars))
    {
        return 0;
    }
    let mut edge = start.x;
    let mut count = 0;
    for fragment in fragments {
        if fragment.scope != head.scope || !(fragment.raw_layout_label == "fallback_line"
            || is_body_layout_label(&fragment.raw_layout_label))
        {
            break;
        }
        let first = fragment.direct_chars[0].bounding_box();
        if (first.x - edge).abs() > 0.5 * size || fragment.direct_chars.iter().any(|glyph| {
            let area = glyph.bounding_box();
            let on_line = (area.y - start.y).abs() <= 0.12 * size;
            let script = area.y2 - area.y < 0.9 * size && area.y < start.y2 && area.y2 > start.y;
            *glyph.vertical() || area.x2 > bounds.x2 || !(on_line || script)
        }) {
            break;
        }
        edge = fragment.direct_chars.last().unwrap().bounding_box().x2;
        count += 1;
    }
    count
}

fn rejoin_clipped_text(paras: &mut Vec<WorkingParagraph>, layouts: &[ParagraphFinderLayoutRegion]) {
    let mut i = 1;
    while i < paras.len() {
        let count = clipped_line_length(&paras[i - 1], &paras[i..], layouts);
        if count > 0 {
            let mut line = paras.drain(i..i + count).flat_map(|fragment| fragment.direct_chars).collect::<Vec<_>>();
            paras[i - 1].direct_chars.append(&mut line);
            continue;
        }
        if i + 1 == paras.len() { break; }
        let (prev, part, next) = (&paras[i - 1], &paras[i], &paras[i + 1]);
        if prev.layout_id == next.layout_id && prev.scope == part.scope && prev.scope == next.scope {
            let body_cut = is_body_layout_label(&part.raw_layout_label) && cut_inside_word(prev, part);
            let letter = body_cut && is_body_layout_label(&prev.raw_layout_label)
                && part.direct_chars.iter().skip(1).all(|c| c.char_unicode_cow().is_some_and(|s| space(&s)));
            let clipped = body_cut && prev.raw_layout_label == "fallback_line" && next.raw_layout_label == "fallback_line"
                && (cut_inside_word(part, next) || page_roles::attached_punctuation(part, next));
            let wrapped = part.raw_layout_label == "fallback_line" && is_body_layout_label(&prev.raw_layout_label)
                && cut_inside_word(part, next) && aligned_wrap(prev, part, 0.5);
            if letter || clipped || wrapped || separates_inline_indices(prev, part, next) {
                let mut middle = paras.remove(i);
                let mut tail = paras.remove(i);
                let head = &mut paras[i - 1];
                if clipped {
                    let punctuation = page_roles::attached_punctuation(&middle, &tail);
                    head.layout_id = middle.layout_id;
                    head.raw_layout_label = middle.raw_layout_label;
                    if punctuation {
                        tail.direct_chars.truncate(1);
                    }
                }
                head.direct_chars.append(&mut middle.direct_chars);
                head.direct_chars.append(&mut tail.direct_chars);
                continue;
            }
        }
        i += 1;
    }
}

#[derive(Default)]
struct TextCoverage {
    readable_table: bool,
    cropped: bool,
    visible: bool,
}

// A publisher can embed a complete page and expose just a figure through a
// Form's BBox. The parser records instances in parent-first order, with each
// transformed BBox already in page coordinates. Nested forms inherit the clip.
fn form_clips(page: &LayoutParserIrPage) -> HashMap<babeldoc_ir::XobjId, [f64; 4]> {
    let mut clips = HashMap::new();
    for object in page.xobjects() {
        if let Some(b) = object.bounding_box()
            && let Some(bounds) = normalize_box(b.x, b.y, b.x2, b.y2)
        {
            clips.insert(*object.xobj_id(), bounds);
        }
    }
    for form in page.forms() {
        if let RenderScope::FormXobject { xobj_id } = form.scope()
            && let babeldoc_ir::FormPayload::XobjRef { target_xobj_id: Some(child), .. } = form.payload()
            && let Some(parent) = clips.get(xobj_id).copied()
        {
            let b = clips.entry(*child).or_insert(parent);
            *b = [b[0].max(parent[0]), b[1].max(parent[1]), b[2].min(parent[2]), b[3].min(parent[3])];
        }
    }
    clips
}

fn is_table_region(label: &str) -> bool {
    matches!(label, "table" | "table_text" | "table_cell" | "table_cell_hybrid" |
        "wired_table_cell" | "wireless_table_cell" | "form_or_table_hybrid")
}

fn separate_table_caption(caption: &mut BoundingBox, table: &BoundingBox) {
    let center_x = (caption.x + caption.x2) / 2.;
    if !(table.x..=table.x2).contains(&center_x) { return; }
    let center_y = (caption.y + caption.y2) / 2.;
    if center_y < table.y {
        caption.y2 = caption.y2.min(table.y);
    } else if center_y > table.y2 {
        caption.y = caption.y.max(table.y2);
    }
}

fn process_page(
    mut lp_page: LayoutParserIrPage,
    fonts: &FontPool,
    graphic_ops: &mut GraphicOpPool,
    graphic_states: &mut GraphicStatePool,
    inputs: &mut ParagraphFinderInputs<'_>,
    palette: &mut Palette,
    coverage: &mut TextCoverage,
) -> Result<ParagraphFinderIrPage, StageError> {
    let mut pf_layouts: Vec<ParagraphFinderLayoutRegion> = std::mem::take(lp_page.layouts_mut())
        .into_iter()
        .map(babeldoc_ir::LayoutParserLayoutRegion::into_paragraph_finder)
        .collect();
    let (index, _) = LayoutIndex::build(&pf_layouts)?;
    let tables = pf_layouts.iter().filter(|region| region.class_name() == "table")
        .map(|region| *region.bounding_box()).collect::<Vec<_>>();
    let table_captions = pf_layouts.iter().filter(|region| matches!(region.class_name().as_str(),
        "table_caption" | "table_title" | "table_footnote"))
        .map(|region| (*region.id(), *region.bounding_box())).collect::<HashMap<_, _>>();
    // Vector labels and cells can also be classified as ordinary text or fallback lines.
    let preserved_regions = pf_layouts.iter().filter(|region| {
        let label = region.class_name().as_str();
        matches!(label, "figure" | "image" | "figure_text" | "figure_text_hybrid")
        || (inputs.config.preserve_table_text && is_table_region(label))
    }).map(|region| *region.bounding_box()).collect::<Vec<_>>();
    let clipped_lines = clipped_line_layouts(&pf_layouts, lp_page.cropbox());
    let text_boxes = pf_layouts
        .iter()
        .filter(|l| lh::is_text_layout(Some(&Layout::new(*l.id(), l.class_name().clone()))))
        .map(|l| *l.bounding_box())
        .collect::<Vec<_>>();
    for l in &mut pf_layouts {
        if l.class_name() == "formula" && !text_boxes.is_empty() {
            let mut isolated = true;
            for b in &text_boxes {
                if lh::calculate_iou_for_boxes(l.bounding_box(), b)? >= 0.5 {
                    isolated = false;
                    break;
                }
            }
            if isolated {
                l.set_class_name("isolate_formula".into());
            }
        }
    }
    // Python layout_map reflects updated class_name in place.
    let (_, map) = LayoutIndex::build(&pf_layouts)?;
    crate::stages::invisible_text_filter::dedup_duplicate_tr3(&mut lp_page);
    let mut pre_skipped: HashSet<usize> = lp_page
        .case3_candidates()
        .iter()
        .map(|&idx| idx as usize)
        .collect();
    let companion_tr3_skip =
        crate::stages::invisible_text_filter::find_companion_tr3_skip_indices(
            &lp_page,
            inputs.config.is_ocr_on,
            &pre_skipped,
        );
    pre_skipped.extend(companion_tr3_skip);
    let crop = inputs.config.original_crops.get(&lp_page.page_number().0);
    let clips = form_clips(&lp_page);
    let raw_chars = std::mem::take(lp_page.ungrouped_characters_mut());
    let mut characters = Vec::with_capacity(raw_chars.len());
    let mut areas = Vec::with_capacity(raw_chars.len());
    let mut missing_run = None;
    for (idx, raw_ch) in raw_chars.into_iter().enumerate() {
        let ch_temp_payload = match raw_ch.payload().clone() {
            babeldoc_ir::LayoutParserCharacterPayload::SourceGlyph {
                cid,
                decode,
                visual_bbox,
                scope,
                render_mode,
                visibility,
            } => ParagraphFinderCharacterPayload::SourceGlyph {
                cid,
                decode,
                visual_bbox,
                scope,
                render_mode,
                visibility,
            },
        };
        let mut ch = raw_ch.into_paragraph_finder(None, ch_temp_payload);
        // An absent source font can decode a run at one PDF text origin with
        // zero advances. Measure just that run with the face used for replay.
        let style = lp_page.styles().get(*ch.style());
        let previous = missing_run.take();
        if style.font_key.is_none() && !*ch.vertical() && *ch.advance() == 0.
            && let ParagraphFinderCharacterPayload::SourceGlyph {
                decode: UnicodeDecodeStatus::Decoded { text }, scope, ..
            } = ch.payload()
            && let Some(scalar) = text.chars().next()
            && let Some(font) = inputs.font_mapper.map(Default::default(), scalar)
        {
            let mut bounds = *ch.bounding_box();
            let origin = (bounds.x, bounds.y, scope.clone());
            if let Some((last, end)) = previous && last == origin {
                bounds.x = end;
            }
            let width = font.char_lengths(text, bounds.y2 - bounds.y)[0];
            bounds.x2 = bounds.x + width;
            missing_run = Some((origin, bounds.x2));
            ch.set_advance(width);
            ch.set_bounding_box(bounds);
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = ch.payload_mut() {
                *visual_bbox = bounds;
            }
        }
        // Measure before clipping. A zero-width missing-font run has no usable
        // visual bounds until its replay advances have been reconstructed.
        let b = char_visual(&ch)?;
        let clipped_by_path = matches!(ch.payload(),
            ParagraphFinderCharacterPayload::SourceGlyph { visibility, .. } if visibility.clipped);
        let clipped_by_form = matches!(char_scope(&ch), Some(RenderScope::FormXobject { xobj_id })
            if clips.get(xobj_id).is_some_and(|&r| r[0] >= r[2] || r[1] >= r[3]
                || outside_crop(&b, ch.bounding_box(), r)));
        if clipped_by_path || clipped_by_form {
            // The parser matches annotations by position. A hidden copy can
            // share the visible glyph's anchor, but annotations themselves
            // are drawn on the page and would escape the Form's clipping.
            ch.set_link_anchor_id(None);
        }
        if !pre_skipped.contains(&idx) {
            if clipped_by_path || clipped_by_form || crop.is_some_and(|&crop| outside_crop(&b, ch.bounding_box(), crop)) {
                coverage.cropped = true;
                pre_skipped.insert(idx);
            } else {
                coverage.visible = true;
                areas.push((b.x2 - b.x) * (b.y2 - b.y));
            }
        }
        characters.push(ch);
    }
    // Check before moving characters. Fully clipped glyphs survive in the
    // replay stream, but cannot account for visible content on another page.
    if inputs.config.preserve_table_text && !coverage.readable_table {
        coverage.readable_table = table_headers::has_readable_table(
            &pf_layouts, &lp_page, crop, &characters, &pre_skipped,
        );
    }
    let mut header_scopes = HashMap::new();
    if inputs.config.preserve_table_text && !tables.is_empty() {
        header_scopes = table_headers::preserved_rows(
            &pf_layouts, &tables, lp_page.curves(), &characters, &pre_skipped,
        );
    }
    areas.sort_by(f64::total_cmp);
    let med = median(&areas);

    babeldoc_ir::known_wrong!(
        id = "H4",
        stage = "ParagraphFinder",
        summary = "Assigns characters to paragraphs using a single DEFAULT_LAYOUT_PRIORITY ordering and hard-coded TEXT layout whitelist",
        stage2_note = "Review multi-class layout priority and translatability policy in M4",
    );

    let mut paras: Vec<WorkingParagraph> = Vec::new();
    let mut active = HashMap::<Option<u32>, (usize, Layout)>::new();
    let mut reference_fragments=HashMap::<(u64,u64),usize>::new();
    let mut skipped = Vec::new();
    for (idx, mut ch) in characters.into_iter().enumerate() {
        if pre_skipped.contains(&idx) {
            skipped.push(ch);
            continue;
        }
        let layout = lh::get_character_layout(&ch, &index, &map)?;
        let fid = lh::is_character_in_formula_layout(&ch, &index, &map)?;
        ch.set_formula_layout_id(fid);
        if !lh::is_text_layout(layout.as_ref()) || is_skipped_cid_122_125(&ch)
        {
            skipped.push(ch);
            continue;
        }
        let mut layout = layout.unwrap();
        if !*ch.vertical() && let Some(target)=clipped_lines.get(&layout.id) {layout=target.clone();}
        let b = char_visual(&ch)?;
        if let Some(scope) = header_scopes.get(&layout.id) && char_scope(&ch) == Some(scope) {
            skipped.push(ch);
            continue;
        }
        if inputs.config.preserve_table_text && let Some(caption) = table_captions.get(&layout.id)
            && tables.iter().any(|table| lh::table_owns_caption_edge_glyph(&b, caption, table))
        {
            skipped.push(ch);
            continue;
        }
        if !preserved_regions.is_empty() && !matches!(layout.name.as_str(),
            "table_caption" | "table_title" | "table_footnote" | "figure_caption" |
            "figure_title" | "chart_title" | "caption" | "caption_hybrid") {
            let (x, y) = ((b.x + b.x2) / 2., (b.y + b.y2) / 2.);
            if preserved_regions.iter().any(|r| r.x <= x && x <= r.x2 && r.y <= y && y <= r.y2) {
                skipped.push(ch);
                continue;
            }
        }
        let scope=char_scope(&ch).cloned().unwrap_or(RenderScope::PageMainStream);
        let xobj=match scope {RenderScope::PageMainStream=>None, RenderScope::FormXobject{xobj_id}=>Some(xobj_id.0)};
        let reference=lh::reference_entry_label(Some(&layout.name));
        let current=if let Some(fragment)=reference {reference_fragments.get(&fragment).copied()}
            else {active.get(&xobj).map(|(index,_)|*index)};
        let area=(b.x2-b.x)*(b.y2-b.y);
        let mut new=current.is_none();
        if reference.is_none() && let Some(index)=current && let Some((_,old))=active.get(&xobj) {
            let p=&paras[index];let comps_len=p.direct_chars.len();
            if !(area<med*0.05 && comps_len>0 && layout.id==old.id)
                && !HEIGHT_NOT_USFUL_CHAR_IN_CHAR.iter().any(|s|*s==ch.char_unicode_cow().as_deref()) {
                let unicode=ch.char_unicode_cow();
                if (layout.id!=old.id && !SPACE_REGEX.find(unicode.as_deref().unwrap_or("")).is_some_and(|m|m.start()==0))
                    || (lh::is_bullet_point(&ch)&&comps_len==0) {new=true;}
            }
        }
        let paragraph=if new {
            let index=paras.len();paras.push(WorkingParagraph {
                debug_id:id(inputs.debug_ids)?,layout_id:layout.id,raw_layout_label:layout.name.clone(),
                direct_chars:Vec::new(),lines:Vec::new(),bounding_box:None,scope,unicode:None,
                vertical:false,first_line_indent:false,render_order:None,
            });
            if let Some(fragment)=reference {reference_fragments.insert(fragment,index);active.remove(&xobj);}
            else {active.insert(xobj,(index,layout));}
            index
        } else {current.unwrap()};
        paras[paragraph].direct_chars.push(ch);
    }

    rejoin_clipped_text(&mut paras, &pf_layouts);
    for p in &mut paras {
        p.update(false)?;
    }

    // Retain Python font decoding / None-or-empty regex evaluation errors.
    for &font_id in lp_page.fonts() {
        if let Some(font) = fonts.try_get(font_id) {
            crate::shared::formula_helper::font_with_matcher(
                &font.name,
                inputs.config.formula_font_pattern_hits.as_ref(),
                inputs.config.formula_matcher.as_deref(),
            )?;
        }
    }
    for xobject in lp_page.xobjects() {
        for &font_id in xobject.fonts() {
            if let Some(font) = fonts.try_get(font_id) {
                crate::shared::formula_helper::font_with_matcher(
                    &font.name,
                    inputs.config.formula_font_pattern_hits.as_ref(),
                    inputs.config.formula_matcher.as_deref(),
                )?;
            }
        }
    }

    for p in &mut paras {
        p.split_lines(lp_page.styles())?;
    }
    for p in &mut paras {
        let caption = crate::translation::llm_only::is_caption(Some(&p.raw_layout_label));
        add_spaces_for_layout(&mut p.lines, caption)?;
        p.spacing()?;
        p.update(false)?;
    }

    if inputs.config.page_offset == 0 && lp_page.page_number().0 == 0 {
        paras = extract_masthead_labels(paras, &mut skipped, inputs.debug_ids)?;
    }
    let ocr = lp_page.ocr_signals();
    let vector = !ocr.bg_ge50 && !ocr.mask_only_ge50;
    if vector {
        paras = page_roles::separate_notes(paras, inputs.debug_ids)?;
    }
    paras = split_algorithms(paras, inputs.debug_ids)?;
    if let Some(titles) = inputs.config.outline_titles.get(&lp_page.page_number().0) {
        lists::identify_numbered_headings(&mut paras, titles);
    }
    paras = lists::split_lists(paras, inputs.debug_ids)?;

    let mut widths = vec![];
    for p in &paras {
        for l in &p.lines {
            let b = l.bounding_box();
            widths.push(b.x2 - b.x);
        }
    }
    widths.sort_by(f64::total_cmp);
    let width = median(&widths);

    let mut byline_index = (inputs.config.split_byline && inputs.config.page_offset == 0
        && lp_page.page_number().0 == 0).then(|| paras.iter().position(|p| {
            matches!(p.raw_layout_label.as_str(), "title" | "doc_title" | "title_hybrid")
                && paragraph_text(p).split_whitespace().count() >= 2
        })).flatten().map(|i| i + 1);
    let mut i = 0;
    while i < paras.len() {
        let label = Some(paras[i].raw_layout_label.as_str());
        if lh::is_list_item(label) || lh::reference_entry_label(label).is_some() {
            i += 1;
            continue;
        }
        let header=matches!(paras[i].raw_layout_label.as_str(), "abandon"|"header"|"page_header"|"page_header_hybrid");
        let lines_len = paras[i].lines.len();
        for j in 1..lines_len {
            let prev = &paras[i].lines[j - 1];
            let curr = &paras[i].lines[j];
            let b = *prev.bounding_box();
            let text = text_chars(prev.characters());
            let bullet = curr
                .characters()
                .first()
                .is_some_and(lh::is_bullet_point);
            let next=curr.bounding_box();
            let detached_header_row=header && b.y-next.y2>(b.y2-b.y).max(next.y2-next.y);
            let end_of_byline = byline_index == Some(i)
                && crate::translation::author_names::candidate_label(&paras[i].raw_layout_label)
                && crate::translation::author_names::affiliation_boundary(&text, &text_chars(curr.characters()));
            if end_of_byline || detached_header_row || DOTS_PATTERN.is_match(&text)
                || (inputs.config.split_short_lines
                    && b.x2 - b.x < width * inputs.config.short_line_split_factor)
                || bullet
            {
                let tail = paras[i].lines.split_off(j);
                let debug_id = id(inputs.debug_ids)?;
                let mut new_para = WorkingParagraph {
                    debug_id,
                    layout_id: paras[i].layout_id,
                    raw_layout_label: paras[i].raw_layout_label.clone(),
                    direct_chars: Vec::new(),
                    lines: tail,
                    bounding_box: Some(BoundingBox {
                        x: 0.,
                        y: 0.,
                        x2: 0.,
                        y2: 0.,
                    }),
                    scope: paras[i].scope.clone(),
                    unicode: Some(String::new()),
                    vertical: false,
                    first_line_indent: false,
                    render_order: None,
                };
                paras[i].update(false)?;
                new_para.update(false)?;
                paras.insert(i + 1, new_para);
                if byline_index.is_some_and(|index| i <= index) {
                    byline_index = byline_index.map(|index| index + 1);
                }
                break;
            }
        }
        i += 1;
    }

    if inputs.config.merge_alternating_line_numbers.unwrap_or(true) {
        let mut i = 0;
        while i + 2 < paras.len() {
            let mut j = i + 1;
            while j < paras.len() {
                let mut is_line_number = true;
                for line in &paras[j].lines {
                    for character in line.characters() {
                        if !character
                            .char_unicode_cow()
                            .as_deref()
                            .unwrap_or_default()
                            .chars()
                            .all(|c| c.is_ascii_digit() || python_space(c))
                        {
                            is_line_number = false;
                        }
                    }
                }
                if is_line_number {
                    j += 1;
                } else {
                    break;
                }
            }
            if j > i + 1
                && j < paras.len()
                && paras[i].layout_id == paras[j].layout_id
                && paras[i].scope == paras[j].scope
            {
                let mut tail = paras.remove(j);
                paras[i].lines.append(&mut tail.lines);
                paras[i].update(false)?;
            } else {
                i += 1;
            }
        }
    }

    for p in &mut paras {
        p.update(p.raw_layout_label != "journal_masthead_label")?;
        if inputs.config.preserve_table_text && table_captions.contains_key(&p.layout_id)
            && let Some(bounds) = &mut p.bounding_box {
            for table in &tables { separate_table_caption(bounds, table); }
        }
    }
    // Match metadata and word boundaries on the same spaced, normalized text
    // as translation. Raw glyphs may still contain ligatures such as ﬁ.
    if vector {
        section_body::restore(&mut paras, &pf_layouts);
        page_roles::restore(&mut paras, &pf_layouts)?;
    }
    mark_cross_column_continuations(&mut paras);

    let final_skipped = skipped;

    fix_overlap(&mut paras, *lp_page.page_number())?;
    page_roles::fit_partial_rows(&mut paras);

    let mut debug_rects: Vec<ParagraphFinderDebugRectangle> =
        std::mem::take(lp_page.debug_rectangles_mut())
            .into_iter()
            .map(babeldoc_ir::LayoutParserDebugRectangle::into_paragraph_finder)
            .collect();

    for p in &mut paras {
        let mut order: Option<i64> = None;
        for l in &p.lines {
            if inputs.config.debug {
                let gs = palette.graphic_state(&INDIGO, graphic_ops, graphic_states);
                debug_rects.push(ParagraphFinderDebugRectangle::new(
                    DebugRectangleGeometry::Fixed {
                        bounding_box: *l.bounding_box(),
                    },
                    gs,
                    Some(0.2),
                    RenderScope::PageMainStream,
                    RenderOrder::OcrForeground { sub: 0 },
                ));
            }
            for ch in l.characters() {
                if let RenderOrder::Original { order: o, .. } = *ch.render_order() {
                    order = Some(order.map_or(o, |prev| prev.min(o)));
                }
            }
        }
        p.render_order = order;
    }

    let final_paragraphs = paras
        .into_iter()
        .enumerate()
        .map(|(idx, p)| {
            let id = ParagraphId((idx + 1) as u32);
            let mut link_destinations=p.lines.iter().flat_map(|line|line.characters()).filter_map(|ch|*ch.link_anchor_id()).filter(|id|*id<0).collect::<Vec<_>>();
            link_destinations.sort_unstable();link_destinations.dedup();
            // Line kinds guide the split only. Preserve the row boundary without
            // treating control words or comments as untranslatable source code.
            let (layout_role, raw_layout_label) = match p.raw_layout_label.as_str() {
                "algorithm_step" | "algorithm_code" | "algorithm_comment" => (
                    ParagraphLayoutRole::OtherText { label: lh::ALGORITHM_ROW.into() },
                    "plain text".into(),
                ),
                _ => (layout_role_from_label(&p.raw_layout_label), p.raw_layout_label),
            };
            let origin = ParagraphOrigin::DocumentText {
                debug_id: DebugId(p.debug_id),
                layout_id: p.layout_id,
                layout_role,
                raw_layout_label,
            };
            let content = p
                .lines
                .into_iter()
                .map(|value| ParagraphFinderParagraphContent::Line { value })
                .collect();
            ParagraphFinderParagraph::new(
                link_destinations,
                id,
                origin,
                p.bounding_box,
                None,
                content,
                p.scope,
                p.unicode,
                p.vertical,
                p.first_line_indent,
                p.render_order,
                babeldoc_ir::ParagraphOcrState::VisibleVector,
                None,
            )
        })
        .collect();

    let xobjects = lp_page
        .xobjects()
        .iter()
        .cloned()
        .map(babeldoc_ir::LayoutParserFormXobject::into_paragraph_finder)
        .collect();
    let debug_labels = std::mem::take(lp_page.debug_labels_mut())
        .into_iter()
        .map(babeldoc_ir::LayoutParserDebugLabel::into_paragraph_finder)
        .collect();
    let curves = lp_page
        .curves()
        .iter()
        .cloned()
        .map(babeldoc_ir::LayoutParserCurve::into_paragraph_finder)
        .collect();
    let forms = lp_page
        .forms()
        .iter()
        .cloned()
        .map(babeldoc_ir::LayoutParserFormInstance::into_paragraph_finder)
        .collect();

    let page = lp_page.into_paragraph_finder(
        xobjects,
        pf_layouts,
        debug_rects,
        debug_labels,
        final_paragraphs,
        final_skipped,
        curves,
        forms,
    );
    Ok(page)
}

fn fix_overlap(
    paras: &mut [WorkingParagraph],
    page_number: babeldoc_ir::PageNumber,
) -> Result<(), StageError> {
    let n = paras.len();
    if n < 2 {
        return Ok(());
    }
    let limit = n * n;
    let mut iterations = 0;
    while iterations < limit {
        iterations += 1;
        let mut found = false;
        for i in 0..n {
            for j in i + 1..n {
                let (Some(aa), Some(bb)) = (paras[i].bounding_box, paras[j].bounding_box) else {
                    continue;
                };
                if paras[i].scope != paras[j].scope {
                    continue;
                }
                let (ax, ay, ax2, ay2) = (aa.x, aa.y, aa.x2, aa.y2);
                let (bx, by, bx2, by2) = (bb.x, bb.y, bb.x2, bb.y2);
                if ax >= bx2
                    || ax2 <= bx
                    || ay >= by2
                    || ay2 <= by
                    || (ay <= by && ay2 >= by2)
                    || (by <= ay && by2 >= ay2)
                {
                    continue;
                }
                let ys = ay.max(by);
                let ye = ay2.min(by2);
                if ye - ys <= 1e-6 || ax2.min(bx2) - ax.max(bx) <= 1e-6 {
                    continue;
                }
                found = true;
                let hi = if ay2 > by && ay < by {
                    j
                } else if ay2 < by2 {
                    j
                } else {
                    i
                };
                let lo = if hi == i { j } else { i };
                let mid = ys + (ye - ys) / 2.;
                let h_y = paras[hi].bounding_box.unwrap().y;
                let l_y2 = paras[lo].bounding_box.unwrap().y2;
                if mid > h_y && mid < l_y2 {
                    paras[hi].bounding_box.as_mut().unwrap().y = mid + 1.;
                    paras[lo].bounding_box.as_mut().unwrap().y2 = mid - 1.;
                } else {
                    let higher = paras[hi].debug_id.as_str();
                    let lower = paras[lo].debug_id.as_str();
                    let hb = paras[hi].bounding_box;
                    let lb = paras[lo].bounding_box;
                    warn!(
                        target: LOG_TARGET,
                        "Could not resolve overlap between paragraphs {higher} and {lower} using simple midpoint strategy. Midpoint: {mid}, Higher Box: {hb:?}, Lower Box: {lb:?}"
                    );
                }
            }
        }
        if !found {
            break;
        }
    }
    if iterations == limit {
        warn!(
            target: LOG_TARGET,
            "Maximum iterations ({iterations}) reached in fix_overlapping_paragraphs for page {}. Some overlaps might remain.",
            page_number.0
        );
    }
    Ok(())
}

#[cfg(test)]
mod masthead_tests {
    use super::*;

    #[test]
    fn table_glyph_grazing_a_caption_stays_in_the_table() {
        let table = BoundingBox { x: 10., y: 40., x2: 90., y2: 80. };
        let caption = BoundingBox { x: 8., y: 24., x2: 95., y2: 42. };
        let denominator = BoundingBox { x: 36., y: 41.8, x2: 38., y2: 45. };
        let punctuation = BoundingBox { x: 36., y: 36., x2: 38., y2: 43. };
        let shared = BoundingBox { x: 36., y: 40., x2: 38., y2: 42. };
        assert!(lh::table_owns_caption_edge_glyph(&denominator, &caption, &table));
        assert!(!lh::table_owns_caption_edge_glyph(&punctuation, &caption, &table));
        assert!(!lh::table_owns_caption_edge_glyph(&shared, &caption, &table));
        let above = BoundingBox { y: 79., y2: 95., ..caption };
        let numerator = BoundingBox { y: 76., y2: 79.1, ..denominator };
        assert!(lh::table_owns_caption_edge_glyph(&numerator, &above, &table));
    }

    #[test]
    fn table_caption_bounds_stop_at_the_adjacent_table() {
        let table = BoundingBox { x: 10., y: 40., x2: 90., y2: 80. };
        let mut below = BoundingBox { x: 8., y: 24., x2: 95., y2: 43. };
        let mut above = BoundingBox { x: 8., y: 78., x2: 95., y2: 91. };
        let mut neighboring_column = BoundingBox { x: 93., x2: 150., ..below };
        let mut embedded = BoundingBox { y: 50., y2: 70., ..below };
        separate_table_caption(&mut below, &table);
        separate_table_caption(&mut above, &table);
        separate_table_caption(&mut neighboring_column, &table);
        separate_table_caption(&mut embedded, &table);
        assert_eq!((below.y, below.y2), (24., 40.));
        assert_eq!((above.y, above.y2), (80., 91.));
        assert_eq!((neighboring_column.y, neighboring_column.y2), (24., 43.));
        assert_eq!((embedded.y, embedded.y2), (50., 70.));
    }

    #[test]
    fn anchor_space_painted_over_ink_does_not_split_words_or_remove_real_gaps() {
        let mut chars = row_at("Coastal wind", "", 20., 35., 4.).characters().clone();
        let overlay = row_at(" ", "", 20., 35., 3.).characters()[0].clone();
        chars.push(overlay);
        assert_eq!(text_chars(&order_horizontal_line(chars)), "Coastal wind");
    }

    fn low_underscore_row(text: &str) -> (WorkingParagraph, babeldoc_ir::StylePool) {
        let mut styles = babeldoc_ir::StylePool::new();
        for state in [0, 1] {
            styles.push(babeldoc_ir::CharacterStyle {
                graphic_state: GraphicStateId(state), font_key: None, font_size: Some(8.966),
            });
        }
        let mut chars = row(text, "", 687.226).characters().clone();
        for (i, ch) in chars.iter_mut().enumerate() {
            let x = 225.321 + i as f64 * 4.483;
            let b = BoundingBox { x, x2: x + 4.483, y: 687.226, y2: 696.192 };
            ch.set_bounding_box(b);
            let low = ch.char_unicode_cow().as_deref() == Some("_");
            if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = ch.payload_mut() {
                *visual_bbox = if low { BoundingBox { y: 686.105, y2: 686.554, ..b } }
                    else { BoundingBox { y: 687.047, y2: 693.431, ..b } };
            }
        }
        (WorkingParagraph {
            debug_id: "ABCDE".into(), layout_id: LayoutId(7), raw_layout_label: "table_caption".into(),
            direct_chars: chars, lines: vec![], bounding_box: None, scope: RenderScope::PageMainStream,
            unicode: None, vertical: false, first_line_indent: false, render_order: None,
        }, styles)
    }

    #[test]
    fn low_identifier_underscore_stays_in_place_without_changing_the_ink() {
        for text in ["CNN_Model.", "Table 1. The CNN_Model.", "Dense_3", "A_B_C",
            "Check the file name scan_45_6 first.", "abc1_2", "A_1_2_3", "id__45__6", "1__2A"] {
            let (mut p, styles) = low_underscore_row(text);
            let original = p.direct_chars.clone();
            p.split_lines(&styles).unwrap();
            add_spaces_to_lines(&mut p.lines).unwrap();
            assert_eq!(p.lines.len(), 1, "{text}");
            assert_eq!(text_chars(p.lines[0].characters()), text);
            assert_eq!(p.lines[0].characters(), &original);
            assert_eq!(p.lines[0].bounding_box().y, 686.105);
        }
    }

    #[test]
    fn low_underscore_does_not_bridge_scripts_or_unrelated_glyphs() {
        for case in ["lowered", "raised", "gap", "style", "scope", "order", "vertical", "formula", "digits", "punctuation", "link", "remote_link", "remote_gap", "space"] {
            let text = match case { "digits" => "1_3", "punctuation" => "A_)",
                "remote_link" | "remote_gap" => "A1_3", "space" => "A 1_3", _ => "A_3" };
            let (mut p, styles) = low_underscore_row(text);
            let next = &mut p.direct_chars[2];
            match case {
                "lowered" => next.bounding_box_mut().y -= 1.5,
                "raised" => next.bounding_box_mut().y += 1.5,
                "gap" => next.bounding_box_mut().x += 2.,
                "style" => next.set_style(babeldoc_ir::StyleId(1)),
                "scope" => if let ParagraphFinderCharacterPayload::SourceGlyph { scope, .. } = next.payload_mut() {
                    *scope = RenderScope::FormXobject { xobj_id: babeldoc_ir::XobjId(1) };
                },
                "vertical" | "order" => {
                    let order = if case == "order" { 10 } else { 2 };
                    *next = ParagraphFinderCharacter::new(
                        None, None, *next.style(), *next.bounding_box(), RenderOrder::Original { order, sub: 0 },
                        *next.advance(), case == "vertical", None, false, None, next.payload().clone(),
                    );
                }
                "formula" => next.set_formula_layout_id(Some(LayoutId(1))),
                "link" => next.set_link_anchor_id(Some(7)),
                "remote_link" => p.direct_chars[0].set_link_anchor_id(Some(7)),
                "remote_gap" => p.direct_chars[0].bounding_box_mut().x2 -= 2.,
                _ => (),
            }
            p.split_lines(&styles).unwrap();
            assert_eq!(p.lines.len(), 2, "{case}");
            assert_eq!(text_chars(p.lines[1].characters()), "_", "{case}");
        }
    }

    #[test]
    fn decorative_initial_requires_a_sunken_baseline_and_a_close_letter() {
        let head = row_at("D", "", 12., 10., 12.).characters()[0].clone();
        let mut head = head;
        head.set_bounding_box(BoundingBox { x: 10., x2: 22., y: 0., y2: 20. });
        let following = |x, y, letter: &str| {
            let mut ch = row_at(letter, "", y, x, 5.).characters()[0].clone();
            ch.set_bounding_box(BoundingBox { x, x2: x + 5., y, y2: y + 8. });
            ch
        };
        assert!(lh::drop_cap_pair(&head, &following(23., 9., "e")));
        assert!(!lh::drop_cap_pair(&head, &following(23., 0., "e")));
        assert!(!lh::drop_cap_pair(&head, &following(37., 9., "e")));
        assert!(!lh::drop_cap_pair(&head, &following(23., 9., "5")));
    }

    #[test]
    fn clipped_running_headers_keep_their_edges_without_absorbing_body_lines() {
        let region = |id, label: &str, x, y, x2| ParagraphFinderLayoutRegion::new(
            LayoutId(id), BoundingBox { x, y, x2, y2: y + 8. }, label.into(), None,
        );
        let lines = clipped_line_layouts(&[
            region(1, "abandon", 546., 764., 565.),
            region(2, "fallback_line", 40., 764., 539.),
            region(3, "fallback_line", 40., 734., 290.),
        ], &BoundingBox { x: 0., y: 0., x2: 612., y2: 792. });
        assert_eq!(lines[&LayoutId(2)].id, LayoutId(1));
        assert!(!lines.contains_key(&LayoutId(3)));
    }

    #[test]
    fn split_margin_regions_share_their_role_without_absorbing_content() {
        for (role, baseline, scale) in [("abandon", 756., 1.), ("page_header", 756., 2.), ("footer", 32., 0.5)] {
            let region = |id, label: &str, left, bottom, right, top| ParagraphFinderLayoutRegion::new(
                LayoutId(id), BoundingBox { x: left * scale, y: bottom * scale, x2: right * scale, y2: top * scale }, label.into(), None,
            );
            let crop = BoundingBox { x: 0., y: 0., x2: 600. * scale, y2: 800. * scale };
            let mut regions = vec![
                region(1, role, 50., baseline - 6., 150., baseline + 8.),
                region(2, "fallback_line", 55., baseline, 500., baseline + 12.),
            ];
            assert!(clipped_line_layouts(&regions, &crop).is_empty());
            regions.push(region(3, role, 420., baseline + 2., 510., baseline + 11.));
            let lines = clipped_line_layouts(&regions, &crop);
            let margin = &lines[&LayoutId(2)];
            assert_eq!(margin.id, LayoutId(2));
            assert_eq!(margin.name, role);
            for content in ["plain text", "title", "formula", "figure_caption"] {
                regions.push(region(4, content, 175., baseline, 390., baseline + 12.));
                assert!(clipped_line_layouts(&regions, &crop).is_empty());
                regions.pop();
            }
            regions[2] = region(3, role, 52., baseline, 146., baseline + 9.);
            assert!(clipped_line_layouts(&regions, &crop).is_empty());
        }
    }

    #[test]
    fn a_clipped_body_row_keeps_both_ends_but_never_bridges_columns() {
        let region = |id, label: &str, x, y, x2, y2| ParagraphFinderLayoutRegion::new(
            LayoutId(id), BoundingBox { x, y, x2, y2 }, label.into(), None,
        );
        let lines = clipped_line_layouts(&[
            region(1, "plain text", 180., 210., 549., 233.),
            region(2, "fallback_line", 168., 221., 556., 232.),
            region(3, "fallback_line", 156., 211., 310., 222.),
            region(4, "fallback_line", 40., 221., 556., 232.),
            region(5, "plain text", 40., 210., 148., 233.),
            region(6, "fallback_line", 145., 211., 310., 222.),
        ], &BoundingBox { x: 0., y: 0., x2: 612., y2: 792. });
        assert_eq!(lines[&LayoutId(2)].id, LayoutId(1));
        assert_eq!(lines[&LayoutId(3)].id, LayoutId(1));
        assert!(!lines.contains_key(&LayoutId(4)));
        assert!(!lines.contains_key(&LayoutId(6)));
    }

    #[test]
    fn a_body_box_cutting_two_words_rejoins_the_same_unassigned_line() {
        let run = |layout, label: &str, s: &str, x, y| WorkingParagraph {
            layout_id: LayoutId(layout), raw_layout_label: label.into(), debug_id: "ABCDE".into(),
            direct_chars: row_at(s, "", y, x, 1.).characters().clone(), lines: vec![],
            bounding_box: None, scope: RenderScope::PageMainStream, unicode: None, vertical: false,
            first_line_indent: false, render_order: None,
        };
        for (id, x, y, expected) in [(1, 39.02, 50., 1), (3, 39.02, 50., 3), (1, 39.6, 50., 3), (1, 39., 46., 3)] {
            let mut rows = vec![run(1, "fallback_line", "Keywords: spec", 10., 50.),
                run(2, "plain text", "trum, waveguide", 24., 50.),
                run(id, "fallback_line", "s.", x, y)];
            rejoin_clipped_text(&mut rows, &[]);
            assert_eq!(rows.len(), expected);
            if expected == 1 {
                assert_eq!(rows[0].raw_layout_label, "plain text");
                assert_eq!(text_chars(&rows[0].direct_chars), "Keywords: spectrum, waveguides.");
            }
        }
    }

    #[test]
    fn clipped_wrapped_word_needs_an_aligned_adjacent_line_and_matching_body_owner() {
        let mut styles = babeldoc_ir::StylePool::new();
        styles.push(babeldoc_ir::CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: None, font_size: Some(1.),
        });
        let run = |layout, label: &str, s: &str, x, y| WorkingParagraph {
            layout_id: LayoutId(layout), raw_layout_label: label.into(), debug_id: "ABCDE".into(),
            direct_chars: row_at(s, "", y, x, 0.5).characters().clone(), lines: vec![],
            bounding_box: None, scope: RenderScope::PageMainStream, unicode: None, vertical: false,
            first_line_indent: false, render_order: None,
        };
        for (id, x, y, gap, suffix, expected) in [
            (1, 10., 48.9, 0.01, "s.", 1),
            (1, 10., 48.9, -0.01, "ning the sample.", 1),
            (1, 10., 48.9, 0.40, "it again.", 3),
            (1, 10., 46.0, 0.01, "s.", 3),
            (1, 35., 48.9, 0.01, "s.", 3),
            (3, 10., 48.9, 0.01, "s.", 3),
        ] {
            let mut rows = vec![
                run(1, "text", "The instrument also", 10., 50.),
                run(2, "fallback_line", "scan", x, y),
                run(id, "text", suffix, x + 2. + gap, y),
            ];
            rejoin_clipped_text(&mut rows, &[]);
            assert_eq!(rows.len(), expected);
            if expected == 1 {
                assert_eq!(rows[0].layout_id, LayoutId(1));
                rows[0].split_lines(&styles).unwrap();
                assert_eq!(rows[0].lines.len(), 2);
                assert_eq!(text_chars(rows[0].lines[0].characters()), "The instrument also");
                assert_eq!(text_chars(rows[0].lines[1].characters()), format!("scan{suffix}"));
            }
        }
    }

    #[test]
    fn clipped_last_line_keeps_scripts_in_the_sentence_and_stops_at_the_next_row() {
        let fragment = |owner, label: &str, text: &str, left, baseline| WorkingParagraph {
            layout_id: LayoutId(owner), raw_layout_label: label.into(), debug_id: "ABCDE".into(),
            direct_chars: row_at(text, "", baseline, left, 0.5).characters().clone(), lines: vec![],
            bounding_box: None, scope: RenderScope::PageMainStream, unicode: None, vertical: false,
            first_line_indent: false, render_order: None,
        };
        for (phrase, ending, index, shift, start, same_scope, joins) in [
            ("The peak is near", "at z", "j", -0.2, 10., true, true),
            ("The peak is near", "by r", "2", 0.4, 10., true, true),
            ("The peak is here.", "at z", "j", -0.2, 10., true, false),
            ("The peak is near", "at z", "j", -0.2, 31., true, false),
            ("The peak is near", "at z", "j", -0.2, 10., false, false),
        ] {
            let mut tail = fragment(2, "fallback_line", ending, start, 48.9);
            if !same_scope { tail.scope = RenderScope::FormXobject { xobj_id: babeldoc_ir::XobjId(7) }; }
            let mut script = fragment(3, "plain text", index, start + 2., 48.9 + shift);
            let glyph = &mut script.direct_chars[0];
            glyph.set_bounding_box(BoundingBox { y2: 49.55 + shift, ..*glyph.bounding_box() });
            let mut rows = vec![
                fragment(1, "plain text", phrase, 11.3, 50.), tail, script,
                fragment(4, "fallback_line", ".", start + 2.5, 48.9),
                fragment(3, "plain text", "Next paragraph.", 11.3, 47.8),
            ];
            let layout = ParagraphFinderLayoutRegion::new(LayoutId(1),
                BoundingBox { x: 12.7, x2: 20., y: 48.6, y2: 51. }, "plain text".into(), None);
            rejoin_clipped_text(&mut rows, &[layout]);
            assert_eq!(rows.len(), if joins { 2 } else { 5 }, "{phrase} / {ending} / {start}");
            if joins {
                assert_eq!(text_chars(&rows[0].direct_chars), format!("{phrase}{ending}{index}."));
                assert_eq!(text_chars(&rows[1].direct_chars), "Next paragraph.");
            }
        }
    }

    #[test]
    fn a_detached_last_letter_rejoins_only_at_the_same_baseline_and_word_spacing() {
        let run = |layout, s: &str, x, y| WorkingParagraph {
            layout_id: LayoutId(layout), raw_layout_label: "plain text".into(), debug_id: "ABCDE".into(),
            direct_chars: row_at(s, "", y, x, 1.).characters().clone(), lines: vec![],
            bounding_box: None, scope: RenderScope::PageMainStream, unicode: None, vertical: false,
            first_line_indent: false, render_order: None,
        };
        for (x, y, count) in [(19.02, 50., 1), (19.8, 50., 3), (19., 49., 3)] {
            let mut p = vec![run(1, "structura", 10., 50.), run(2, "l ", x, y), run(1, "design", 0., 45.)];
            rejoin_clipped_text(&mut p, &[]);
            assert_eq!(p.len(), count);
            if count == 1 { assert_eq!(text_chars(&p[0].direct_chars), "structural design"); }
        }
    }

    #[test]
    fn detached_subscript_comma_stays_with_its_neighbors_on_the_same_baseline() {
        let fragment = |owner, text: &str, left, width, baseline| {
            let mut glyphs = row_at(text, "", baseline, left, width).characters().clone();
            for glyph in &mut glyphs {
                glyph.set_bounding_box(BoundingBox { y2: baseline + 6.65, ..*glyph.bounding_box() });
            }
            WorkingParagraph {
                layout_id: LayoutId(owner), raw_layout_label: "plain text".into(), debug_id: "ABCDE".into(),
                direct_chars: glyphs, lines: vec![], bounding_box: None, scope: RenderScope::PageMainStream,
                unicode: None, vertical: false, first_line_indent: false, render_order: None,
            }
        };
        for (owner, baseline, start, mark, expected) in [
            (1, 104.775, 103.525, ",", 1),
            (1, 103.0, 103.525, ",", 3),
            (1, 104.775, 108.0, ",", 3),
            (4, 104.775, 103.525, ",", 3),
            (1, 104.775, 103.525, "*", 3),
        ] {
            let mut punctuation = fragment(3, mark, 101.676, 1.663, baseline);
            punctuation.direct_chars[0].set_style(babeldoc_ir::StyleId(1));
            let mut paragraphs = vec![
                fragment(1, "eff", 95.126, 2.183, 104.775),
                punctuation,
                fragment(owner, "min in perfect accordance", start, 3., 104.775),
                fragment(3, "The benchmark", 58.1, 4., 95.645),
            ];
            rejoin_clipped_text(&mut paragraphs, &[]);
            assert_eq!(paragraphs.len(), expected + 1, "{mark} at {baseline}, {start}");
            if expected == 1 {
                assert_eq!(text_chars(&paragraphs[0].direct_chars), "eff,min in perfect accordance");
                assert_eq!(text_chars(&paragraphs[1].direct_chars), "The benchmark");
            }
        }
    }

    #[test]
    fn fractional_word_gaps_do_not_fuse_a_unit_with_the_following_word() {
        let mut line = row_at("0.37", "", 10., 0., 1.);
        line.characters_mut().extend(row_at("mm", "", 10., 6.485, 1.).characters().iter().cloned());
        line.characters_mut().extend(row_at("and", "", 10., 10.96, 1.).characters().iter().cloned());
        add_spaces_to_lines(std::slice::from_mut(&mut line)).unwrap();
        assert_eq!(text_chars(line.characters()), "0.37 mm and");
    }

    #[test]
    fn near_equal_word_gaps_respect_caption_and_prose_link_boundaries() {
        for (caption, linked_suffix, expected) in [
            (true, "", "Schematic configuration of"),
            (false, "", "Schematic configuration of"),
            (true, "c", "Schematic configuration of"),
            (false, "c", "Schematicconfiguration of"),
        ] {
            let mut line = row_at("Schematic", linked_suffix, 10., 0., 1.);
            line.characters_mut().append(row_at("configuration", "", 10., 11.5544, 1.).characters_mut());
            line.characters_mut().append(row_at("of", "", 10., 27.1678, 1.).characters_mut());
            add_spaces_for_layout(std::slice::from_mut(&mut line), caption).unwrap();
            assert_eq!(text_chars(line.characters()), expected, "caption={caption}, link={linked_suffix}");
        }
    }

    #[test]
    fn overlapping_caption_tail_keeps_cids_on_its_own_baseline() {
        let mut styles = babeldoc_ir::StylePool::new();
        for size in [10., 6.] {
            styles.push(babeldoc_ir::CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: None, font_size: Some(size),
            });
        }
        for (label, offset, style, left, text, expected) in [
            ("figure_caption", 11.2, 0, 0., "is???.", 2),
            ("figure_caption", 11.2, 0, 0., "at???.", 2),
            ("figure_caption", 11.2, 0, 0., "by∂.", 2),
            ("figure_caption", 11.2, 0, 0., "is .", 1),
            ("figure_caption", 11.2, 0, 0., "is,.", 1),
            ("figure_caption", 11.2, 0, 0., "is12.", 1),
            ("figure_caption", 11.2, 0, 20., "is???.", 1),
            ("plain text", 11.2, 0, 0., "is???.", 1),
            ("figure_caption", 11.2, 1, 0., "is???.", 1),
            ("figure_caption", 22., 0, 0., "is???.", 1),
        ] {
            let mut chars = row("Figure showing the signal", "", 60.).characters().clone();
            let mut tail = row_at(text, "", 60. - offset, left, 1.).characters().clone();
            for glyph in &mut tail {
                glyph.set_style(babeldoc_ir::StyleId(style));
                if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, decode, .. } = glyph.payload_mut() {
                    // The ink overlaps the previous row, so projection alone cannot separate them.
                    visual_bbox.y2 = 60.5;
                    if matches!(decode, UnicodeDecodeStatus::Decoded { text } if text == "?") {
                        *decode = UnicodeDecodeStatus::FallbackCid { cid: 104 };
                    }
                }
            }
            if text == "is???." { tail[4].set_style(babeldoc_ir::StyleId(1)); }
            chars.extend(tail.iter().rev().cloned());
            let mut paragraph = WorkingParagraph {
                layout_id: LayoutId(1), raw_layout_label: label.into(), debug_id: "ABCDE".into(),
                direct_chars: chars, lines: vec![], bounding_box: None, scope: RenderScope::PageMainStream,
                unicode: None, vertical: false, first_line_indent: false, render_order: None,
            };
            paragraph.split_lines(&styles).unwrap();
            assert_eq!(paragraph.lines.len(), expected, "{label} {offset} {style}");
            if expected == 2 { assert_eq!(paragraph.lines[1].characters(), &tail); }
        }
    }

    pub(super) fn row(text: &str, linked_suffix: &str, y: f64) -> ParagraphFinderLine {
        row_at(text, linked_suffix, y, 0., 1.)
    }

    pub(super) fn row_at(
        text: &str,
        linked_suffix: &str,
        y: f64,
        x_start: f64,
        character_width: f64,
    ) -> ParagraphFinderLine {
        let chars = text.char_indices().map(|(index, c)| {
            let x = x_start + index as f64 * character_width;
            let b = BoundingBox { x, y, x2: x + character_width, y2: y + 1. };
            let link = (!linked_suffix.is_empty() && index >= text.len() - linked_suffix.len()).then_some(3);
            ParagraphFinderCharacter::new(link, None, babeldoc_ir::StyleId(0), b,
                RenderOrder::Original { order: x as i64, sub: 0 }, 1., false, None, false, None,
                ParagraphFinderCharacterPayload::SourceGlyph {
                    cid: i64::from(c as u32), decode: UnicodeDecodeStatus::Decoded { text: c.to_string() },
                    visual_bbox: b, scope: RenderScope::PageMainStream, render_mode: Default::default(),
                    visibility: Default::default(),
                })
        }).collect();
        let width = text.chars().count() as f64 * character_width;
        ParagraphFinderLine::new(BoundingBox { x: x_start, y, x2: x_start + width, y2: y + 1. }, chars)
    }

    // Two rows 15.727 pt apart. The extension font paints downwards from
    // the top of a delimiter, while the surrounding text uses a baseline.
    fn math_rows(symbol: &str, origin: f64, bottom: f64, top: f64, mode: &str) -> Vec<String> {
        let mut styles = babeldoc_ir::StylePool::new();
        styles.push(babeldoc_ir::CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: None, font_size: Some(10.),
        });
        let mut chars = row_at("upper(x)", "", 55.727, 100., 1.).characters().clone();
        let order = if mode == "unrelated" { 70. } else { 9. };
        let mut mark = row_at(symbol, "", origin, order, 1.).characters()[0].clone();
        mark.set_bounding_box(BoundingBox { x: 9., x2: 10., y: origin, y2: origin + 10. });
        if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = mark.payload_mut() {
            *visual_bbox = BoundingBox { x: 9., x2: 10., y: bottom, y2: top };
        }
        if mode == "link" { mark.set_link_anchor_id(Some(3)); }
        if mode == "display" { mark.set_formula_layout_id(Some(LayoutId(5))); }
        chars.push(mark);
        let mut lower = row_at("lower(y)", "", 40., 10., 1.).characters().clone();
        if mode == "gap" {
            for c in &mut lower {
                c.bounding_box_mut().x += 60.;
                c.bounding_box_mut().x2 += 60.;
            }
        }
        chars.extend(lower);
        split_overlapping_lines(chars, &styles, "plain text")
            .iter().map(|line| text_chars(line)).collect()
    }

    #[test]
    fn top_anchored_math_follows_the_ink_and_neighbor() {
        for (symbol, origin, bottom, top) in [
            ("[", 50.998, 33.52, 51.46),
            ("√", 48.430, 38.92, 48.90),
            ("]", 50.998, 33.52, 51.46),
        ] {
            let rows = math_rows(symbol, origin, bottom, top, "");
            assert_eq!(rows, ["upper(x)".to_string(), format!("{symbol}lower(y)")]);
        }
    }

    #[test]
    fn top_anchored_math_preserves_ambiguous_or_unrelated_rows() {
        for (symbol, origin, bottom, top, mode) in [
            ("[", 55.727, 54., 63., ""),        // normal square bracket
            ("[", 50.998, 33.52, 51.46, "link"),
            ("√", 48.430, 38.92, 48.90, "display"),
            ("{", 55.727, 33., 58., ""),       // brace spans both rows
            ("√", 50.998, 47., 55., ""),       // upper row's own math
            ("]", 50.998, 33.52, 51.46, "gap"),
            ("[", 50.998, 33.52, 51.46, "unrelated"),
            ("²", 50.998, 33.52, 51.46, ""),
            ("₂", 50.998, 33.52, 51.46, ""),
        ] {
            let rows = math_rows(symbol, origin, bottom, top, mode);
            assert_eq!(rows, [format!("upper(x){symbol}"), "lower(y)".to_string()], "{mode}");
        }
    }

    #[test]
    fn overlapping_short_line_needs_a_nearby_peer_of_the_same_size() {
        let mut styles = babeldoc_ir::StylePool::new();
        for size in [10., 6.] {
            styles.push(babeldoc_ir::CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: None, font_size: Some(size),
            });
        }
        for (text, offset, style, link, reference, expected) in [
            ("(Fig. 4).", 10., 0, false, false, 2),
            ("See", 9.5, 0, false, false, 2),
            ("2201", 10., 0, true, false, 2),
            ("2025", 10., 0, false, true, 2),
            ("2025", 10., 0, false, false, 1),
            (">7 nm.", 10., 0, false, false, 2),
            ("25 kg", 10., 0, false, false, 2),
            ("82 mm.", 4., 0, false, false, 1),
            ("6 nm", 10., 1, false, false, 1),
            ("abc", 10., 1, false, false, 1),
            ("abc", 4., 0, false, false, 1),
            ("ab", 10., 0, false, false, 1),
            ("xyz", 35., 0, false, false, 1),
        ] {
            let mut chars = row("A continuous sentence", "", 60.).characters().clone();
            let mut tail = row(text, if link { text } else { "" }, 60. - offset);
            for ch in tail.characters_mut() { ch.set_style(babeldoc_ir::StyleId(style)); }
            chars.append(tail.characters_mut());
            let label = if reference { "reference_entry:1:0" } else { "plain text" };
            let rows = split_overlapping_lines(chars, &styles, label);
            assert_eq!(rows.len(), expected, "{text} at offset {offset}");
            if expected == 2 {
                assert_eq!(text_chars(&rows[0]), "A continuous sentence");
                assert_eq!(text_chars(&rows[1]), text);
            }
        }
    }

    #[test]
    fn decimal_value_is_kept_with_an_adjacent_assignment_continuation() {
        let mut styles = babeldoc_ir::StylePool::new();
        styles.push(babeldoc_ir::CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: None, font_size: Some(10.),
        });
        let split = |upper: &str, lower: &str, left: f64, label: &str| {
            let mut chars = row_at("additionally examined around the continuously", "", 420.295, 70.866, 5.).characters().clone();
            chars.extend(row_at(upper, "", 406.966, 70.866, 5.).characters().iter().cloned());
            chars.extend(row_at(lower, "", 393.637, left, 5.).characters().iter().cloned());
            split_overlapping_lines(chars, &styles, label)
        };
        let upper = "optimised configuration: RI1 = 1.452067, RI2 = ";
        let lower = "1.449008, RI3 = 1.448929";
        let lines = split(upper, lower, 70.866, "plain text");
        assert_eq!(lines.len(), 3);
        assert_eq!(text_chars(&lines[1]), upper);
        assert_eq!(text_chars(&lines[2]), lower);
        // The two established prose rows remain separate in the negative cases.
        assert_eq!(split(upper, "2025, RI3", 70.866, "plain text").len(), 2);
        assert_eq!(split(upper.trim_end_matches("= "), lower, 70.866, "plain text").len(), 2);
        assert_eq!(split(upper, lower, 100., "plain text").len(), 2);
        assert_eq!(split(upper, lower, 70.866, "figure_caption").len(), 2);
        assert_eq!(split("RI2 =", lower, 70.866, "plain text").len(), 1);
    }

    #[test]
    fn grouped_masthead_yields_translatable_labels_and_replays_linked_source_glyphs() {
        let url = "www.elsevier.com/locate/optcom";
        let title = "Optics Communications";
        let page = vec![WorkingParagraph {
            debug_id: "ABCDE".into(), layout_id: LayoutId(2), raw_layout_label: "abandon".into(),
            direct_chars: vec![], lines: vec![
                row("Contents listsavailableat ScienceDirect", "ScienceDirect", 70.),
                row_at(title, "", 50., 226., 6.6),
                row(&format!("journalhomepage: {url}"), url, 30.),
            ],
            bounding_box: Some(BoundingBox { x: 37., y: 30., x2: 557., y2: 71. }), scope: RenderScope::PageMainStream, unicode: None,
            vertical: false, first_line_indent: false, render_order: None,
        }];
        let mut replay = vec![];
        let mut ids = super::super::paragraph_finder_inputs::RandomDebugIdSource;
        let labels = extract_masthead_labels(page, &mut replay, &mut ids).unwrap();
        let inputs = labels.iter().map(|p| (p.raw_layout_label.as_str(), p.unicode.as_deref())).collect::<Vec<_>>();
        assert_eq!(inputs, [("journal_masthead_label", Some("Contents lists available at")),
                            ("journal_masthead_title", Some(title)),
                            ("journal_masthead_label", Some("journal homepage:"))]);
        assert_eq!(text_chars(&replay).trim(), format!("ScienceDirect {url}").trim());
        let links = replay.iter().filter(|c| c.link_anchor_id().is_some()).cloned().collect::<Vec<_>>();
        assert_eq!(text_chars(&links), format!("ScienceDirect{url}"));
        assert!(labels.iter().all(|p| p.lines[0].characters().iter().all(|c| c.link_anchor_id().is_none())));
    }
}

#[cfg(test)]
mod cross_column_tests {
    use super::*;

    fn paragraph(label: &str, text: &str, bounds: BoundingBox) -> WorkingParagraph {
        WorkingParagraph {
            debug_id: "ABCDE".into(),
            layout_id: LayoutId(2),
            raw_layout_label: label.into(),
            direct_chars: Vec::new(),
            lines: vec![super::masthead_tests::row(text, "", bounds.y)],
            bounding_box: Some(bounds),
            scope: RenderScope::PageMainStream,
            unicode: None,
            vertical: false,
            first_line_indent: false,
            render_order: None,
        }
    }

    #[test]
    fn numbered_pseudocode_retains_indented_rows_and_translates_the_comment() {
        let mut p = paragraph("plain text", "", BoundingBox { x: 0., y: 0., x2: 100., y2: 100. });
        p.lines = ["2: Input: batch", "and threshold", "3: Output: scores", "4: repeat:",
                   "for i in range (1, N)", "ˆ", "R = f(x), Predict optical response", "if MSE < v:", "D = R"]
            .iter().enumerate().map(|(i, s)| super::masthead_tests::row(s, "", 95. - i as f64 * 5.)).collect();
        let mut ids = super::super::paragraph_finder_inputs::RandomDebugIdSource;
        let mut prose = p.clone();
        prose.lines.truncate(4);
        assert_eq!(split_algorithms(vec![prose], &mut ids).unwrap().len(), 1);
        let steps = split_algorithms(vec![p], &mut ids).unwrap();
        assert_eq!(steps[0].lines.len(), 2);
        assert_eq!(steps[3].raw_layout_label, "algorithm_code");
        assert_eq!(paragraph_text(&steps[4]), "ˆ R = f(x), ");
        assert_eq!(paragraph_text(&steps[5]), "Predict optical response");
        assert_eq!(steps[5].raw_layout_label, "algorithm_comment");
        assert_eq!(steps.len(), 8);
    }

    #[test]
    fn column_continuations_follow_geometry_even_when_the_right_column_was_extracted_first() {
        let mut rows = vec![
            paragraph("plain text", "the incident angle.", BoundingBox {x: 302., y: 284., x2: 536., y2: 310.}),
            paragraph("plain text", "The features include the shape and", BoundingBox {x: 302., y: 75., x2: 536., y2: 280.}),
            paragraph("title", "Introduction", BoundingBox {x: 50., y: 299., x2: 134., y2: 311.}),
            paragraph("plain text", "Our instrument is sensitive to", BoundingBox {x: 50., y: 187., x2: 284., y2: 293.}),
        ];
        mark_cross_column_continuations(&mut rows);
        assert_eq!(rows[0].raw_layout_label, "title");
        assert_eq!(rows[1].raw_layout_label, "cross_column_body:0:start");
        assert_eq!(rows[2].raw_layout_label, "cross_column_body:0:continuation");
        assert!(paragraph_text(&rows[3]).ends_with("shape and"));
    }

    #[test]
    fn normalized_metadata_between_columns_does_not_break_a_word() {
        let mut rows = vec![
            paragraph("text", "In modern opto-", BoundingBox {x: 40., y: 75., x2: 250., y2: 118.}),
            paragraph("text", "Digital Object Identiﬁer 10.1234/xyz", BoundingBox {x: 40., y: 45., x2: 235., y2: 54.}),
            paragraph("text", "electronics these results hold.", BoundingBox {x: 270., y: 230., x2: 480., y2: 280.}),
        ];
        for row in &mut rows {
            row.unicode = Some(paragraph_text(row).replace('ﬁ', "fi"));
        }
        mark_cross_column_continuations(&mut rows);
        assert_eq!(rows[0].raw_layout_label, "cross_column_body:0:start");
        assert_eq!(rows[1].raw_layout_label, "text");
        assert_eq!(rows[2].raw_layout_label, "cross_column_body:0:continuation");
    }

    #[test]
    fn an_equation_introduction_and_a_doi_are_not_column_continuations() {
        for (a,b) in [("The error is defined as:", "where w is a weight."),
                      ("Digital Object Identifier 10.1001/abc123", "dependent on the input.")] {
            let mut rows = vec![
                paragraph("text", a, BoundingBox {x: 40., y: 50., x2: 250., y2: 110.}),
                paragraph("text", b, BoundingBox {x: 270., y: 230., x2: 480., y2: 280.}),
            ];
            mark_cross_column_continuations(&mut rows);
            assert!(rows.iter().all(|p| p.raw_layout_label == "text"));
        }
    }

    #[test]
    fn marks_an_unfinished_bottom_left_fragment_and_its_top_right_continuation() {
        let left = paragraph(
            "plain text",
            "For opticalfiber design, compared with the Gaussian intensity profile at a certain",
            BoundingBox { x: 37., y: 135., x2: 288., y2: 155. },
        );
        let footnote = paragraph(
            "footnote",
            "Corresponding authors",
            BoundingBox { x: 40., y: 60., x2: 150., y2: 70. },
        );
        let right = paragraph(
            "plain text",
            "wavelength, the M-type fiber continues with a longer paragraph describing its structure and optical properties",
            BoundingBox { x: 306., y: 320., x2: 557., y2: 408. },
        );
        let mut paragraphs = vec![left, footnote, right];

        mark_cross_column_continuations(&mut paragraphs);

        assert_eq!(paragraphs[0].raw_layout_label, "cross_column_body:0:start");
        assert_eq!(paragraphs[1].raw_layout_label, "footnote");
        assert_eq!(
            paragraphs[2].raw_layout_label,
            "cross_column_body:0:continuation"
        );
        assert_eq!(
            layout_role_from_label(&paragraphs[0].raw_layout_label),
            ParagraphLayoutRole::LlmBody
        );
    }

    #[test]
    fn does_not_mark_a_sentence_ending_or_a_same_column_paragraph() {
        let first = paragraph(
            "plain text",
            "This sentence ends here.",
            BoundingBox { x: 37., y: 135., x2: 288., y2: 155. },
        );
        let right = paragraph(
            "plain text",
            "A separate paragraph begins here with enough additional text to pass the size check.",
            BoundingBox { x: 306., y: 320., x2: 557., y2: 408. },
        );
        let same_column = paragraph(
            "plain text",
            "wavelength, the M-type fiber continues with a longer paragraph describing its structure and optical properties",
            BoundingBox { x: 37., y: 320., x2: 288., y2: 408. },
        );

        assert!(!is_cross_column_continuation(&first, &right));
        assert!(!is_cross_column_continuation(
            &paragraph(
                "plain text",
                "For opticalfiber design, compared with the Gaussian intensity profile at a certain",
                BoundingBox { x: 37., y: 135., x2: 288., y2: 155. },
            ),
            &same_column
        ));
    }
}

