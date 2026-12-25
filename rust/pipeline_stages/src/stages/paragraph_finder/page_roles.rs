use super::{WorkingParagraph, char_scope, char_visual, id, is_body_layout_label,
    typical_character_height, union_boxes};
use crate::translation::paragraph_helpers::{caption_heading, period_ends_sentence, sentence_continues};
use crate::StageError;
use crate::shared::layout_helper::CharacterLike;
use babeldoc_ir::{BoundingBox, ParagraphFinderCharacter, ParagraphFinderLayoutRegion, ParagraphFinderLine,
    RenderOrder};
use regex::Regex;
use std::sync::LazyLock;

pub(super) fn overprinted_line(line: &ParagraphFinderLine) -> bool {
    let glyphs = line.characters();
    if glyphs.len() < 12 || glyphs.len() % 2 != 0 { return false; }
    let print_offset = |a: &ParagraphFinderCharacter, b: &ParagraphFinderCharacter| {
        match (a.render_order(), b.render_order()) {
            (RenderOrder::Original { order: a, .. }, RenderOrder::Original { order: b, .. }) => b.checked_sub(*a),
            _ => None,
        }
    };
    let Some(offset) = print_offset(&glyphs[0], &glyphs[1]).filter(|v| *v > 1) else { return false; };
    let dx = glyphs[1].bounding_box().x - glyphs[0].bounding_box().x;
    glyphs.chunks_exact(2).all(|pair| {
        let [a, b] = pair else { unreachable!() };
        let (left, right) = (a.bounding_box(), b.bounding_box());
        let h = left.y2 - left.y;
        h > 0. && dx.abs() < 0.1 * h && (right.x - left.x - dx).abs() < 0.025 * h
            && (right.x2 - left.x2 - dx).abs() < 0.025 * h
            && (left.y - right.y).abs() < 0.025 * h && (left.y2 - right.y2).abs() < 0.025 * h
            && a.char_unicode_cow().is_some() && a.char_unicode_cow() == b.char_unicode_cow()
            && a.style() == b.style() && char_scope(a) == char_scope(b)
            && a.link_anchor_id() == b.link_anchor_id() && print_offset(a, b) == Some(offset)
    })
}

pub(super) fn attached_punctuation(body: &WorkingParagraph, tail: &WorkingParagraph) -> bool {
    let (Some(left), Some(right)) = (body.direct_chars.last(), tail.direct_chars.first()) else { return false; };
    if !tail.direct_chars.iter().skip(1).all(|other| same_punctuation_print(right, other)) { return false; }
    let (a, b) = (left.bounding_box(), right.bounding_box());
    let em = a.y2 - a.y;
    em > 0. && (a.y - b.y).abs() <= 0.08 * em && (b.x - a.x2).abs() <= 0.18 * em
        && left.style() == right.style() && left.link_anchor_id() == right.link_anchor_id()
        && left.formula_layout_id().is_none() && right.formula_layout_id().is_none()
        && !*left.vertical() && !*right.vertical()
        && right.char_unicode_cow().is_some_and(|s| matches!(s.as_ref(), ":" | ";" | "." | "?" | "!"))
}

pub(super) fn same_punctuation_print(a: &ParagraphFinderCharacter, b: &ParagraphFinderCharacter) -> bool {
    let (left, right) = (a.bounding_box(), b.bounding_box());
    let tolerance = 0.08 * (left.y2 - left.y);
    a.char_unicode_cow() == b.char_unicode_cow() && a.style() == b.style()
        && a.link_anchor_id() == b.link_anchor_id() && char_scope(a) == char_scope(b)
        && (left.x - right.x).abs() <= tolerance && (left.x2 - right.x2).abs() <= tolerance
        && (left.y - right.y).abs() <= tolerance && (left.y2 - right.y2).abs() <= tolerance
}

fn covered_width(a: BoundingBox, b: BoundingBox) -> f64 {
    ((a.x2.min(b.x2) - a.x.max(b.x)).max(0.)) / (a.x2 - a.x).max(f64::EPSILON)
}

pub(super) fn restore(paragraphs: &mut Vec<WorkingParagraph>, layouts: &[ParagraphFinderLayoutRegion]) -> Result<(), StageError> {
    for paragraph in paragraphs.iter_mut() {
        if !is_body_layout_label(&paragraph.raw_layout_label) || paragraph.vertical { continue; }
        let (Some(text), Some(bounds), Some(em)) = (paragraph.unicode.as_deref(), paragraph.bounding_box, typical_character_height(paragraph)) else { continue; };
        let text = text.trim_start();
        if keyword_heading(text) {
            paragraph.raw_layout_label = "keywords".into();
        } else if text.get(..5).is_some_and(|s| s.eq_ignore_ascii_case("Table")) && caption_heading(text)
            && layouts.iter().any(|region| {
                let table = *region.bounding_box();
                region.class_name() == "table" && covered_width(bounds, table) >= 0.85
                    && covered_width(table, bounds) >= 0.6
                    && (-0.1 * em..=0.8 * em).contains(&(table.y - bounds.y2))
            }) {
            paragraph.raw_layout_label = "table_caption".into();
        }
    }
    let mut index = 0;
    while index + 1 < paragraphs.len() {
        let (head, tail) = (&paragraphs[index], &paragraphs[index + 1]);
        let join = matches!(head.raw_layout_label.as_str(), "figure_caption" | "table_caption")
            && is_body_layout_label(&tail.raw_layout_label) && head.scope == tail.scope
            && !head.vertical && !tail.vertical
            && tail.lines.len() >= 2 && head.lines.len() >= 2
            && head.unicode.as_deref().zip(tail.unicode.as_deref()).is_some_and(|(left, right)| {
                !caption_heading(right) && !keyword_heading(right)
                    && (sentence_continues(left, right) || left.split_whitespace().next_back().is_some_and(|last|
                        matches!(last.to_ascii_lowercase().as_str(), "and" | "or") && right.contains(['=', '≈', '≃', '∝', '\u{f03b}'])))
            })
            && head.bounding_box.zip(tail.bounding_box).zip(typical_character_height(head).zip(typical_character_height(tail)))
                .is_some_and(|((a, b), (em, next_em))| em > 0. && (em - next_em).abs() <= 0.15 * em
                    && (a.x - b.x).abs() <= 0.35 * em && (a.x2 - b.x2).abs() <= 0.5 * em
                    && (-0.15 * em..=0.85 * em).contains(&(a.y - b.y2)));
        if join {
            let mut tail = paragraphs.remove(index + 1);
            paragraphs[index].lines.append(&mut tail.lines);
            paragraphs[index].update(true)?;
        } else { index += 1; }
    }
    Ok(())
}

fn keyword_heading(text: &str) -> bool {
    static KEYWORDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^\s*(?:key\s*words?|index\s+terms|关键词)\s*[:：—–-]").unwrap());
    KEYWORDS.is_match(text)
}

// Match the spelling seen by a reader, but split at glyph boundaries. A line
// break may separate "work" and "was" without an intervening space glyph.
fn note_text(lines: &[ParagraphFinderLine]) -> (String, Vec<usize>) {
    let mut text = String::new();
    let mut offsets = Vec::new();
    for line in lines {
        if !text.is_empty() {
            text.push(' ');
        }
        for glyph in line.characters() {
            offsets.push(text.len());
            if let Some(s) = glyph.char_unicode_cow() {
                text.push_str(&s);
            }
        }
    }
    offsets.push(text.len());
    (text, offsets)
}

// Only the explanatory phrase belongs to the translator. The funding body,
// affiliation, address, URL and contact details keep their original glyphs.
fn note_prefix(sentence: &str) -> Option<usize> {
    static PHRASE: LazyLock<Regex> = LazyLock::new(|| Regex::new(concat!(
        r"(?ix)^\s*(?:",
        r"(?:(?:this|the)\s+)?(?:work|research|study)\s+(?:was|is|has\s+been)\s+(?:supported|funded)\s+by",
        r"|(?:he|she|they)\s+(?:is|are)\s+now\s+(?:with|at)",
        r"|colou?r\s+versions?\b[^@:\r\n]*?\b(?:available|accessible)\s+(?:online\s+)?(?:at|from)",
        r")\b"
    )).unwrap());
    PHRASE.find(sentence).map(|m| m.end())
}

fn push_range(ranges: &mut Vec<(usize, usize, bool)>, start: usize, end: usize, allow: bool) {
    if start >= end { return; }
    if let Some(last) = ranges.last_mut().filter(|last| last.2 == allow && last.1 == start) {
        last.1 = end;
    } else {
        ranges.push((start, end, allow));
    }
}

/// A sentence clipped out of a note can wrap from the end of one row to
/// the beginning of the next. Its union box would include untouched ink.
/// Use the widest real span in that case, preserving every original line
/// for source replay. Full-width middle rows can still reflow together.
pub(super) fn fit_partial_rows(paragraphs: &mut [WorkingParagraph]) {
    for p in paragraphs {
        if !matches!(p.raw_layout_label.as_str(), "caption_prose" | "footnote_text") {
            continue;
        }
        let Some(first) = p.lines.first() else { continue };
        let Some(last) = p.lines.last() else { continue };
        let width = |b: &BoundingBox| b.x2 - b.x;
        let mut span = *first.bounding_box();
        if p.lines.len() == 2 {
            let other = *last.bounding_box();
            let em = (span.y2 - span.y).max(other.y2 - other.y);
            if (span.x - other.x).abs() <= em && (span.x2 - other.x2).abs() <= em {
                continue;
            }
            if width(&other) > width(&span) {
                span = other;
            }
        } else if p.lines.len() > 2 {
            let middle = p.lines[1..p.lines.len() - 1].iter()
                .map(|line| *line.bounding_box()).collect::<Vec<_>>();
            let Ok(mut area) = union_boxes(&middle) else { continue };
            let em = span.y2 - span.y;
            if span.x <= area.x + 0.4 * em {
                area.y2 = span.y2;
            }
            if last.bounding_box().x2 >= area.x2 - 0.4 * em {
                area.y = last.bounding_box().y;
            }
            span = area;
        }
        p.bounding_box = Some(span);
        p.first_line_indent = false;
    }
}

pub(super) fn separate_notes(paragraphs: Vec<WorkingParagraph>, ids: &mut dyn super::DebugIdSource) -> Result<Vec<WorkingParagraph>, StageError> {
    static ADMIN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^\s*(?:manuscript (?:received|accepted)|received\s*:|digital object identi[ﬁf]ier\b)").unwrap());
    static CONTRIBUTION: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^[\s*∗†‡]*(?:(?:these|the|both|all)\s+)?authors?\s+(?:have\s+)?contributed\s+equally\b").unwrap());
    static PANEL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?:^|\s)\([a-zA-Z]\)").unwrap());
    static CONFERENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^(?:(?:\d+(?:st|nd|rd|th)?|international|annual|ieee|acm)\s+){0,4}(?:conference|symposium|workshop)\b").unwrap());
    let mut output = Vec::with_capacity(paragraphs.len());
    for mut paragraph in paragraphs {
        let note = matches!(paragraph.raw_layout_label.as_str(), "abandon" | "footnote" | "page_footnote");
        let caption = paragraph.raw_layout_label == "figure_caption";
        if paragraph.vertical || !(note || caption) { output.push(paragraph); continue; }
        let glyphs = paragraph.lines.iter().flat_map(ParagraphFinderLine::characters).collect::<Vec<_>>();
        let (whole, offsets) = note_text(&paragraph.lines);
        let undecoded = |glyph: &ParagraphFinderCharacter| super::is_cid_character(glyph)
            || glyph.char_unicode_cow().is_some_and(|s| s.contains('\u{fffd}') || s.chars().any(|c| {
                // Let the formula reader check these two MTExtra candidates
                // against their actual font and scope before allowing dispatch.
                ('\u{e000}'..='\u{f8ff}').contains(&c) && !matches!(c, '\u{f020}' | '\u{f03b}')
            }));
        let admin = note && ADMIN.is_match(&whole);
        let contribution = note && CONTRIBUTION.is_match(&whole);
        let bad_caption = caption && glyphs.iter().any(|g| undecoded(g));
        if !(admin || contribution || bad_caption) { output.push(paragraph); continue; }
        let mut start = 0;
        let mut ranges = Vec::<(usize, usize, bool)>::new();
        for end in 1..=glyphs.len() {
            if end != glyphs.len() && (glyphs[end - 1].char_unicode_cow().as_deref() != Some(".")
                || !period_ends_sentence(&whole[..offsets[end-1]], &whole[offsets[end]..])) { continue; }
            let sentence = &whole[offsets[start]..offsets[end]];
            let readable = glyphs[start..end].iter().all(|g| !undecoded(g));
            let has_prose = |s: &str| s.split_whitespace()
                .filter(|word| word.chars().any(char::is_alphabetic)).take(5).count() >= 5;
            let prefix = if admin && readable {
                note_prefix(sentence)
            } else if bad_caption && !readable {
                // A panel series can include unencoded mathematics and inline
                // images. Leave the entire series in place, including (a).
                PANEL.find(sentence).map(|m| m.start()).filter(|&cut| has_prose(&sentence[..cut]))
            } else { None };
            if let Some(bytes) = prefix {
                let cut = offsets.partition_point(|&b| b < offsets[start] + bytes).min(end);
                let safe = glyphs[start..cut].iter().all(|g| !undecoded(g));
                push_range(&mut ranges, start, cut, safe);
                push_range(&mut ranges, cut, end, false);
            } else {
                let allow = readable && ((contribution && start == 0 && CONFERENCE.is_match(whole[offsets[end]..].trim_start()))
                    || bad_caption && start > 0 && has_prose(sentence));
                push_range(&mut ranges, start, end, allow);
            }
            start = end;
        }
        // If a putative division doesn't change the translation outcome, leave its source range untouched.
        if ranges.len() < 2 || !ranges.iter().any(|range| range.2) { output.push(paragraph); continue; }
        let source = std::mem::take(&mut paragraph.lines);
        for (part, (start, end, allow)) in ranges.into_iter().enumerate() {
            let mut item = paragraph.clone();
            if part > 0 { item.debug_id = id(ids)?; }
            item.raw_layout_label = if !allow { "source_note" } else if caption { "caption_prose" } else { "footnote_text" }.into();
            let mut offset = 0;
            for row in &source {
                let local_end = end.saturating_sub(offset).min(row.characters().len());
                let local_start = start.saturating_sub(offset);
                offset += row.characters().len();
                if local_start >= local_end { continue; }
                let chars = row.characters()[local_start..local_end].to_vec();
                let bounds = union_boxes(&chars.iter().map(char_visual).collect::<Result<Vec<_>, _>>()?)?;
                item.lines.push(ParagraphFinderLine::new(bounds, chars));
            }
            item.update(true)?;
            output.push(item);
        }
    }
    Ok(output)
}
