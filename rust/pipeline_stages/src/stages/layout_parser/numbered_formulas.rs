//! Recover short displays the detector labelled as body text. Run before
//! fallback lines are generated so they cannot act as column evidence.
use crate::translation::cross_references::parenthesized_labels;
use babeldoc_ir::{
    LayoutParserCharacter as Glyph, LayoutParserCharacterPayload,
    LayoutParserLayoutRegion as Region, SourceRenderMode, UnicodeDecodeStatus,
};
use regex::Regex;
use std::sync::LazyLock;

enum Display {
    Numbered,
    PowerLaw(String),
}

pub(super) fn recover(layouts: &mut [Region], glyphs: &[Glyph]) {
    // Only use original detector labels for context. Applying corrections in a
    // second pass keeps earlier matches from justifying unrelated later ones.
    let candidates: Vec<_> = layouts.iter().enumerate()
        .filter(|(_, r)| r.class_name() == "plain text")
        .filter_map(|(i, r)| classify(r, layouts, glyphs).map(|d| (i, d)))
        .collect();
    let mut recovered = Vec::new();
    for (i, display) in &candidates {
        if let Display::PowerLaw(key) = display {
            let body = &layouts[*i];
            let aligned = layouts.iter().any(|r| {
                r.class_name() == "isolate_formula" && aligned_neighbor(body, r)
            });
            let repeated = candidates.iter().any(|(j, other)| {
                matches!(other, Display::PowerLaw(k) if k == key) && aligned_neighbor(body, &layouts[*j])
            });
            if !aligned && !repeated { continue; }
        }
        recovered.push(*i);
    }
    for i in recovered {
        layouts[i].set_class_name("isolate_formula".into());
    }
}

fn aligned_neighbor(body: &Region, other: &Region) -> bool {
    let b = body.bounding_box();
    let a = other.bounding_box();
    let h = b.y2 - b.y;
    let gap = (a.y - b.y2).max(b.y - a.y2);
    (a.x - b.x).abs() <= 0.4 * h && gap >= 0.25 * h && gap <= 6. * h
}

fn classify(body: &Region, layouts: &[Region], glyphs: &[Glyph]) -> Option<Display> {
    let b = body.bounding_box();
    let mut matches = layouts.iter().filter(|region| {
        let c = region.bounding_box();
        let em = c.y2 - c.y;
        region.class_name() == "formula_caption" && em > 0. && c.x - b.x2 >= 0.5 * em
            && b.x2 - b.x <= 9. * em && b.y2 - b.y <= 1.5 * em
            && (b.y + b.y2 - c.y - c.y2).abs() <= 0.8 * em
    });
    let caption = matches.next();
    if matches.next().is_some() { return None; }
    let c = caption.map(Region::bounding_box).unwrap_or(b);
    let em = c.y2 - c.y;
    if em <= 0. || b.x2 - b.x > 9. * em { return None; }
    if caption.is_none() && !layouts.iter().any(|r| {
        matches!(r.class_name().as_str(), "plain text" | "isolate_formula") && aligned_neighbor(body, r)
    }) { return None; }
    // Use the nearest distinct block of body text spanning the equation, not
    // the page width. A right-column number cannot own a left-column relation.
    let column = layouts.iter().filter(|r| r.class_name() == "plain text")
        .map(Region::bounding_box)
        .filter(|a| a.y2 - a.y >= 1.5 * em && a.x <= b.x + 0.3 * em && a.x2 >= b.x2)
        .filter_map(|a| {
            let gap = (a.y - b.y2).max(b.y - a.y2);
            (gap >= 0. && gap <= 6. * em).then_some((gap, a))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, a)| a)?;
    if caption.is_some() {
        if (column.x2 - c.x2).abs() > em { return None; }
    } else if b.x - column.x < 0.75 * em || column.x2 - b.x2 < em {
        return None;
    }
    let mid = (b.y + b.y2) / 2.;
    if layouts.iter().any(|r| {
        let a = r.bounding_box();
        r.id() != body.id() && caption.is_none_or(|n| r.id() != n.id())
            && a.x < c.x2.max(column.x2) && a.x2 > column.x && a.y <= mid && mid <= a.y2
    }) { return None; }

    let mut expression = Vec::new();
    let mut number = Vec::new();
    for glyph in glyphs {
        let LayoutParserCharacterPayload::SourceGlyph { visual_bbox: ink, decode, visibility, render_mode, .. } = glyph.payload();
        let x = (ink.x + ink.x2) / 2.;
        let y = (ink.y + ink.y2) / 2.;
        if x < column.x.min(b.x) || x > c.x2.max(column.x2) || y < b.y.min(c.y) || y > b.y2.max(c.y2) {
            continue;
        }
        if visibility.clipped || visibility.ca_zero || visibility.occluded_by_bg
            || matches!(render_mode, SourceRenderMode::Invisible | SourceRenderMode::ClipOnly) { continue; }
        let UnicodeDecodeStatus::Decoded { text } = decode else { return None; };
        if text.trim().is_empty() { continue; }
        if *glyph.vertical() { return None; }
        let bounds = glyph.bounding_box();
        if caption.is_some() && x >= c.x && x <= c.x2 && y >= c.y && y <= c.y2 {
            number.push((bounds, text.as_str()));
        } else if x >= b.x && x <= b.x2 && y >= b.y && y <= b.y2 {
            expression.push((bounds, text.as_str()));
        } else {
            // More ink on the same row, including unboxed text in the gap.
            return None;
        }
    }
    expression.sort_by(|a, b| a.0.x.total_cmp(&b.0.x));
    let (base, _) = if caption.is_some() { number.first()? } else { expression.first()? };
    let size = base.y2 - base.y;
    if size <= 0. || number.iter().chain(&expression).any(|(g, _)| {
        // Subscripts and powers can be displaced. Full-size text must share
        // the baseline, including all words in the body box.
        (g.y - base.y).abs() > size * if g.y2 - g.y < size * 0.85 { 0.6 } else { 0.25 }
    }) { return None; }
    if caption.is_some() {
        number.sort_by(|a, b| a.0.x.total_cmp(&b.0.x));
        let label: String = number.iter().map(|(_, s)| *s).collect();
        if !parenthesized_labels(&label).any(|range| range == (0..label.len())) { return None; }
    } else {
        // A raised digit inside parentheses alone is not a trailing exponent.
        let (g, digit) = expression.iter().rev().find(|(_, s)| !matches!(*s, "," | "." | ";"))?;
        if !digit.chars().all(|c| c.is_ascii_digit()) || g.y - base.y < 0.2 * size
            || g.y2 - g.y >= 0.85 * size { return None; }
    }
    let mut text = String::new();
    let mut end = b.x;
    for (g, value) in expression {
        if g.x - end > 0.9 * size { return None; }
        if g.x - end > 0.18 * size && !text.is_empty() { text.push(' '); }
        text.push_str(value);
        end = g.x2;
    }
    static RELATION: LazyLock<Regex> = LazyLock::new(|| Regex::new(
        r"^([A-Za-zΑ-Ωα-ω][A-Za-zΑ-Ωα-ω0-9]{0,7}) *([=≈≃≠≤≥≡∝]) *([A-Za-zΑ-Ωα-ω0-9+−*/^(). -]{1,32})[,;]?$"
    ).unwrap());
    let parts = RELATION.captures(&text)?;
    let rhs = &parts[3];
    // A word such as “Error” can be a left-hand operand. Require stronger
    // evidence than a plain assignment in that case; never swallow prose.
    if (parts[1].chars().count() > 2 && &parts[2] == "=")
        || !rhs.chars().any(char::is_alphanumeric)
        || rhs.split(|c: char| !c.is_alphabetic()).any(|s| s.chars().count() > 1) {
        return None;
    }
    if caption.is_some() { return Some(Display::Numbered); }
    if &parts[2] != "∝" || !rhs.chars().any(char::is_alphabetic) { return None; }
    let key = text.chars().filter(|c| !c.is_ascii_digit() && !matches!(c, ' ' | '.' | ',' | ';')).collect();
    Some(Display::PowerLaw(key))
}

#[cfg(test)]
mod tests {
    use super::*;
    use babeldoc_ir::{BoundingBox, LayoutId, RenderOrder, RenderScope, SourceVisibilitySignals, StyleId};

    fn region(id: u32, label: &str, b: [f64; 4]) -> Region {
        Region::new(LayoutId(id), super::super::box_value(b), label.to_owned(), None)
    }

    fn run(text: &str, x: f64, y: f64, size: f64) -> Vec<Glyph> {
        text.chars().enumerate().map(|(i, ch)| {
            let x = x + i as f64 * 0.4 * size;
            let b = BoundingBox { x, y, x2: x + 0.4 * size, y2: y + size };
            Glyph::new(None, None, StyleId(0), b, RenderOrder::Original { order: 0, sub: 0 },
                0.4 * size, false, None, false, LayoutParserCharacterPayload::SourceGlyph {
                    cid: ch as i64, decode: UnicodeDecodeStatus::Decoded { text: ch.to_string() },
                    visual_bbox: b, scope: RenderScope::PageMainStream, render_mode: SourceRenderMode::Fill,
                    visibility: SourceVisibilitySignals { ca_zero: false, white_text: false, clipped: false, occluded_by_bg: false },
                })
        }).collect()
    }

    fn sample(text: &str, number: &str) -> (Vec<Region>, Vec<Glyph>) {
        let layouts = vec![
            region(18, "plain text", [60., 587., 120., 603.]),
            region(15, "formula_caption", [491., 588., 505., 601.]),
            region(4, "plain text", [37., 606., 506., 656.]),
        ];
        let mut glyphs = run(text, 63., 591., 10.);
        glyphs.extend(run(number, 492., 591., 10.));
        (layouts, glyphs)
    }

    #[test]
    fn relation_with_scripts_and_right_number_preserves_ownership() {
        let (mut layouts, mut glyphs) = sample("Error∝W", "(2)");
        glyphs.extend(run("1.7", 92., 595., 7.));
        glyphs.extend(run("2", 91., 588., 7.));
        glyphs.extend(run(".", 101., 591., 10.));
        let mut expected = layouts.clone();
        expected[0].set_class_name("isolate_formula".to_owned());
        recover(&mut layouts, &glyphs);
        assert_eq!(layouts, expected);
        recover(&mut layouts, &glyphs);
        assert_eq!(layouts, expected);
    }

    #[test]
    fn require_real_number_single_relation_and_single_baseline() {
        for (text, label) in [("Error∝W", ""), ("Error∝W", "[2]"), ("Error∝W", "(x)"),
            ("Error∝W", "2"), ("See Eq.", "(2)"), ("We use x=5", "(2)"),
            ("Value=10", "(2)"), ("x=see text", "(2)"), ("x=.", "(2)")] {
            let (mut layouts, glyphs) = sample(text, label);
            recover(&mut layouts, &glyphs);
            assert_eq!(layouts[0].class_name(), "plain text", "{text} {label}");
        }
        for extra in [run("a", 80., 597., 10.), run("text", 188., 591., 10.), run("In", 38., 591., 10.)] {
            let (mut layouts, mut glyphs) = sample("x=2", "(3)");
            glyphs.extend(extra);
            recover(&mut layouts, &glyphs);
            assert_eq!(layouts[0].class_name(), "plain text");
        }
    }

    #[test]
    fn reject_cross_column_competing_and_preexisting_regions() {
        let (mut layouts, glyphs) = sample("x=2", "(4)");
        let expected = layouts.clone();
        for extra in [region(1, "plain text", [37.,604.,245.,642.]),
            region(2, "formula_caption", [241.,588.,255.,601.]),
            region(3, "plain text", [171.,587.,217.,603.]),
            region(5, "isolate_formula", [61.,587.,124.,603.])] {
            layouts.push(extra);
            let before = layouts.clone();
            recover(&mut layouts, &glyphs);
            assert_eq!(layouts, before);
            layouts.pop();
        }
        layouts.pop();
        recover(&mut layouts, &glyphs);
        assert_eq!(layouts, expected[..2]);
    }

    fn unnumbered(power: bool) -> (Vec<Region>, Vec<Glyph>) {
        let layouts = vec![
            region(11, "plain text", [60., 190., 131., 205.]),
            region(8, "plain text", [60., 150., 131., 165.]),
            region(1, "plain text", [36., 54., 507., 145.]),
        ];
        let mut glyphs = Vec::new();
        for (y, exponent) in [(193., "0.49"), (153., "0.66")] {
            glyphs.extend(run("Error∝(L", 63., y, 10.));
            glyphs.extend(run("2", 95., y + 4., 7.));
            glyphs.extend(run(")", 98., y, 10.));
            glyphs.extend(run(exponent, 102., y + if power { 4. } else { 0. }, 7.));
        }
        (layouts, glyphs)
    }

    #[test]
    fn repeated_or_aligned_indented_power_laws_are_displays() {
        let (mut layouts, glyphs) = unnumbered(true);
        recover(&mut layouts, &glyphs);
        assert_eq!(layouts[0].class_name(), "isolate_formula");
        assert_eq!(layouts[1].class_name(), "isolate_formula");
        assert_eq!(layouts[2].class_name(), "plain text");
        let (mut layouts, glyphs) = unnumbered(true);
        layouts.remove(1);
        layouts.push(region(12, "isolate_formula", [60., 228., 178., 248.]));
        recover(&mut layouts, &glyphs);
        assert_eq!(layouts[0].class_name(), "isolate_formula");
    }

    #[test]
    fn unnumbered_displays_need_indentation_context_and_a_real_power() {
        let (mut layouts, glyphs) = unnumbered(false);
        let before = layouts.clone();
        recover(&mut layouts, &glyphs);
        assert_eq!(layouts, before);
        for extra in [region(12, "isolate_formula", [257., 228., 334., 248.]),
            region(8, "plain text", [60., 150., 131., 165.])] {
            let (mut layouts, mut glyphs) = unnumbered(true);
            layouts[1] = extra;
            glyphs.extend(run("see", 188., 153., 10.));
            let before = layouts.clone();
            recover(&mut layouts, &glyphs);
            assert_eq!(layouts, before);
        }
        let (mut layouts, glyphs) = unnumbered(true);
        layouts[2] = region(1, "plain text", [60., 54., 507., 145.]);
        let before = layouts.clone();
        recover(&mut layouts, &glyphs);
        assert_eq!(layouts, before);
    }
}
