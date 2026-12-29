use crate::shared::layout_helper::{CharacterLike, MAX_MATH_RULE_HEIGHT};
use crate::stages::styles_and_formulas::{
    above_fraction_bar, accent_above_letter, combining_accent, fraction_range, is_tall_delimiter,
    joins_vertical_bar, radical_range,
};
use babeldoc_ir::{
    BoundingBox, FontPool, Formula, FormulaProtectionReason, ParagraphFinderIrPage, RenderScope,
    StylePool, StylesAndFormulasCharacter,
    StylesAndFormulasCharacterPayload, StylesAndFormulasCurve, StylesAndFormulasFormInstance,
    UnicodeDecodeStatus,
};

#[derive(Default)]
struct Scripts<'glyph> {
    lower: Vec<&'glyph StylesAndFormulasCharacter>,
    upper: Vec<&'glyph StylesAndFormulasCharacter>,
}

impl Scripts<'_> {
    fn append_to(&mut self, expression: &mut String, styles: &StylePool) -> Option<()> {
        let mut separator = false;
        for (prefix, glyphs) in [("_(", &mut self.lower), ("^(", &mut self.upper)] {
            if glyphs.is_empty() {
                continue;
            }
            let mut script = if expression.ends_with(['∑', '∏']) {
                glyphs.sort_by(|upper, lower| {
                    lower.bounding_box().y.total_cmp(&upper.bounding_box().y)
                });
                glyphs
                    .chunk_by_mut(|upper, lower| {
                        upper.bounding_box().y - lower.bounding_box().y
                            < 0.7 * (upper.bounding_box().y2 - upper.bounding_box().y)
                    })
                    .map(|row| {
                        row.sort_by(|left, right| {
                            left.bounding_box().x.total_cmp(&right.bounding_box().x)
                        });
                        read_row(row, styles, true)
                    })
                    .collect::<Option<Vec<_>>>()?
                    .join(",")
            } else {
                glyphs.sort_by(|left, right| {
                    left.bounding_box().x.total_cmp(&right.bounding_box().x)
                });
                read_row(glyphs, styles, true)?
            };
            glyphs.clear();
            if script.ends_with(',') {
                script.pop();
                separator = true;
            }
            if script.is_empty() {
                continue;
            }
            if matches!(script.as_str(), "°" | "◦" | "′")
                || expression.ends_with(char::is_numeric)
                    && matches!(script.as_str(), "st" | "nd" | "rd" | "th")
            {
                expression.push_str(&script);
                continue;
            }
            expression.push_str(prefix);
            expression.push_str(&script);
            expression.push(')');
        }
        if separator {
            expression.push(',');
        }
        Some(())
    }
}

fn is_large_operator(text: &str) -> bool {
    matches!(text, "∑" | "∏" | "∫" | "∮" | "∬" | "∭")
}

fn line_text(glyphs: &[&StylesAndFormulasCharacter], styles: &StylePool) -> Option<String> {
    let mut ordered = glyphs.to_vec();
    ordered.sort_by(|left, right| {
        left.bounding_box()
            .x
            .total_cmp(&right.bounding_box().x)
            .then_with(|| right.bounding_box().y.total_cmp(&left.bounding_box().y))
    });
    for start in 0..ordered.len() {
        if !matches!(
            ordered[start].char_unicode_cow().as_deref(),
            Some("a" | "m" | "l")
        ) {
            continue;
        }
        let base = ordered[start].bounding_box();
        let size = base.y2 - base.y;
        let mut stop = start;
        let mut name = String::new();
        for (position, letter) in ordered.iter().enumerate().skip(start) {
            let bounds = letter.bounding_box();
            if bounds.x > base.x + 3.5 * size {
                break;
            }
            if (bounds.y - base.y).abs() > 0.08 * size {
                continue;
            }
            name.push_str(&letter.char_unicode_cow()?);
            if matches!(name.as_str(), "argmin" | "argmax" | "min" | "max" | "lim") {
                stop = position;
                break;
            }
        }
        if stop > start {
            let mut first = start;
            while first > 0
                && ordered[first - 1].bounding_box().x >= base.x - size
                && ordered[first - 1].bounding_box().y < base.y - 0.3 * size
            {
                first -= 1;
            }
            ordered[first..=stop]
                .sort_by_key(|letter| (letter.bounding_box().y - base.y).abs() > 0.08 * size);
        }
    }
    for index in 1..ordered.len() {
        let operator = ordered[index];
        if !is_large_operator(&operator.char_unicode_cow()?) {
            continue;
        }
        let bounds = operator.char_visual_bbox()?;
        let size = styles.get(*operator.style()).font_size?;
        let mut first = index;
        while first > 0 {
            let limit = ordered[first - 1];
            let ink = limit.char_visual_bbox()?;
            let center = (limit.bounding_box().x + limit.bounding_box().x2) * 0.5;
            if ink.x < bounds.x - 1.5 * size
                || ordered[..first - 1]
                    .iter()
                    .rev()
                    .find(|glyph| {
                        glyph
                            .char_unicode_cow()
                            .as_deref()
                            .is_some_and(is_large_operator)
                    })
                    .is_some_and(|previous| {
                        center < (previous.bounding_box().x2 + operator.bounding_box().x) * 0.5
                    })
                || styles.get(*limit.style()).font_size? >= 0.92 * size
                || (ink.y < bounds.y2 && ink.y2 > bounds.y)
            {
                break;
            }
            first -= 1;
        }
        ordered[first..=index].rotate_right(1);
    }
    read_row(&ordered, styles, false)
}

fn read_accents<'glyph>(
    glyphs: &[&'glyph StylesAndFormulasCharacter],
) -> Option<Vec<Option<(&'glyph StylesAndFormulasCharacter, char)>>> {
    let mut accents = vec![None; glyphs.len()];
    for glyph in glyphs {
        let Some(mark) = combining_accent(&glyph.char_unicode_cow()?) else {
            continue;
        };
        let index = glyphs
            .iter()
            .position(|base| accent_above_letter(*glyph, *base))?;
        accents[index] = Some((*glyph, mark));
    }
    Some(accents)
}

fn negated_relation(first: char, second: char) -> Option<char> {
    match (first, second) {
        ('\u{338}', base) | (base, '\u{338}') => crate::shared::layout_helper::unicode::negated_symbol(base),
        _ => None,
    }
}

pub struct MissingRelationOverlays<'a> {
    marks: Vec<(i64, &'a RenderScope, &'a BoundingBox)>,
}

impl<'a> MissingRelationOverlays<'a> {
    fn painted_origin(glyph: &StylesAndFormulasCharacter) -> Option<(i64, &RenderScope, &BoundingBox)> {
        use babeldoc_ir::{RenderOrder, SourceRenderMode};
        let RenderOrder::Original { order, .. } = glyph.render_order() else { return None };
        let StylesAndFormulasCharacterPayload::SourceGlyph { scope, render_mode, visibility, .. } = glyph.payload()
            else { return None };
        if *glyph.vertical() || matches!(render_mode, SourceRenderMode::Invisible | SourceRenderMode::ClipOnly)
            || visibility.ca_zero || visibility.clipped || visibility.occluded_by_bg
        {
            return None;
        }
        Some((*order, scope, glyph.bounding_box()))
    }

    pub fn from_ungrouped(glyphs: &'a [StylesAndFormulasCharacter]) -> Self {
        let marks = glyphs.iter().filter_map(|glyph| match glyph.payload() {
            StylesAndFormulasCharacterPayload::SourceGlyph {
                decode: UnicodeDecodeStatus::FallbackCid { .. }, visual_bbox, ..
            } if visual_bbox.x == visual_bbox.x2 => Self::painted_origin(glyph),
            _ => None,
        }).collect();
        Self { marks }
    }

    pub fn affects(&self, glyph: &StylesAndFormulasCharacter) -> bool {
        if self.marks.is_empty() { return false; }
        let StylesAndFormulasCharacterPayload::SourceGlyph {
            decode: UnicodeDecodeStatus::Decoded { text }, ..
        } = glyph.payload() else { return false };
        let mut chars = text.chars();
        let (Some(base), None) = (chars.next(), chars.next()) else { return false };
        if crate::shared::layout_helper::unicode::negated_symbol(base).is_none() { return false; }
        let Some((order, scope, bounds)) = Self::painted_origin(glyph) else { return false };
        let tolerance = (bounds.y2 - bounds.y) * 0.05;
        self.marks.iter().any(|&(mark_order, mark_scope, mark)| {
            order.abs_diff(mark_order) == 1 && scope == mark_scope
                && (bounds.x - mark.x).abs() <= tolerance && (bounds.y - mark.y).abs() <= tolerance
        })
    }
}

fn overlaid_relation(
    previous: &StylesAndFormulasCharacter,
    glyph: &StylesAndFormulasCharacter,
    first: char,
    second: char,
) -> Option<char> {
    let relation = match (first, second) {
        ('∈', '/') | ('/', '∈') => '∉',
        _ => negated_relation(first, second)?,
    };
    let (_, previous_scope, _) = MissingRelationOverlays::painted_origin(previous)?;
    let (_, scope, _) = MissingRelationOverlays::painted_origin(glyph)?;
    if previous_scope != scope {
        return None;
    }
    let (base, slash) = if matches!(first, '/' | '\u{338}') {
        (glyph, previous)
    } else {
        (previous, glyph)
    };
    let base = base.char_visual_bbox()?;
    let slash = slash.char_visual_bbox()?;
    let center_x = (base.x + base.x2) * 0.5;
    let center_y = (base.y + base.y2) * 0.5;
    (slash.x < center_x && center_x < slash.x2 && slash.y < center_y && center_y < slash.y2)
        .then_some(relation)
}

fn read_row(
    glyphs: &[&StylesAndFormulasCharacter],
    styles: &StylePool,
    is_script: bool,
) -> Option<String> {
    let size = |glyph: &StylesAndFormulasCharacter| styles.get(*glyph.style()).font_size;
    let main_size = glyphs
        .iter()
        .copied()
        .filter(|glyph| {
            !glyph.is_synthetic_space()
                && !glyph
                    .char_unicode_cow()
                    .as_deref()
                    .is_some_and(is_large_operator)
        })
        .filter_map(size)
        .max_by(f64::total_cmp);
    let mut expression = String::new();
    let mut baseline = None;
    let mut operator_bounds: Option<BoundingBox> = None;
    let mut scripts = Scripts::default();
    let mut space = false;
    let accents = read_accents(glyphs)?;
    for (index, &glyph) in glyphs.iter().enumerate() {
        let text = glyph.char_unicode_cow()?;
        if text.trim().is_empty() {
            space = !expression.is_empty();
            continue;
        }
        if combining_accent(&text).is_some() {
            continue;
        }
        if matches!(text.as_ref(), "′" | "″" | "'") {
            // A smaller prime at the upper right of a pending subscript belongs
            // to that subscript. Its ink sits well below a prime on the base.
            if let (Some((baseline_y, _)), Some(&lower)) = (baseline, scripts.lower.last()) {
                let em = size(lower)?;
                let gap = glyph.bounding_box().x - lower.bounding_box().x2;
                if size(glyph)? < 0.92 * em
                    && lower.char_unicode_cow()?.ends_with(char::is_alphanumeric)
                    && (-0.1 * em..=0.4 * em).contains(&gap)
                    && glyph.bounding_box().y > lower.bounding_box().y
                    && glyph.bounding_box().y <= baseline_y
                    && (glyph.char_visual_bbox()?.y2 - lower.char_visual_bbox()?.y2).abs() <= 0.2 * em
                {
                    scripts.lower.push(glyph);
                    continue;
                }
            }
            if expression.ends_with('′') && text != "″" {
                expression.pop();
                expression.push('″');
            } else {
                expression.push(if text == "″" { '″' } else { '′' });
            }
            continue;
        }
        if text == "∥" && index > 0 && joins_vertical_bar(glyphs[index - 1], glyph) {
            continue;
        }
        let mut position = glyph.bounding_box().y;
        if matches!(text.as_ref(), "(" | ")" | "[" | "]" | "⟨" | "⟩" | "{" | "}") {
            let ink = glyph.char_visual_bbox()?;
            if ink.y2 - ink.y > size(glyph)? * 1.1 {
                position = (ink.y + ink.y2) * 0.5 - 0.25 * size(glyph)?;
            }
        }
        if text == "∥" {
            let mut bottom = glyph;
            for &next in &glyphs[index + 1..] {
                if !joins_vertical_bar(bottom, next) {
                    break;
                }
                bottom = next;
            }
            if bottom != glyph {
                position = (bottom.char_visual_bbox()?.y + glyph.char_visual_bbox()?.y2) * 0.5
                    - 0.25 * size(glyph)?;
            }
        }
        if let Some((base, base_size)) = baseline {
            let reduced = size(glyph)? < base_size * 0.92;
            let ink = glyph.char_visual_bbox()?;
            let limit = operator_bounds
                .is_some_and(|operator| ink.y2 <= operator.y || ink.y >= operator.y2);
            let offset = f64::abs(position - base);
            let nested = is_script
                && offset > base_size * 0.2
                && expression.ends_with(char::is_alphabetic)
                && text.starts_with(char::is_numeric);
            let nested_power = reduced
                && offset <= base_size * 0.08
                && scripts.lower.last().is_some_and(|base_index| {
                    size(glyph).unwrap() < size(base_index).unwrap() * 0.92
                        && glyph.bounding_box().x >= base_index.bounding_box().x2 - 0.1 * base_size
                });
            if !is_large_operator(&text)
                && (limit || nested || nested_power || (reduced && offset > base_size * 0.08))
            {
                let script = if nested_power || position < base {
                    &mut scripts.lower
                } else {
                    &mut scripts.upper
                };
                if let Some((mark, _)) = accents[index] {
                    script.push(mark);
                }
                script.push(glyph);
                space = false;
                continue;
            }
        }
        scripts.append_to(&mut expression, styles)?;
        if index > 0
            && (text.starts_with(char::is_alphabetic) || text == "|")
            && expression.ends_with(|symbol: char| symbol.is_alphanumeric() || symbol == ')')
            && glyph.bounding_box().x - glyphs[index - 1].bounding_box().x2 > 0.24 * size(glyph)?
        {
            space = true;
        }
        if space {
            expression.push(' ');
            space = false;
        }
        let mark = accents[index].map(|(_, mark)| mark);
        let mut symbols = text.chars();
        let first = symbols.next()?;
        let second = symbols.next();
        if mark == Some('\u{20d7}') {
            expression.push_str(&format!("vec({text})"));
        } else if let Some(second) = second
            && symbols.next().is_none()
            && let Some(relation) = negated_relation(first, second)
        {
            expression.push(relation);
        } else if second.is_none() && index > 0
            && let Some(left) = expression.chars().next_back()
            && let Some(relation) = overlaid_relation(glyphs[index - 1], glyph, left, first)
        {
            expression.pop();
            expression.push(relation);
        } else {
            expression.push_str(&text);
            expression.extend(mark);
        }
        baseline = Some(if is_large_operator(&text) {
            let ink = glyph.char_visual_bbox()?;
            operator_bounds = Some(ink);
            ((ink.y + ink.y2) * 0.5, main_size.unwrap_or(size(glyph)?))
        } else {
            operator_bounds = None;
            (position, main_size?)
        });
    }
    scripts.append_to(&mut expression, styles)?;
    Some(expression)
}

fn matrix_text(
    entries: &[StylesAndFormulasCharacter],
    styles: &StylePool,
    size: f64,
) -> Option<String> {
    let mut symbols = entries
        .iter()
        .filter(|glyph| !glyph.is_synthetic_space())
        .collect::<Vec<_>>();
    symbols.sort_by(|first, second| second.bounding_box().y.total_cmp(&first.bounding_box().y));
    let mut rows = Vec::new();
    for row in symbols
        .chunk_by_mut(|upper, lower| upper.bounding_box().y - lower.bounding_box().y < size * 0.6)
    {
        row.sort_by(|left, right| left.bounding_box().x.total_cmp(&right.bounding_box().x));
        let columns = row
            .chunk_by(|left, right| right.bounding_box().x - left.bounding_box().x2 < 0.55 * size)
            .map(|cell| line_text(cell, styles))
            .collect::<Option<Vec<_>>>()?;
        rows.push(columns.join(","));
    }
    Some(format!("[{}]", rows.join("; ")))
}

fn append_run(
    expression: &mut String,
    line: &[StylesAndFormulasCharacter],
    styles: &StylePool,
) -> Option<()> {
    if !expression.is_empty() && line.first().is_some_and(CharacterLike::is_synthetic_space) {
        expression.push(' ');
    }
    if line.iter().all(CharacterLike::is_synthetic_space) {
        return Some(());
    }
    expression.push_str(&line_text(&line.iter().collect::<Vec<_>>(), styles)?);
    if line.last()?.is_synthetic_space() {
        expression.push(' ');
    }
    Some(())
}

fn append_line(
    expression: &mut String,
    line: &[StylesAndFormulasCharacter],
    styles: &StylePool,
) -> Option<()> {
    let mut remaining = line;
    while let Some(start) = remaining
        .iter()
        .position(|glyph| is_tall_delimiter(glyph, "["))
        && let Some(end) = remaining[start..]
            .iter()
            .position(|glyph| is_tall_delimiter(glyph, "]"))
    {
        let (before, matrix) = remaining.split_at(start);
        append_run(expression, before, styles)?;
        let size = styles.get(*matrix[0].style()).font_size?;
        expression.push_str(&matrix_text(&matrix[1..end], styles, size)?);
        remaining = &matrix[end + 1..];
    }
    append_run(expression, remaining, styles)
}

fn is_mt_extra(page: &ParagraphFinderIrPage, fonts: &FontPool, scope: &RenderScope, key: &str) -> bool {
    let local = match scope {
        RenderScope::PageMainStream => &[][..],
        RenderScope::FormXobject { xobj_id } => {
            let Some(form) = page.xobjects().iter().find(|form| form.xobj_id() == xobj_id) else {
                return false;
            };
            form.fonts().as_slice()
        }
    };
    // Form resources shadow matching page keys. Never infer the font from a key
    // such as C2_0, which can refer to unrelated faces in different scopes.
    for &id in local.iter().chain(page.fonts()) {
        let Some(font) = fonts.try_get(id) else { return false };
        if font.source_key == key {
            return font.name == "MTExtra" || font.name.strip_suffix("+MTExtra").is_some_and(|tag| {
                tag.len() == 6 && tag.bytes().all(|b| b.is_ascii_uppercase())
            });
        }
    }
    false
}

/// Read legacy symbol codes only when the glyph's own font identifies their
/// encoding. The original character pool, CID and PDF replay remain untouched.
pub(crate) fn read_expression_with_fonts(
    characters: &[StylesAndFormulasCharacter],
    curves: &[StylesAndFormulasCurve],
    forms: &[StylesAndFormulasFormInstance],
    page: &ParagraphFinderIrPage,
    fonts: &FontPool,
) -> Option<String> {
    let mut readable = std::borrow::Cow::Borrowed(characters);
    for (index, glyph) in characters.iter().enumerate() {
        let StylesAndFormulasCharacterPayload::SourceGlyph {
            decode: UnicodeDecodeStatus::Decoded { text }, scope, ..
        } = glyph.payload() else { continue };
        let value = match text.as_str() {
            "\u{f020}" => " ",
            "\u{f03b}" => "≃", // MT Extra has a tilde above a single straight bar.
            _ => continue,
        };
        let key = page.styles().get(*glyph.style()).font_key.as_deref()?;
        if !is_mt_extra(page, fonts, scope, key) {
            return None;
        }
        let mut payload = glyph.payload().clone();
        let StylesAndFormulasCharacterPayload::SourceGlyph { decode, .. } = &mut payload else { unreachable!() };
        *decode = UnicodeDecodeStatus::Decoded { text: value.into() };
        readable.to_mut()[index] = StylesAndFormulasCharacter::new(
            *glyph.link_anchor_id(), *glyph.horizontal_aspect(), *glyph.style(), *glyph.bounding_box(),
            glyph.render_order().clone(), *glyph.advance(), *glyph.vertical(), *glyph.scale(),
            *glyph.is_debug_overlay(), *glyph.formula_layout_id(), payload,
        );
    }
    read_expression(&readable, curves, forms, page.styles())
}

pub fn read_expression(
    characters: &[StylesAndFormulasCharacter],
    curves: &[StylesAndFormulasCurve],
    forms: &[StylesAndFormulasFormInstance],
    styles: &StylePool,
) -> Option<String> {
    let bars = math_rules(curves, forms).collect::<Vec<_>>();
    read_region(characters, &bars, styles)
}

pub(super) fn math_rules<'page>(
    curves: &'page [StylesAndFormulasCurve],
    forms: &'page [StylesAndFormulasFormInstance],
) -> impl Iterator<Item = BoundingBox> + 'page {
    curves
        .iter()
        .map(|curve| *curve.bounding_box())
        .chain(forms.iter().map(|form| *form.bounding_box()))
}

fn read_region(
    characters: &[StylesAndFormulasCharacter],
    bars: &[BoundingBox],
    styles: &StylePool,
) -> Option<String> {
    for glyph in characters {
        if let StylesAndFormulasCharacterPayload::SourceGlyph { decode, .. } = glyph.payload() {
            let UnicodeDecodeStatus::Decoded { text } = decode else {
                return None;
            };
            if text
                .chars()
                .any(|symbol| matches!(symbol, '\u{fffd}' | '\u{e000}'..='\u{f8ff}'))
            {
                return None;
            }
        }
    }
    let mut ordered;
    let characters = if !bars.is_empty()
        && characters
            .windows(2)
            .any(|pair| pair[0].bounding_box().x > pair[1].bounding_box().x)
    {
        ordered = characters.to_vec();
        ordered.sort_by(|left, right| left.bounding_box().x.total_cmp(&right.bounding_box().x));
        ordered.as_slice()
    } else {
        characters
    };
    let mut regions = bars
        .iter()
        .filter_map(|bar| {
            if let Some(range) = radical_range(characters, bar) {
                let radical = &characters[range.start];
                let ink = radical.char_visual_bbox()?;
                let mut first = range.start;
                while first > 0 {
                    let degree = &characters[first - 1];
                    let bounds = degree.char_visual_bbox()?;
                    if bounds.y < (ink.y + ink.y2) * 0.5
                        || bounds.x2 < ink.x - 0.3 * (ink.y2 - ink.y)
                        || styles.get(*degree.style()).font_size?
                            >= styles.get(*radical.style()).font_size?
                    {
                        break;
                    }
                    first -= 1;
                }
                return Some((first..range.end, bar, Some(range.start)));
            }
            fraction_range(characters, bar).map(|range| (range, bar, None))
        })
        .collect::<Vec<_>>();
    regions.sort_by_key(|(range, _, _)| (range.start, std::cmp::Reverse(range.end)));
    let mut expression = String::new();
    let mut cursor = 0;
    for (range, bar, radical) in regions {
        if range.start < cursor {
            continue;
        }
        append_line(&mut expression, &characters[cursor..range.start], styles)?;
        cursor = range.end;
        let inner = bars
            .iter()
            .copied()
            .filter(|line| line != bar && line.x >= bar.x - 0.5 && line.x2 <= bar.x2 + 0.5)
            .collect::<Vec<_>>();
        if let Some(root) = radical {
            let radicand = read_region(&characters[root + 1..range.end], &inner, styles)?;
            if range.start == root {
                expression.push_str(&format!("sqrt({radicand})"));
            } else {
                let degree = read_region(&characters[range.start..root], &[], styles)?;
                expression.push_str(&format!("root({degree},{radicand})"));
            }
            continue;
        }
        let (numerator, denominator): (Vec<_>, Vec<_>) = characters[range]
            .iter()
            .filter(|glyph| !glyph.is_synthetic_space())
            .cloned()
            .partition(|glyph| above_fraction_bar(glyph, bar));
        let top = read_region(&numerator, &inner, styles)?;
        let bottom = read_region(&denominator, &inner, styles)?;
        expression.push_str(&format!("({top})/({bottom})"));
    }
    append_line(&mut expression, &characters[cursor..], styles)?;
    (!expression.trim().is_empty()).then(|| expression.trim().to_owned())
}

fn assembled_symbol(
    template: &StylesAndFormulasCharacter,
    text: &str,
    ink: BoundingBox,
    baseline: f64,
) -> StylesAndFormulasCharacter {
    let mut payload = template.payload().clone();
    let StylesAndFormulasCharacterPayload::SourceGlyph {
        decode,
        visual_bbox,
        ..
    } = &mut payload
    else {
        unreachable!()
    };
    *decode = UnicodeDecodeStatus::Decoded { text: text.into() };
    *visual_bbox = ink;
    let height = template.bounding_box().y2 - template.bounding_box().y;
    let bounds = BoundingBox {
        y: baseline,
        y2: baseline + height,
        ..ink
    };
    StylesAndFormulasCharacter::new(
        None,
        None,
        *template.style(),
        bounds,
        template.render_order().clone(),
        ink.x2 - ink.x,
        false,
        None,
        false,
        None,
        payload,
    )
}

fn assemble_delimiters(
    glyphs: &mut Vec<StylesAndFormulasCharacter>,
    styles: &StylePool,
    extensions: &[&str],
) -> Option<()> {
    glyphs.sort_by(|left, right| {
        left.bounding_box()
            .x
            .total_cmp(&right.bounding_box().x)
            .then_with(|| right.bounding_box().y.total_cmp(&left.bounding_box().y))
    });
    let mut index = 0;
    while index < glyphs.len() {
        let top = &glyphs[index];
        let style = styles.get(*top.style());
        let extension = style
            .font_key
            .as_deref()
            .is_some_and(|key| extensions.contains(&key));
        let (symbol, middle, bottom) = match top.char_unicode_cow()?.as_ref() {
            "\u{f8eb}" => ("(", "\u{f8ec}", "\u{f8ed}"),
            "\u{f8f6}" => (")", "\u{f8f7}", "\u{f8f8}"),
            "\u{f8ee}" => ("[", "\u{f8ef}", "\u{f8f0}"),
            "\u{f8f9}" => ("]", "\u{f8fa}", "\u{f8fb}"),
            "v" if extension => ("√", "u", "t"),
            "p" | "q" | "r" | "s" if extension => ("√", "", ""),
            "u" | "t" if extension => return None,
            _ => {
                index += 1;
                continue;
            }
        };
        let mut ink = top.char_visual_bbox()?;
        let size = style.font_size?;
        let mut end = index;
        if !bottom.is_empty() {
            loop {
                end += 1;
                let next = glyphs.get(end)?;
                let slice = next.char_visual_bbox()?;
                if (top.bounding_box().x - next.bounding_box().x).abs() > 0.05 * size
                    || (ink.y - slice.y2).abs() > 0.25 * size
                {
                    return None;
                }
                ink.y = ink.y.min(slice.y);
                ink.x = ink.x.min(slice.x);
                ink.x2 = ink.x2.max(slice.x2);
                let text = next.char_unicode_cow()?;
                if text == bottom {
                    break;
                }
                if text != middle {
                    return None;
                }
            }
        }
        if ink.y2 - ink.y < size {
            return None;
        }
        let assembled = assembled_symbol(top, symbol, ink, (ink.y + ink.y2) * 0.5 - 0.25 * size);
        glyphs.splice(index..=end, [assembled]);
        index += 1;
    }
    Some(())
}

fn insert_vertical_bars(glyphs: &mut Vec<StylesAndFormulasCharacter>, rules: &[BoundingBox]) {
    let mut vertical = rules
        .iter()
        .filter(|rule| rule.x2 - rule.x <= MAX_MATH_RULE_HEIGHT && rule.y2 - rule.y > 1.)
        .collect::<Vec<_>>();
    vertical.sort_by(|left, right| {
        left.y
            .total_cmp(&right.y)
            .then_with(|| left.x.total_cmp(&right.x))
    });
    for pair in vertical.chunks_exact(2) {
        let (left, right) = (pair[0], pair[1]);
        if (left.y - right.y).abs() > MAX_MATH_RULE_HEIGHT
            || (left.y2 - right.y2).abs() > MAX_MATH_RULE_HEIGHT
        {
            continue;
        }
        let center = (left.y + left.y2) * 0.5;
        let Some(base) = glyphs.iter().find(|glyph| {
            let bounds = glyph.bounding_box();
            let height = bounds.y2 - bounds.y;
            bounds.x >= left.x
                && bounds.x2 <= right.x2
                && (center - bounds.y - 0.25 * height).abs() < 0.3 * height
        }) else {
            continue;
        };
        let baseline = base.bounding_box().y;
        let bars = [left, right].map(|bar| assembled_symbol(base, "|", *bar, baseline));
        glyphs.extend(bars);
    }
}

fn display_baselines(
    glyphs: &[StylesAndFormulasCharacter],
    bars: &[BoundingBox],
    styles: &StylePool,
    brace: Option<f64>,
    size: f64,
) -> Vec<f64> {
    let fractions = bars
        .iter()
        .filter(|bar| radical_range(glyphs, bar).is_none())
        .collect::<Vec<_>>();
    let mut baselines = Vec::new();
    let mut in_matrix = false;
    for glyph in glyphs {
        let bounds = glyph.bounding_box();
        if is_tall_delimiter(glyph, "[") {
            in_matrix = true;
        }
        if is_tall_delimiter(glyph, "]") {
            in_matrix = false;
            continue;
        }
        if in_matrix
            || brace.is_some_and(|left| bounds.x <= left)
            || styles
                .get(*glyph.style())
                .font_size
                .is_some_and(|font| font < 0.85 * size)
        {
            continue;
        }
        let Some(text) = glyph.char_unicode_cow() else {
            continue;
        };
        if !text.starts_with(char::is_alphanumeric)
            && !matches!(
                text.as_ref(),
                "=" | "≤" | "≥" | "≈" | "≡" | "→" | "<" | ">" | "+" | "−" | "-"
            )
            || combining_accent(&text).is_some()
        {
            continue;
        }
        let center = (bounds.x + bounds.x2) * 0.5;
        let belongs_to_fraction = fractions.iter().any(|bar| {
            (bar.x..=bar.x2).contains(&center) && (bar.y - bounds.y).abs() < 1.65 * size
        });
        if !belongs_to_fraction {
            baselines.push(bounds.y);
        }
    }
    for bar in &fractions {
        if !fractions.iter().any(|outer| {
            outer.x <= bar.x
                && outer.x2 >= bar.x2
                && (outer.y - bar.y).abs() < size
                && (outer.x2 - outer.x) > (bar.x2 - bar.x)
        }) {
            baselines.push((bar.y + bar.y2) * 0.5 - 0.25 * size);
        }
    }
    baselines.sort_by(|higher, lower| lower.total_cmp(higher));
    baselines.dedup_by(|lower, higher| (*higher - *lower).abs() < size * 0.8);
    baselines
}

pub(super) fn read_display_lines(
    mut glyphs: Vec<StylesAndFormulasCharacter>,
    rules: &[BoundingBox],
    styles: &StylePool,
    extensions: &[&str],
) -> Option<Vec<String>> {
    assemble_delimiters(&mut glyphs, styles, extensions)?;
    insert_vertical_bars(&mut glyphs, rules);
    glyphs.sort_by(|left, right| left.bounding_box().x.total_cmp(&right.bounding_box().x));
    let bars = rules
        .iter()
        .copied()
        .filter(|rule| rule.y2 - rule.y <= MAX_MATH_RULE_HEIGHT && rule.x2 - rule.x > 1.)
        .collect::<Vec<_>>();
    let size = glyphs
        .iter()
        .filter_map(|glyph| styles.get(*glyph.style()).font_size)
        .max_by(f64::total_cmp)?;
    let brace = glyphs
        .iter()
        .find(|glyph| {
            is_tall_delimiter(*glyph, "{")
                || matches!(glyph.char_unicode_cow().as_deref(), Some("\u{f8f1}" | "⎧"))
        })
        .map(|glyph| glyph.bounding_box().x);
    let baselines = display_baselines(&glyphs, &bars, styles, brace, size);
    let row_count = baselines.len().max(1);
    let nearest_row = |position: f64| {
        if row_count == 1 {
            return 0;
        }
        let distance = |baseline: f64| (baseline - position).abs();
        baselines
            .iter()
            .enumerate()
            .min_by(|(_, first), (_, second)| distance(**first).total_cmp(&distance(**second)))
            .unwrap()
            .0
    };
    let mut rows = vec![Vec::new(); row_count];
    let mut row_bars = vec![Vec::new(); row_count];
    let mut prefix = Vec::new();
    for bar in bars {
        row_bars[nearest_row(bar.y - 0.25 * size)].push(bar);
    }
    for glyph in glyphs {
        if brace.is_some_and(|left| glyph.bounding_box().x < left) {
            prefix.push(glyph);
            continue;
        }
        if is_tall_delimiter(&glyph, "{")
            || matches!(
                glyph.char_unicode_cow().as_deref(),
                Some("\u{f8f1}" | "\u{f8f2}" | "\u{f8f3}" | "\u{f8f4}" | "⎧" | "⎨" | "⎩" | "⎪")
            )
        {
            continue;
        }
        let ink = glyph.char_visual_bbox()?;
        let position = (ink.y + ink.y2) * 0.5 - 0.25 * size;
        rows[nearest_row(position)].push(glyph);
    }
    let mut lines = Vec::new();
    for (row, rules) in rows.iter().zip(&row_bars) {
        let line = read_region(row, rules, styles)?;
        if line.contains('√') {
            return None;
        }
        if rules.iter().any(|bar| {
            radical_range(row, bar).is_none()
                && fraction_range(row, bar).is_none()
                && !rules.iter().any(|outer| {
                    outer.x <= bar.x
                        && outer.x2 >= bar.x2
                        && outer != bar
                        && fraction_range(row, outer).is_some()
                })
        }) {
            return None;
        }
        lines.push(line);
    }
    if lines
        .last()?
        .ends_with(['+', '−', '=', '≤', '≥', '≈', '≡', '→', '<', '>'])
    {
        return None;
    }
    if !prefix.is_empty() {
        lines[0].insert_str(0, &format!("{}{{", read_region(&prefix, &[], styles)?));
        lines.last_mut()?.push('}');
    }
    Some(lines)
}
// Compact only numeric subscripts inferred from the glyph geometry. Literal
// underscores and the internal grammar used to resolve definitions stay intact.
fn inline_expression(expression: &str, source: &str) -> String {
    if !expression.contains("_(") || source.contains('_') {
        return expression.to_owned();
    }
    static INDEX: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"([\p{L}\p{M}′″])_\(([0-9]+)\)").unwrap()
    });
    INDEX.replace_all(expression, |caps: &regex::Captures<'_>| {
        let mut value = caps[1].to_owned();
        value.extend(caps[2].bytes().map(|digit| {
            char::from_u32(0x2080 + u32::from(digit - b'0')).unwrap()
        }));
        value
    }).into_owned()
}

pub fn inline_value(formula: &Formula, source: &str) -> String {
    if formula.characters.is_empty() && (!formula.forms.is_empty() || !formula.curves.is_empty()) {
        return "formula image".into();
    }
    if formula.protection_reasons.iter().any(|reason| matches!(reason,
        FormulaProtectionReason::SpacedDecimal | FormulaProtectionReason::LinkedCitation
            | FormulaProtectionReason::ListMarker)) {
        return source.trim().to_owned();
    }
    match &formula.expression {
        Some(expression) => inline_expression(expression, source),
        None => source.trim().to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use babeldoc_ir::{
        BoundingBox, CharacterStyle, GraphicStateId, RenderOrder, RenderScope, SourceRenderMode,
        SourceVisibilitySignals, StylesAndFormulasCharacterPayload, UnicodeDecodeStatus,
    };

    fn prepare_symbols(
        symbols: &[(&str, f64, f64, f64, f64, f64)],
    ) -> (Vec<StylesAndFormulasCharacter>, StylePool) {
        let mut styles = StylePool::new();
        let characters = symbols
            .iter()
            .enumerate()
            .map(|(order, &(text, x, y, size, bottom, top))| {
                let style = styles.push(CharacterStyle {
                    graphic_state: GraphicStateId(0),
                    font_key: None,
                    font_size: Some(size),
                });
                let bounds = BoundingBox {
                    x,
                    y,
                    x2: x + 4.,
                    y2: y + size,
                };
                StylesAndFormulasCharacter::new(
                    None,
                    None,
                    style,
                    bounds,
                    RenderOrder::Original {
                        order: order as i64,
                        sub: 0,
                    },
                    4.,
                    false,
                    None,
                    false,
                    None,
                    if text == " " {
                        StylesAndFormulasCharacterPayload::SyntheticSpace {
                            visual_bbox: bounds,
                        }
                    } else {
                        StylesAndFormulasCharacterPayload::SourceGlyph {
                            cid: order as i64,
                            decode: UnicodeDecodeStatus::Decoded { text: text.into() },
                            visual_bbox: BoundingBox {
                                y: bottom,
                                y2: top,
                                ..bounds
                            },
                            scope: RenderScope::PageMainStream,
                            render_mode: SourceRenderMode::Fill,
                            visibility: SourceVisibilitySignals::default(),
                        }
                    },
                )
            })
            .collect::<Vec<_>>();
        (characters, styles)
    }

    fn read_expression(symbols: &[(&str, f64, f64, f64, f64, f64)]) -> String {
        let (characters, styles) = prepare_symbols(symbols);
        read_region(&characters, &[], &styles).unwrap()
    }

    fn legacy_math_input(
        font_name: &str, local_font: Option<&str>, scope: RenderScope, text: &str,
    ) -> (Vec<StylesAndFormulasCharacter>, ParagraphFinderIrPage, FontPool) {
        use babeldoc_ir::{FontId, FontResource, FontStyleFlags, PageNumber, PageObjectId,
            PageOcrSignals, ParagraphFinderFormXobject, XobjId, XrefId};
        let mut fonts = FontPool::new();
        let mut add_font = |name: &str, key: &str| {
            fonts.push(FontResource {
                id: FontId(fonts.len()), source_key: key.into(), name: name.into(),
                encoding_length: 2, font_subtype: None, type3_em_height: None, xref_id: None,
                inferred_equals: None,
                style_flags: FontStyleFlags { bold: None, italic: None, monospace: None, serif: None },
            })
        };
        let page_fonts = vec![add_font("TimesNewRoman", "body"), add_font(font_name, "math")];
        let form_fonts = local_font.map(|name| add_font(name, "math")).into_iter().collect();
        let form = ParagraphFinderFormXobject::new(XobjId(7), XrefId(9), None, form_fonts, None);
        let mut styles = StylePool::new();
        let mut characters = Vec::new();
        for (index, ch) in text.chars().enumerate() {
            let style = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_size: Some(8.),
                font_key: Some(if ch.is_ascii() { "body" } else { "math" }.into()),
            });
            let x = 4. * index as f64;
            let bounds = BoundingBox { x, y: 10., x2: x + 4., y2: 18. };
            characters.push(StylesAndFormulasCharacter::new(
                None, None, style, bounds, RenderOrder::Original { order: index as i64, sub: 0 },
                4., false, None, false, None, StylesAndFormulasCharacterPayload::SourceGlyph {
                    cid: index as i64, decode: UnicodeDecodeStatus::Decoded { text: ch.to_string() },
                    visual_bbox: bounds, scope: scope.clone(), render_mode: SourceRenderMode::Fill,
                    visibility: SourceVisibilitySignals::default(),
                },
            ));
        }
        let page = ParagraphFinderIrPage::new(
            PageNumber(0), PageObjectId(1), BoundingBox { x: 0., y: 0., x2: 100., y2: 100. },
            PageOcrSignals::default(), vec![], vec![form], page_fonts, styles, vec![], vec![],
            vec![], vec![], vec![], vec![], vec![],
        );
        (characters, page, fonts)
    }

    #[test]
    fn mt_extra_is_readable_in_the_actual_inline_marker_without_changing_source_glyphs() {
        use crate::translation::ordinary::{ParagraphPart, paragraph_parts};
        use babeldoc_ir::{DebugId, FormulaPool, LayoutId, ParagraphId, ParagraphLayoutRole,
            ParagraphOcrState, ParagraphOrigin, StylesAndFormulasParagraph, StylesAndFormulasParagraphContent};
        let source = "d/D\u{f020}\u{f03b} 0.68";
        let (characters, page, fonts) = legacy_math_input("ABCDEF+MTExtra", None, RenderScope::PageMainStream, source);
        let original = characters.clone();
        assert_eq!(super::read_expression(&characters, &[], &[], page.styles()), None);
        let expression = read_expression_with_fonts(&characters, &[], &[], &page, &fonts);
        assert_eq!(expression.as_deref(), Some("d/D ≃ 0.68"));
        assert_eq!(characters, original);
        let mut formulas = FormulaPool::new();
        let id = formulas.push(Formula {
            expression, continues_previous: false, bounding_box: *page.cropbox(), characters,
            curves: vec![], forms: vec![], x_offset: 0., y_offset: 0., x_advance: 40.,
            protection_reasons: vec![FormulaProtectionReason::FormulaFont],
        });
        let paragraph = StylesAndFormulasParagraph::new(
            vec![], ParagraphId(0), ParagraphOrigin::DocumentText {
                debug_id: DebugId("test".into()), layout_id: LayoutId(1),
                layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "text".into(),
            }, Some(*page.cropbox()), None, vec![StylesAndFormulasParagraphContent::Formula { id }],
            RenderScope::PageMainStream, Some(source.into()), false, false, None,
            ParagraphOcrState::VisibleVector, None, None,
        );
        let (parts, _) = paragraph_parts(&paragraph, &formulas, 0);
        let [ParagraphPart::Protected(marker)] = parts.as_slice() else { panic!() };
        assert_eq!(marker.inline_value().as_deref(), Some("d/D ≃ 0.68"));
        assert!(marker.has_readable_value());
        assert_eq!(marker.source_chars, source);
        assert_eq!(formulas.get(id).characters, original);
    }

    #[test]
    fn mt_extra_requires_both_a_known_code_and_the_effective_font_in_the_glyph_scope() {
        use babeldoc_ir::XobjId;
        let form = RenderScope::FormXobject { xobj_id: XobjId(7) };
        let read = |name, local, scope, text| {
            let (characters, page, fonts) = legacy_math_input(name, local, scope, text);
            read_expression_with_fonts(&characters, &[], &[], &page, &fonts)
        };
        let text = "x\u{f03b}y";
        for name in ["Other", "FakeMTExtra", "MTExtraBold", "Wrong+MTExtra", "ABCDEF+NotMTExtra"] {
            assert_eq!(read(name, None, RenderScope::PageMainStream, text), None, "{name}");
        }
        assert_eq!(read("MTExtra", Some("Symbol"), form.clone(), text), None);
        assert_eq!(read("Symbol", Some("MTExtra"), form.clone(), text).as_deref(), Some("x≃y"));
        assert_eq!(read("MTExtra", None, form, text).as_deref(), Some("x≃y"));
        assert_eq!(read("MTExtra", None, RenderScope::FormXobject { xobj_id: XobjId(99) }, text), None);
        assert_eq!(read("MTExtra", None, RenderScope::PageMainStream, "x\u{f020}\u{f03c}y"), None);
        assert_eq!(read("Symbol", None, RenderScope::PageMainStream, "x\u{f020}y"), None);
    }

    #[test]
    fn inline_indices_follow_the_lowered_glyphs_without_changing_math_context() {
        let (characters, styles) = prepare_symbols(&[
            ("R", 0., 10., 11., 10., 18.),
            ("I", 4., 10., 11., 10., 18.),
            ("1", 8., 8., 6.41, 8., 12.),
        ]);
        let mut formula = Formula {
            expression: read_region(&characters, &[], &styles),
            continues_previous: false,
            bounding_box: BoundingBox { x: 0., y: 8., x2: 12., y2: 21. },
            characters,
            curves: vec![],
            forms: vec![],
            x_offset: 0.,
            y_offset: 0.,
            x_advance: 12.,
            protection_reasons: vec![],
        };
        assert_eq!(inline_value(&formula, "RI1"), "RI₁");
        assert_eq!(formula.expression.as_deref(), Some("RI_(1)"));
        formula.expression = None;
        assert_eq!(inline_value(&formula, " {RI_(1), f(2)} "), "{RI_(1), f(2)}");
    }

    #[test]
    fn only_generated_decimal_indices_are_compacted() {
        for (expression, source, expected) in [
            ("LP_(01)", "LP01", "LP₀₁"),
            ("I_(0)(x,y)", "I0(x,y)", "I₀(x,y)"),
            ("[∆λ_(1), ∆λ_(2), ∆λ_(3)]^(T)", "[∆λ1, ∆λ2, ∆λ3]T", "[∆λ₁, ∆λ₂, ∆λ₃]^(T)"),
            ("{x′_(0), x_(i)}", "{x′0, xi}", "{x′₀, x_(i)}"),
            ("RI_(1)", "RI_(1)", "RI_(1)"),
            ("RI(1) + a_((2))", "RI(1) + a(2)", "RI(1) + a_((2))"),
            ("x_(i+1)^(2) + ∫_(0)^(∞)", "xi+12 + ∫0∞", "x_(i+1)^(2) + ∫_(0)^(∞)"),
        ] {
            assert_eq!(inline_expression(expression, source), expected);
        }
    }

    #[test]
    fn set_delimiters_keep_their_source_width() {
        assert_layout(&[("{x : x>0}", 0., 10., 10.)], &[], "{x : x>0}");
        assert_layout(&[("｛x｝", 0., 10., 10.)], &[], "｛x｝");
    }

    fn assert_layout(runs: &[(&str, f64, f64, f64)], bars: &[(f64, f64, f64)], expected: &str) {
        let mut symbols = Vec::new();
        for &(run, left, baseline, size) in runs {
            for (column, (start, symbol)) in run.char_indices().enumerate() {
                let text = &run[start..start + symbol.len_utf8()];
                symbols.push((
                    text,
                    left + 4. * column as f64,
                    baseline,
                    size,
                    baseline,
                    baseline + size * 0.7,
                ));
            }
        }
        let bars = bars
            .iter()
            .map(|&(left, right, axis)| BoundingBox {
                x: left,
                x2: right,
                y: axis,
                y2: axis,
            })
            .collect::<Vec<_>>();
        for reverse in [false, true] {
            if reverse {
                symbols.reverse();
            }
            let (characters, styles) = prepare_symbols(&symbols);
            assert_eq!(
                read_region(&characters, &bars, &styles).as_deref(),
                Some(expected)
            );
        }
    }

    #[test]
    fn raised_index_uses_the_math_axis_of_an_extended_closing_delimiter() {
        let symbols = [
            ("[", 0., 8., 10., -3.5, 8.5), ("p", 4., 0., 10., 0., 6.),
            ("]", 8., 8., 10., -3.5, 8.5), ("H", 12., 6., 7., 6., 11.),
        ];
        assert_eq!(read_expression(&symbols), "[p]^(H)");
    }

    #[test]
    fn nested_functions_keep_arguments_and_radical_scope() {
        assert_layout(
            &[
                ("f", 0., 10., 10.),
                ("θ", 4., 7., 7.),
                ("i", 8., 5., 5.),
                ("(x", 12., 10., 10.),
                ("j", 20., 7., 7.),
                (",y", 24., 10., 10.),
                ("k", 32., 7., 7.),
                (")=g", 36., 10., 10.),
                ("ϕ", 48., 7., 7.),
                ("(h(x", 52., 10., 10.),
                ("j", 68., 7., 7.),
                ("),", 72., 10., 10.),
                ("√", 80., 6., 20.),
                ("y", 84., 10., 10.),
                ("k", 88., 7., 7.),
                ("2", 88., 14., 7.),
                ("+ε)", 92., 10., 10.),
            ],
            &[(84., 100., 20.)],
            "f_(θ_(i))(x_(j),y_(k))=g_(ϕ)(h(x_(j)),sqrt(y_(k)^(2)+ε))",
        );
    }

    #[test]
    fn integral_limits_and_powers_stay_in_their_own_fraction_rows() {
        assert_layout(
            &[
                ("I(α,β)=", 0., 10., 10.),
                ("∫", 28., 6., 16.),
                ("0", 32., 0., 7.),
                ("∞", 32., 19., 7.),
                ("x", 36., 14., 9.),
                ("α", 40., 17., 6.),
                ("e", 44., 14., 9.),
                ("−βx", 48., 17., 6.),
                ("1+x", 40., 2., 9.),
                ("2", 52., 5., 6.),
                ("dx", 60., 10., 10.),
            ],
            &[(36., 60., 12.)],
            "I(α,β)=∫_(0)^(∞)(x^(α)e^(−βx))/(1+x^(2))dx",
        );
    }

    #[test]
    fn optimization_keeps_the_domain_sum_and_norm_powers() {
        assert_layout(
            &[
                ("ˆ", 0., 17., 5.),
                ("θ=argmin", 0., 10., 10.),
                ("θ∈ℝ", 32., 4., 7.),
                ("d", 44., 7., 5.),
                ("[", 48., 10., 10.),
                ("1", 52., 14., 8.),
                ("N", 52., 3., 8.),
                ("∑", 59., 7., 14.),
                ("N", 60., 20., 7.),
                ("i=1", 56., 0., 7.),
                ("∥y", 68., 10., 10.),
                ("i", 76., 7., 7.),
                ("−f", 80., 10., 10.),
                ("θ", 88., 7., 7.),
                ("(x", 92., 10., 10.),
                ("i", 100., 7., 7.),
                (")∥", 104., 10., 10.),
                ("2", 112., 7., 7.),
                ("2", 112., 14., 7.),
                ("+λ∥θ∥", 116., 10., 10.),
                ("1", 136., 7., 7.),
                ("]", 140., 10., 10.),
            ],
            &[(52., 56., 12.)],
            "θ̂=argmin_(θ∈ℝ^(d))[(1)/(N)∑_(i=1)^(N)∥y_(i)−f_(θ)(x_(i))∥_(2)^(2)+λ∥θ∥_(1)]",
        );
    }

    #[test]
    fn partial_derivatives_keep_multi_letter_indices_and_layer_numbers() {
        assert_layout(
            &[
                ("∂𝓛", 6., 14., 9.),
                ("∂w", 0., 2., 9.),
                ("ij", 8., 0., 6.),
                ("(l)", 8., 5., 6.),
                ("=", 20., 10., 10.),
                ("1", 24., 14., 9.),
                ("N", 24., 2., 9.),
                ("∑", 32., 7., 14.),
                ("k=1", 29., 0., 7.),
                ("N", 33., 19., 7.),
                ("∂𝓛", 46., 15., 9.),
                ("k", 54., 13., 6.),
                ("∂z", 42., 2., 9.),
                ("i", 50., 0., 6.),
                ("(l)", 50., 5., 6.),
                ("a", 62., 10., 10.),
                ("j", 66., 7., 7.),
                ("(l−1)", 66., 14., 7.),
            ],
            &[(42., 62., 12.), (24., 28., 12.), (0., 20., 12.)],
            "(∂𝓛)/(∂w_(ij)^((l)))=(1)/(N)∑_(k=1)^(N)(∂𝓛_(k))/(∂z_(i)^((l)))a_(j)^((l−1))",
        );
    }

    #[test]
    fn piecewise_function_preserves_the_brace_conditions_and_row_order() {
        let mut symbols = vec![
            ("f", 0., 10., 10., 10., 17.),
            ("(", 4., 10., 10., 10., 17.),
            ("x", 8., 10., 10., 10., 17.),
            (")", 12., 10., 10., 10., 17.),
            ("=", 16., 10., 10., 10., 17.),
            ("{", 20., 26., 10., 0., 26.),
            ("−", 24., 4., 10., 4., 11.),
            ("x", 28., 4., 10., 4., 11.),
            (",", 32., 4., 10., 4., 6.),
            ("x", 40., 4., 10., 4., 11.),
            ("<", 44., 4., 10., 4., 11.),
            ("0", 48., 4., 10., 4., 11.),
            ("x", 24., 16., 10., 16., 23.),
            ("2", 28., 20., 7., 20., 25.),
            (",", 32., 16., 10., 16., 19.),
            ("x", 40., 16., 10., 16., 23.),
            ("≥", 44., 16., 10., 16., 23.),
            ("0", 48., 16., 10., 16., 23.),
        ];
        for reverse in [false, true] {
            if reverse {
                symbols.reverse();
            }
            let (characters, styles) = prepare_symbols(&symbols);
            assert_eq!(
                read_display_lines(characters, &[], &styles, &[]).unwrap(),
                ["f(x)={x^(2),x≥0", "−x,x<0}"]
            );
        }
    }

    #[test]
    fn nested_bars_keep_the_inner_fraction_in_its_denominator() {
        let (characters, styles) = prepare_symbols(&[
            ("1", 4., 22., 8., 22., 28.),
            ("1", 0., 10., 8., 10., 16.),
            ("+", 4., 10., 8., 11., 15.),
            ("s", 8., 6., 5., 6., 10.),
            ("z", 8., 13., 5., 13., 17.),
        ]);
        let outer = BoundingBox {
            x: 0.,
            x2: 12.,
            y: 20.,
            y2: 20.,
        };
        let inner = BoundingBox {
            x: 8.,
            x2: 12.,
            y: 12.,
            y2: 12.,
        };
        for bars in [[inner, outer], [outer, inner]] {
            assert_eq!(
                read_region(&characters, &bars, &styles).unwrap(),
                "(1)/(1+(z)/(s))"
            );
        }
    }

    #[test]
    fn radical_span_carries_its_degree_and_nested_fraction() {
        let (characters, styles) = prepare_symbols(&[
            ("5", -3., 14., 5., 14., 18.),
            ("√", 0., 10., 10., 0., 19.),
            ("r", 4., 11., 7., 11., 16.),
            ("u", 4., 3., 7., 3., 8.),
            ("+", 11., 8., 10., 9., 14.),
            ("q", 15., 8., 10., 9., 14.),
        ]);
        let bars = [
            BoundingBox {
                x: 4.,
                x2: 8.,
                y: 19.,
                y2: 19.,
            },
            BoundingBox {
                x: 4.,
                x2: 8.,
                y: 9.,
                y2: 9.,
            },
        ];
        assert_eq!(
            read_region(&characters, &bars, &styles).unwrap(),
            "root(5,(r)/(u))+q"
        );
        assert_eq!(
            read_region(&characters[1..], &bars, &styles).unwrap(),
            "sqrt((r)/(u))+q"
        );
    }

    #[test]
    fn a_shifted_modifier_letter_attaches_to_the_base_or_to_its_index() {
        let expression = read_expression(&[
            ("ˆ", 1.7, 13., 10., 17.3, 19.),
            ("p", 0., 10., 10., 10., 17.),
            ("j", 4., 8., 7., 8., 13.),
            ("+", 8., 10., 10., 10., 17.),
            ("w", 12., 10., 10., 10., 17.),
            ("˜", 16., 11., 7., 13.5, 15.),
            ("q", 16., 8., 7., 8., 13.),
        ]);
        assert_eq!(expression, "p̂_(j)+w_(q̃)");
    }

    #[test]
    fn a_prime_on_a_subscript_does_not_double_the_prime_on_the_base() {
        let symbols = [
            ("g", 0., 10., 10., 8., 14.4), ("(", 4., 10., 10., 7.5, 17.5),
            ("x", 8., 10., 10., 9.9, 14.4), ("′", 12., 13.63, 7., 13.92, 17.54),
            ("M", 12., 7.25, 7., 7.25, 12.03), ("′", 16.75, 9.25, 5., 9.44, 12.05),
            (")", 21., 10., 10., 7.5, 17.5),
        ];
        assert_eq!(read_expression(&symbols), "g(x′_(M′))");
        let mut reversed = symbols;
        reversed.swap(3, 4);
        assert_eq!(read_expression(&reversed), "g(x′_(M′))");
        let mut same_level = symbols;
        same_level[5] = ("′", 16.75, 13.63, 7., 13.92, 17.54);
        assert_eq!(read_expression(&same_level), "g(x″_(M))");
        let mut only_index = symbols.to_vec();
        only_index.remove(3);
        assert_eq!(read_expression(&only_index), "g(x_(M′))");
    }

    #[test]
    fn detached_accent_primes_and_vector_have_separate_bases() {
        let expression = read_expression(&[
            ("¯", 1., 16., 10., 18., 19.),
            ("z", 1., 10., 10., 10., 17.),
            ("+", 5., 10., 10., 10., 17.),
            ("v", 9., 10., 10., 10., 17.),
            ("\u{20d7}", 9., 18., 10., 18., 19.),
            ("i", 13., 8., 7., 8., 13.),
            ("+", 17., 10., 10., 10., 17.),
            ("f", 21., 10., 10., 10., 17.),
            ("′", 25., 14., 7., 14., 19.),
            ("′", 29., 14., 7., 14., 19.),
        ]);
        assert_eq!(expression, "z̄+vec(v)_(i)+f″");
    }

    #[test]
    fn display_rows_are_ordered_by_their_main_relations() {
        let (characters, styles) = prepare_symbols(&[
            ("p", 4., 5., 10., 4., 10.),
            ("=", 8., 5., 10., 6., 10.),
            ("3", 12., 5., 10., 4., 10.),
            ("q", 4., 17., 10., 16., 22.),
            ("=", 8., 17., 10., 18., 22.),
            ("r", 12., 17., 10., 16., 22.),
            ("j", 16., 15., 7., 14., 19.),
        ]);
        assert_eq!(
            read_display_lines(characters, &[], &styles, &[]).unwrap(),
            ["q=r_(j)", "p=3"]
        );
    }

    #[test]
    fn fractions_at_the_same_horizontal_position_keep_their_own_rows() {
        let mut symbols = [
            ("x", 0., 30., 10., 30., 37.),
            ("=", 4., 30., 10., 31., 34.),
            ("1", 8., 36., 8., 36., 41.),
            ("y", 8., 24., 8., 24., 30.),
            ("+", 12., 30., 10., 31., 34.),
            ("−", 4., 8., 10., 9., 12.),
            ("p", 8., 14., 8., 14., 19.),
            ("q", 8., 2., 8., 2., 8.),
        ];
        let rules = [10., 32.].map(|axis| BoundingBox {
            x: 8.,
            x2: 12.,
            y: axis,
            y2: axis,
        });
        for reverse in [false, true] {
            if reverse {
                symbols.reverse();
            }
            let (characters, styles) = prepare_symbols(&symbols);
            assert_eq!(
                read_display_lines(characters, &rules, &styles, &[]).unwrap(),
                ["x=(1)/(y)+", "−(p)/(q)"]
            );
        }
    }

    #[test]
    fn a_pair_of_drawn_strokes_encloses_the_absolute_value() {
        let (characters, styles) = prepare_symbols(&[("λ", 4., 10., 10., 10., 17.)]);
        let rules = [9., 3.].map(|edge| BoundingBox {
            x: edge,
            x2: edge,
            y: 8.,
            y2: 17.,
        });
        assert_eq!(
            read_display_lines(characters, &rules, &styles, &[]).unwrap(),
            ["|λ|"]
        );
    }

    #[test]
    fn a_radical_below_the_fraction_bar_owns_only_the_denominator() {
        let (characters, styles) = prepare_symbols(&[
            ("1", 5., 21., 9., 21., 27.),
            ("√", 0., 9., 9., 6., 16.),
            ("2", 6., 9., 9., 9., 15.),
        ]);
        let rules = [
            BoundingBox {
                x: 0.,
                x2: 10.,
                y: 18.,
                y2: 18.,
            },
            BoundingBox {
                x: 4.,
                x2: 10.,
                y: 16.,
                y2: 16.,
            },
        ];
        assert_eq!(
            read_display_lines(characters.clone(), &rules, &styles, &[]).unwrap(),
            ["(1)/(sqrt(2))"]
        );
        assert!(read_display_lines(characters, &rules[..1], &styles, &[]).is_none());
    }

    #[test]
    fn assembled_brackets_keep_the_matrix_rows_in_either_paint_order() {
        let mut symbols = [
            ("\u{f8ee}", 0., 20., 10., 20., 26.),
            ("\u{f8ef}", 0., 10., 10., 10., 20.),
            ("\u{f8f0}", 0., 4., 10., 4., 10.),
            ("x", 5., 16., 10., 16., 23.),
            ("y", 5., 4., 10., 4., 11.),
            ("\u{f8f9}", 10., 20., 10., 20., 26.),
            ("\u{f8fa}", 10., 10., 10., 10., 20.),
            ("\u{f8fb}", 10., 4., 10., 4., 10.),
        ];
        for reverse in [false, true] {
            if reverse {
                symbols.reverse();
            }
            let (characters, styles) = prepare_symbols(&symbols);
            assert_eq!(
                read_display_lines(characters, &[], &styles, &[]).unwrap(),
                ["[x; y]"]
            );
        }
    }

    #[test]
    fn unreadable_glyphs_do_not_become_an_expression() {
        let (characters, styles) = prepare_symbols(&[
            ("x", 0., 10., 10., 10., 16.),
            ("\u{e004}", 4., 10., 10., 10., 16.),
        ]);
        assert_eq!(read_region(&characters, &[], &styles), None);
    }

    #[test]
    fn scripts_follow_their_base_when_printed_first() {
        let expression = read_expression(&[
            ("4", 4., 14., 7., 14., 19.),
            ("j", 4., 7., 7., 7., 12.),
            ("p", 0., 10., 10., 10., 17.),
            ("+", 10., 10., 10., 10., 17.),
            ("˜", 14., 14., 10., 18., 19.),
            ("h", 14., 10., 10., 10., 17.),
        ]);
        assert_eq!(expression, "p_(j)^(4)+h̃");
    }

    #[test]
    fn aligned_columns_survive_column_major_paint_order() {
        let expression = read_expression(&[
            ("[", 0., 28., 10., 0., 28.),
            ("p", 4., 17., 10., 16., 22.),
            ("r", 4., 5., 10., 4., 10.),
            ("q", 17., 17., 10., 16., 22.),
            ("s", 17., 5., 10., 4., 10.),
            ("]", 21., 28., 10., 0., 28.),
        ]);
        assert_eq!(expression, "[p,q; r,s]");
    }

    #[test]
    fn operator_drawn_from_the_top_separates_both_limits() {
        let expression = read_expression(&[
            ("∑", 0., 18., 10., 8., 18.),
            ("n", 4., 15., 7., 15., 20.),
            ("i", 4., 7., 7., 7., 12.),
            ("=", 8., 7., 7., 7., 12.),
            ("1", 12., 7., 7., 7., 12.),
            ("x", 16., 10., 10., 10., 17.),
        ]);
        assert_eq!(expression, "∑_(i=1)^(n)x");
    }

    #[test]
    fn tall_brackets_group_entries_by_row_before_reading_indices() {
        let expression = read_expression(&[
            ("[", 0., 28., 10., 0., 28.),
            ("u", 4., 17., 10., 16., 22.),
            ("v", 4., 5., 10., 4., 10.),
            ("1", 8., 15., 7., 15., 20.),
            ("2", 8., 3., 7., 3., 8.),
            ("]", 12., 28., 10., 0., 28.),
        ]);
        assert_eq!(expression, "[u_(1); v_(2)]");
    }

    #[test]
    fn spacing_between_matrices_does_not_hide_either_expression() {
        let expression = read_expression(&[
            ("[", 0., 25., 10., 0., 25.),
            ("x", 4., 10., 10., 10., 17.),
            ("]", 8., 25., 10., 0., 25.),
            (" ", 12., 10., 10., 10., 17.),
            ("[", 16., 25., 10., 0., 25.),
            ("y", 20., 10., 10., 10., 17.),
            ("]", 24., 25., 10., 0., 25.),
        ]);
        assert_eq!(expression, "[x] [y]");
    }

    #[test]
    fn extending_one_norm_bar_does_not_duplicate_the_operator() {
        let expression = read_expression(&[
            ("∥", 0., 18., 10., 12., 18.),
            ("∥", 0., 12., 10., 6., 12.),
            ("x", 4., 10., 10., 10., 17.),
            ("∥", 8., 18., 10., 12., 18.),
            ("∥", 8., 12., 10., 6., 12.),
            ("∥", 12., 10., 10., 8., 17.),
        ]);
        assert_eq!(expression, "∥x∥∥");
    }

    #[test]
    fn reduced_power_of_an_index_stays_inside_the_index() {
        let expression = read_expression(&[
            ("q", 0., 10., 10., 10., 17.),
            ("β", 4., 8.3, 7., 8., 13.),
            ("3", 8., 10.3, 5., 10., 13.),
            ("+", 12., 10., 10., 10., 17.),
            ("q", 16., 10., 10., 10., 17.),
            ("β", 20., 8.3, 7., 8., 13.),
            ("3", 20., 13.3, 7., 13., 18.),
        ]);
        assert_eq!(expression, "q_(β^(3))+q_(β)^(3)");
    }

    #[test]
    fn a_nested_index_can_use_the_smallest_available_type_size() {
        let expression = read_expression(&[
            ("∥", 0., 10., 7., 9., 15.),
            ("v", 4., 10., 7., 10., 14.),
            ("∥", 8., 10., 7., 9., 15.),
            ("2", 12., 12.8, 5., 13., 16.),
            ("L", 12., 7.8, 5., 8., 11.),
            ("3", 16., 6.4, 5., 6., 10.),
        ]);
        assert_eq!(expression, "∥v∥_(L_(3))^(2)");
    }

    #[test]
    fn missing_relation_overlay_requires_an_adjacent_unreadable_mark_at_the_same_origin() {
        use babeldoc_ir::{StyleId, XobjId};
        let unknown = UnicodeDecodeStatus::FallbackCid { cid: 1 };
        let main = RenderScope::PageMainStream;
        let fill = SourceRenderMode::Fill;
        let visible = SourceVisibilitySignals::default();
        let mark = |x, y, width, order, decode, scope, render_mode, visibility| {
            let bounds = BoundingBox { x, y, x2: x, y2: y + 10. };
            StylesAndFormulasCharacter::new(
                None, None, StyleId(0), bounds, RenderOrder::Original { order, sub: 0 },
                0., false, None, false, None, StylesAndFormulasCharacterPayload::SourceGlyph {
                    cid: 1, decode, scope, render_mode, visibility,
                    visual_bbox: BoundingBox { x2: x + width, ..bounds },
                },
            )
        };
        let relation = |text: &str| prepare_symbols(&[
            ("x", 0., 10., 10., 10., 17.), (text, 5., 10., 10., 12., 15.),
        ]).0.pop().unwrap();
        for order in [0, 2] {
            let marks = [mark(4.75, 10., 0., order, unknown.clone(), main.clone(), fill, visible)];
            let overlays = MissingRelationOverlays::from_ungrouped(&marks);
            for symbol in ["=", "∈", "≤", "→", "⊆"] {
                assert!(overlays.affects(&relation(symbol)), "{symbol}");
            }
            for symbol in ["/", "m", "0", "=="] {
                assert!(!overlays.affects(&relation(symbol)), "{symbol}");
            }
        }
        let excluded = [
            mark(6., 10., 0., 0, unknown.clone(), main.clone(), fill, visible),
            mark(5., 11., 0., 0, unknown.clone(), main.clone(), fill, visible),
            mark(5., 10., 0., 3, unknown.clone(), main.clone(), fill, visible),
            mark(5., 10., 4., 0, unknown.clone(), main.clone(), fill, visible),
            mark(5., 10., 0., 0, UnicodeDecodeStatus::Decoded { text: " ".into() }, main.clone(), fill, visible),
            mark(5., 10., 0., 0, unknown.clone(), RenderScope::FormXobject { xobj_id: XobjId(1) }, fill, visible),
            mark(5., 10., 0., 0, unknown.clone(), main.clone(), SourceRenderMode::Invisible, visible),
            mark(5., 10., 0., 0, unknown.clone(), main.clone(), SourceRenderMode::ClipOnly, visible),
            mark(5., 10., 0., 0, unknown.clone(), main.clone(), fill, SourceVisibilitySignals { clipped: true, ..visible }),
            mark(5., 10., 0., 0, unknown.clone(), main.clone(), fill, SourceVisibilitySignals { ca_zero: true, ..visible }),
            mark(5., 10., 0., 0, unknown, main, fill, SourceVisibilitySignals { occluded_by_bg: true, ..visible }),
        ];
        assert!(!MissingRelationOverlays::from_ungrouped(&excluded).affects(&relation("=")));
    }

    #[test]
    fn math_replay_combines_overlaid_relations_in_either_paint_order() {
        for (base, expected) in "<=>←→↔⇐⇒⇔∃∈∋∣∥∼≃≅≈≍≡≤≥≲≳≶≷≺≻≼≽⊂⊃⊆⊇⊑⊒⊢⊨⊩⊫⊲⊳⊴⊵".chars()
            .zip("≮≠≯↚↛↮⇍⇏⇎∄∉∌∤∦≁≄≇≉≭≢≰≱≴≵≸≹⊀⊁⋠⋡⊄⊅⊈⊉⋢⋣⊬⊭⊮⊯⋪⋫⋬⋭".chars())
        {
            let base = base.to_string();
            for pair in [[base.as_str(), "\u{338}"], ["\u{338}", base.as_str()]] {
                let text = read_expression(&[
                    ("x", 0., 10., 10., 10., 17.),
                    (pair[0], 4., 10., 10., 10., 17.),
                    (pair[1], 4.2, 10., 10., 10., 17.),
                    ("y", 9., 10., 10., 10., 17.),
                ]);
                assert_eq!(text, format!("x{expected}y"), "{pair:?}");
            }
        }
    }

    #[test]
    fn math_replay_distinguishes_ink_overlap_from_nearby_slashes() {
        for (x, bottom) in [(9., 10.), (4., 18.)] {
            assert_eq!(read_expression(&[
                ("=", 4., 10., 10., 10., 17.),
                ("\u{338}", x, 10., 10., bottom, bottom + 7.),
            ]), "=\u{338}");
        }
        assert_eq!(read_expression(&[
            ("d", 0., 10., 10., 10., 17.),
            ("/", 4., 10., 10., 10., 17.),
            ("D", 8., 10., 10., 10., 17.),
        ]), "d/D");
        assert_eq!(read_expression(&[
            ("∈", 0., 10., 10., 10., 17.),
            ("/", 0., 10., 10., 10., 17.),
        ]), "∉");
    }

    #[test]
    fn relation_overlay_requires_visible_ink_in_the_same_scope_across_the_relation_center() {
        use babeldoc_ir::{StyleId, XobjId};
        let main = RenderScope::PageMainStream;
        let fill = SourceRenderMode::Fill;
        let visible = SourceVisibilitySignals::default();
        let equal = StylesAndFormulasCharacter::new(
            None, None, StyleId(0),
            BoundingBox { x: 229.502, y: 174.087, x2: 237.5764, y2: 184.4681 },
            RenderOrder::Original { order: 47417, sub: 0 }, 8.0744, false, None, false, None,
            StylesAndFormulasCharacterPayload::SourceGlyph {
                cid: 61, decode: UnicodeDecodeStatus::Decoded { text: "=".into() },
                visual_bbox: BoundingBox { x: 230.0833, y: 175.4677, x2: 236.9868, y2: 177.8969 },
                scope: main.clone(), render_mode: fill, visibility: visible,
            },
        );
        let stroke = |shift: f64, scope, render_mode, visibility| {
            let x = 229.253 + shift;
            StylesAndFormulasCharacter::new(
                None, None, StyleId(0), BoundingBox { x, y: 174.087, x2: x, y2: 184.4681 },
                RenderOrder::Original { order: 47416, sub: 0 }, 0., false, None, false, None,
                StylesAndFormulasCharacterPayload::SourceGlyph {
                    cid: 54, decode: UnicodeDecodeStatus::Decoded { text: "\u{338}".into() },
                    visual_bbox: BoundingBox {
                        x: 230.696 + shift, y: 171.8447, x2: 235.8761 + shift, y2: 181.5199,
                    },
                    scope, render_mode, visibility,
                },
            )
        };
        let form = RenderScope::FormXobject { xobj_id: XobjId(1) };
        for (mark, expected) in [
            (stroke(0., main.clone(), fill, visible), Some('≠')),
            (stroke(5., main.clone(), fill, visible), None),
            (stroke(0., form, fill, visible), None),
            (stroke(0., main.clone(), SourceRenderMode::Invisible, visible), None),
            (stroke(0., main.clone(), SourceRenderMode::ClipOnly, visible), None),
            (stroke(0., main.clone(), fill, SourceVisibilitySignals { clipped: true, ..visible }), None),
            (stroke(0., main.clone(), fill, SourceVisibilitySignals { ca_zero: true, ..visible }), None),
            (stroke(0., main, fill, SourceVisibilitySignals { occluded_by_bg: true, ..visible }), None),
        ] {
            assert_eq!(overlaid_relation(&mark, &equal, '\u{338}', '='), expected, "{mark:?}");
            assert_eq!(overlaid_relation(&equal, &mark, '=', '\u{338}'), expected, "{mark:?}");
        }
    }

    #[test]
    fn ordinary_slash_only_negates_overlaid_membership_in_either_order() {
        for (left, right, expected) in [
            ("∈", "/", "∉"), ("/", "∈", "∉"), ("d", "/", "d/"), ("/", "D", "/D"),
            ("=", "/", "=/"), ("/", "=", "/="),
        ] {
            assert_eq!(read_expression(&[
                (left, 4., 10., 10., 10., 17.),
                (right, 4., 10., 10., 10., 17.),
            ]), expected);
        }
        for (x, bottom) in [(7., 10.), (4., 16.)] {
            assert_eq!(read_expression(&[
                ("∈", 4., 10., 10., 10., 17.),
                ("/", x, 10., 10., bottom, bottom + 7.),
            ]), "∈/");
        }
    }

    #[test]
    fn negation_stroke_and_equal_sign_form_one_relation_in_either_paint_order() {
        for marks in [["\u{338}", "="], ["=", "\u{338}"]] {
            let expression = read_expression(&[
                ("w", 0., 10., 10., 10., 17.),
                (marks[0], 4., 10., 10., 10., 17.),
                (marks[1], 4., 10., 10., 10., 17.),
                ("0", 8., 10., 10., 10., 17.),
            ]);
            assert_eq!(expression, "w≠0");
        }
    }
}
