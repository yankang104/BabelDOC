use crate::shared::layout_helper::CharacterLike;
use crate::stages::styles_and_formulas::{above_fraction_bar, fraction_range, joins_vertical_bar};
use babeldoc_ir::{Formula, FormulaProtectionReason, StylePool, StylesAndFormulasCharacter};
use std::sync::LazyLock;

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
            glyphs.sort_by(|left, right| left.bounding_box().x.total_cmp(&right.bounding_box().x));
            let mut script = read_row(glyphs, styles, true)?;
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

fn line_text(glyphs: &[&StylesAndFormulasCharacter], styles: &StylePool) -> Option<String> {
    read_row(glyphs, styles, false)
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
        .filter(|glyph| !glyph.is_synthetic_space())
        .filter_map(size)
        .max_by(f64::total_cmp)?;
    let mut expression = String::new();
    let mut baseline = None;
    let mut scripts = Scripts::default();
    let mut space = false;
    let mut accent = None;
    for (index, &glyph) in glyphs.iter().enumerate() {
        let text = glyph.char_unicode_cow()?;
        if text.trim().is_empty() {
            space = !expression.is_empty();
            continue;
        }
        if matches!(text.as_ref(), "\u{302}" | "ˆ" | "˜" | "\u{303}") {
            let mark = if matches!(text.as_ref(), "˜" | "\u{303}") {
                '\u{303}'
            } else {
                '\u{302}'
            };
            if expression.is_empty() {
                accent = Some(mark);
            } else {
                expression.push(mark);
            }
            continue;
        }
        if matches!(text.as_ref(), "′" | "″") {
            expression.push_str(&text);
            continue;
        }
        if text == "∥" && index > 0 && joins_vertical_bar(glyphs[index - 1], glyph) {
            continue;
        }
        let position = glyph.bounding_box().y;
        if let Some(base) = baseline {
            let reduced = size(glyph)? < main_size * 0.92;
            let offset = f64::abs(position - base);
            let nested = is_script
                && offset > main_size * 0.2
                && expression.ends_with(char::is_alphabetic)
                && text.starts_with(char::is_numeric);
            if reduced
                && offset <= main_size * 0.08
                && let Some(index) = scripts.lower.last()
                && size(glyph)? < size(index)? * 0.92
                && glyph.bounding_box().x >= index.bounding_box().x2 - 0.1 * main_size
            {
                scripts.lower.push(glyph);
                continue;
            }
            if nested || (reduced && offset > main_size * 0.08) {
                if position < base {
                    scripts.lower.push(glyph);
                } else {
                    scripts.upper.push(glyph);
                }
                space = false;
                continue;
            }
        }
        scripts.append_to(&mut expression, styles)?;
        if space {
            expression.push(' ');
            space = false;
        }
        expression.push_str(&text);
        expression.extend(accent.take());
        baseline = Some(if matches!(text.as_ref(), "∑" | "∏" | "∫") {
            let ink = glyph.char_visual_bbox()?;
            (ink.y + ink.y2) * 0.5
        } else {
            position
        });
    }
    scripts.append_to(&mut expression, styles)?;
    expression.extend(accent);
    Some(expression.replace("\u{338}=", "≠").replace("=\u{338}", "≠"))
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
        rows.push(line_text(row, styles)?);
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
    let is_tall = |glyph: &StylesAndFormulasCharacter, delimiter: &str| {
        glyph.char_unicode_cow().as_deref() == Some(delimiter)
            && glyph.char_visual_bbox().is_some_and(|ink| {
                ink.y2 - ink.y > 1.6 * (glyph.bounding_box().y2 - glyph.bounding_box().y)
            })
    };
    while let Some(start) = remaining.iter().position(|glyph| is_tall(glyph, "["))
        && let Some(end) = remaining[start..]
            .iter()
            .position(|glyph| is_tall(glyph, "]"))
    {
        let (before, matrix) = remaining.split_at(start);
        append_run(expression, before, styles)?;
        let size = styles.get(*matrix[0].style()).font_size?;
        expression.push_str(&matrix_text(&matrix[1..end], styles, size)?);
        remaining = &matrix[end + 1..];
    }
    append_run(expression, remaining, styles)
}

fn expression_text(formula: &Formula, styles: &StylePool) -> Option<String> {
    let characters = &formula.characters;
    let mut fractions = formula
        .curves
        .iter()
        .filter_map(|curve| {
            let bar = curve.bounding_box();
            fraction_range(characters, bar).map(|range| (range, bar))
        })
        .collect::<Vec<_>>();
    fractions.sort_by_key(|(range, _)| (range.start, std::cmp::Reverse(range.end)));
    fractions.dedup_by(|(next, _), (previous, _)| next.start < previous.end);
    let mut expression = String::new();
    let mut cursor = 0;
    for (range, bar) in fractions {
        append_line(&mut expression, &characters[cursor..range.start], styles)?;
        cursor = range.end;
        let (mut numerator, mut denominator): (Vec<_>, Vec<_>) = characters[range]
            .iter()
            .filter(|glyph| !glyph.is_synthetic_space())
            .partition(|glyph| above_fraction_bar(*glyph, bar));
        for row in [&mut numerator, &mut denominator] {
            row.sort_by(|left, right| left.bounding_box().x.total_cmp(&right.bounding_box().x));
        }
        let top = line_text(&numerator, styles)?;
        let bottom = line_text(&denominator, styles)?;
        expression.push_str(&format!("({top})/({bottom})"));
    }
    append_line(&mut expression, &characters[cursor..], styles)?;
    Some(expression.trim().replace('{', "｛").replace('}', "｝"))
}

pub fn inline_value(formula: &Formula, styles: &StylePool, source: &str) -> Option<String> {
    static IDENTIFIER: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"^(?:[（(]?[a-zA-Z][）)]|(?:\[\s*\d+[\d\s,;–—-]*\][,;\s]*)+|[IVX]{2,})$")
            .unwrap()
    });
    let source = source.trim();
    if IDENTIFIER.is_match(source)
        || super::reference::inline_references(source)
            .any(|item| item.label.is_none() && item.identifier.start == 0)
    {
        return None;
    }
    if formula
        .protection_reasons
        .contains(&FormulaProtectionReason::SpacedDecimal)
    {
        return Some(source.to_owned());
    }
    let value = expression_text(formula, styles)?;
    static CONTENT: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"[\p{L}\p{N}\p{Sm}±×′+*/−-]").unwrap());
    CONTENT.is_match(&value).then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use babeldoc_ir::{
        BoundingBox, CharacterStyle, GraphicStateId, RenderOrder, RenderScope, SourceRenderMode,
        SourceVisibilitySignals, StylesAndFormulasCharacterPayload, UnicodeDecodeStatus,
    };

    fn read_expression(symbols: &[(&str, f64, f64, f64, f64, f64)]) -> String {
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
        let mut expression = String::new();
        append_line(&mut expression, &characters, &styles).unwrap();
        expression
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
