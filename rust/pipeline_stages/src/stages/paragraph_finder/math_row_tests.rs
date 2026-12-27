//! Exercise the ink-band split as well as the baseline tie-breaker. The
//! coordinates below are in PDF points, with the lower baseline at y = 40.
use super::*;
use babeldoc_ir::{CharacterStyle, StyleId, StylePool};

fn glyph(c: char, x: f64, y: f64, bottom: f64, top: f64, order: i64) -> ParagraphFinderCharacter {
    let bounds = BoundingBox {
        x,
        y,
        x2: x + 5.,
        y2: y + 10.,
    };
    ParagraphFinderCharacter::new(
        None,
        None,
        StyleId(0),
        bounds,
        RenderOrder::Original { order, sub: 0 },
        5.,
        false,
        None,
        false,
        None,
        ParagraphFinderCharacterPayload::SourceGlyph {
            cid: c as i64,
            decode: UnicodeDecodeStatus::Decoded {
                text: c.to_string(),
            },
            visual_bbox: BoundingBox {
                y: bottom,
                y2: top,
                ..bounds
            },
            scope: RenderScope::PageMainStream,
            render_mode: Default::default(),
            visibility: Default::default(),
        },
    )
}

fn overlapping_rows() -> Vec<ParagraphFinderCharacter> {
    let mut chars = vec![];
    for (i, c) in "upper(x)".chars().enumerate() {
        chars.push(glyph(c, 5. * i as f64, 55.727, 55.5, 62., i as i64));
    }
    // A denominator on the upper row touches the top of the tall brackets.
    // A white-space projection therefore cannot separate these rows.
    chars.push(glyph('2', 60., 52.035, 51.456, 56.5, 8));
    for (i, c) in "lower[1+f(x/√2)]".chars().enumerate() {
        let (origin, bottom, top) = match c {
            '[' | ']' => (50.998, 33.524, 51.456),
            '√' => (48.430, 38.926, 48.898),
            _ => (40., 39.9, 46.7),
        };
        // The radical's overbar is a separate paint operation before 2.
        let order = 20 + i as i64 + i64::from(i > 12);
        chars.push(glyph(c, 5. * i as f64, origin, bottom, top, order));
    }
    chars
}

fn split_any(chars: Vec<ParagraphFinderCharacter>) -> Vec<Vec<ParagraphFinderCharacter>> {
    let mut styles = StylePool::new();
    styles.push(CharacterStyle {
        graphic_state: GraphicStateId(0),
        font_key: None,
        font_size: Some(10.),
    });
    let mut paragraph = WorkingParagraph {
        debug_id: "ABCDE".into(),
        layout_id: LayoutId(1),
        raw_layout_label: "plain text".into(),
        direct_chars: chars.clone(),
        lines: vec![],
        bounding_box: None,
        scope: RenderScope::PageMainStream,
        unicode: None,
        vertical: false,
        first_line_indent: false,
        render_order: None,
    };
    paragraph.split_lines(&styles).unwrap();
    let rows: Vec<_> = paragraph
        .lines
        .iter()
        .map(|r| r.characters().clone())
        .collect();
    // Grouping must never edit glyph geometry, duplicate or discard a glyph.
    assert_eq!(rows.iter().map(Vec::len).sum::<usize>(), chars.len());
    for ch in chars {
        assert_eq!(
            rows.iter().flatten().filter(|&other| other == &ch).count(),
            1
        );
    }
    rows
}

fn split(chars: Vec<ParagraphFinderCharacter>) -> Vec<Vec<ParagraphFinderCharacter>> {
    let rows = split_any(chars);
    assert_eq!(rows.len(), 2);
    rows
}

fn set_x(glyph: &mut ParagraphFinderCharacter, x: f64) {
    let bounds = BoundingBox {
        x,
        x2: x + (glyph.bounding_box().x2 - glyph.bounding_box().x),
        ..*glyph.bounding_box()
    };
    glyph.set_bounding_box(bounds);
    if let ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. } = glyph.payload_mut() {
        visual_bbox.x = x;
        visual_bbox.x2 = bounds.x2;
    }
}

#[test]
fn tall_delimiters_and_radical_stay_with_the_radicand_across_touching_rows() {
    let rows = split(overlapping_rows());
    assert_eq!(text_chars(&rows[0]), "upper(x)2");
    assert_eq!(text_chars(&rows[1]), "lower[1+f(x/√2)]");
}

#[test]
fn upper_denominator_and_true_upper_scripts_do_not_follow_the_lower_formula() {
    for symbol in ['²', '₂', '†', '′', '−', '∗'] {
        let mut chars = overlapping_rows();
        // Same geometry and adjacency as the misplaced radical, but these
        // symbols can be genuine marks of the upper row.
        chars[21] = glyph(symbol, 60., 48.430, 38.926, 48.898, 32);
        let rows = split(chars);
        assert!(text_chars(&rows[0]).contains(symbol));
        assert!(
            rows[0]
                .iter()
                .any(|c| matches!(c.render_order(), RenderOrder::Original { order: 8, .. }))
        );
    }
}

#[test]
fn unrelated_paint_stream_is_not_evidence_for_a_line_change() {
    let mut chars = overlapping_rows();
    if let ParagraphFinderCharacterPayload::SourceGlyph { scope, .. } = chars[21].payload_mut() {
        *scope = RenderScope::FormXobject {
            xobj_id: babeldoc_ir::XobjId(1),
        };
    }
    assert!(text_chars(&split(chars)[0]).contains('√'));
}

#[test]
fn a_bracket_spanning_both_baselines_is_not_an_inline_mark_of_the_lower_row() {
    let mut chars = overlapping_rows();
    // The nearest ink center and both adjacent paint operations favor the
    // lower line, but this delimiter actually encloses both lines.
    chars[14] = glyph('[', 25., 55.727, 33., 56.3, 25);
    assert!(text_chars(&split(chars)[0]).contains('['));
}

#[test]
fn ordinary_lower_bracket_does_not_jump_up_to_nearby_upper_text() {
    let mut chars = overlapping_rows();
    // A tall glyph drawn upwards from the correct baseline is not a
    // top-anchored extension. Paint order alone can suggest the other row.
    chars[14] = glyph('[', 25., 40., 39., 60., 4);
    assert!(text_chars(&split(chars)[1]).contains('['));
}

#[test]
fn invisible_neighbors_cannot_pull_a_symbol_to_the_next_line() {
    let mut chars = overlapping_rows();
    for i in [20, 22] {
        if let ParagraphFinderCharacterPayload::SourceGlyph { visibility, .. } =
            chars[i].payload_mut()
        {
            visibility.ca_zero = true;
        }
    }
    assert!(text_chars(&split(chars)[0]).contains('√'));
}

#[test]
fn linked_or_display_formula_glyphs_keep_their_existing_row_assignment() {
    for formula_layout in [false, true] {
        let mut chars = overlapping_rows();
        let radical = chars
            .iter_mut()
            .find(|glyph| glyph.char_unicode_cow().is_some_and(|text| text == "√"))
            .unwrap();
        if formula_layout {
            radical.set_formula_layout_id(Some(LayoutId(5)));
        } else {
            radical.set_link_anchor_id(Some(3));
        }
        assert!(
            text_chars(&split(chars)[0]).contains('√'),
            "formula_layout={formula_layout}"
        );
    }
}

#[test]
fn one_visible_neighbor_is_insufficient_evidence_to_reassign_a_radical() {
    let mut chars = overlapping_rows();
    // Of the original paint neighbors x, / and 2, only / stays eligible.
    chars[19] = glyph('x', 50., 40., 39.9, 46.7, 49);
    chars[22] = glyph('2', 65., 40., 39.9, 46.7, 50);

    assert!(text_chars(&split(chars)[0]).contains('√'));
}

#[test]
fn a_separate_top_row_does_not_disturb_overlapping_inline_formulas() {
    let mut chars = overlapping_rows();
    for (index, symbol) in "top(z)".chars().enumerate() {
        chars.push(glyph(
            symbol,
            100. + index as f64 * 5.,
            71.454,
            71.3,
            78.,
            100 + index as i64,
        ));
    }

    let rows = split_any(chars);
    assert_eq!(rows.len(), 3);
    assert_eq!(text_chars(&rows[0]), "top(z)");
    assert_eq!(text_chars(&rows[1]), "upper(x)2");
    assert_eq!(text_chars(&rows[2]), "lower[1+f(x/√2)]");
}

#[test]
fn three_overlapping_rows_only_accept_a_delimiter_spanning_one_lower_baseline() {
    for (bottom, expected_row) in [
        (30.98, 0),
        (31., 0),
        (31.02, 0),
        (39.98, 0),
        (40., 0),
        (40.02, 1),
        (42., 1),
    ] {
        let mut chars = vec![];
        for (baseline, text, first_order) in
            [(72., "upper", 1), (56., "middle", 21), (40., "lower", 41)]
        {
            for (i, symbol) in text.chars().enumerate() {
                chars.push(glyph(
                    symbol,
                    5. + 5. * i as f64,
                    baseline,
                    baseline - 0.1,
                    baseline + 6.7,
                    first_order + i as i64,
                ));
            }
        }
        // Scripts bridge both ink gaps, so all three baselines compete.
        chars.push(glyph('2', 65., 69., 64.75, 73., 10));
        chars.push(glyph('3', 65., 54., 46.5, 56., 28));
        chars.push(glyph('[', 0., 65., bottom, 65., 20));

        let rows = split_any(chars);
        assert_eq!(rows.len(), 3, "bottom={bottom}");
        assert!(
            text_chars(&rows[expected_row]).contains('['),
            "bottom={bottom}"
        );
    }
}

#[test]
fn repeated_geometry_and_horizontal_jitter_preserve_complete_delimiter_groups() {
    for symbol in ['[', ']', '√'] {
        for x_shift in [-1.0, -0.5, 0.0, 0.5, 1.0] {
            for origin_y in [48.0, 49.0, 51.0, 53.0] {
                let mut chars = overlapping_rows();
                let anchor = chars
                    .iter_mut()
                    .find(|glyph| {
                        glyph.char_unicode_cow().is_some_and(|text| text.starts_with(symbol))
                            && glyph.bounding_box().y > 47.0
                    })
                    .unwrap();
                let original_x = anchor.bounding_box().x;
                set_x(anchor, original_x + x_shift);
                anchor.set_bounding_box(BoundingBox {
                    y: origin_y,
                    y2: origin_y + 10.,
                    ..*anchor.bounding_box()
                });

                let rows = split(chars);
                assert_eq!(
                    text_chars(&rows[0]),
                    "upper(x)2",
                    "{symbol} x={x_shift} y={origin_y}"
                );
                assert_eq!(
                    text_chars(&rows[1]),
                    "lower[1+f(x/√2)]",
                    "{symbol} x={x_shift} y={origin_y}"
                );
            }
        }
    }
}
