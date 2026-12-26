//! Paragraph-level regression for a ruled algorithm whose header was detected as a title.
use super::*;
use crate::stages::paragraph_finder_inputs::{ParagraphFinderConfig, RandomDebugIdSource};
use babeldoc_font_core::{FontFace, FontFamily, FontMapper, PrimaryFontFamily};
use babeldoc_ir::{
    CharacterStyle, CtmId, CurveKind, LayoutParserCharacter, LayoutParserCharacterPayload,
    LayoutParserCurve, LayoutParserLayoutRegion, PageNumber, PageObjectId, PageOcrSignals, PathOp,
    Point2D, StyleId, StylePool,
};

const TITLE: &str = "Algorithm 2: Extrapolation via fine-tuning with new observations.";
const RULES: &[f64] = &[676.525, 662.852, 599.855];

// Use the captured table, title, visual ink and rule positions. The source encodes
// word spacing as gaps, and the font box extends slightly beyond the upper rule.
fn page(heading: &str, rules: &[f64]) -> LayoutParserIrPage {
    fixture(1, heading, rules, 1., (0., 0.), |_| {})
}

fn rule(bounds: BoundingBox, scope: RenderScope, i: usize) -> LayoutParserCurve {
    LayoutParserCurve::new(
        bounds, GraphicStateId(0), None, scope, RenderOrder::Original { order: i as i64, sub: 0 }, CtmId(i),
        CurveKind::Path {
            fill_background: false, stroke_path: true, evenodd: false, primitive_rect: None,
            segments: vec![PathOp::MoveTo(Point2D { x: 0., y: 0. }),
                PathOp::LineTo(Point2D { x: bounds.x2 - bounds.x, y: 0. })],
            render_in_normal_mode: true,
        },
    )
}

fn fixture(
    number: u32, heading: &str, rules: &[f64], scale: f64, offset: (f64, f64),
    edit_rules: impl FnOnce(&mut Vec<LayoutParserCurve>),
) -> LayoutParserIrPage {
    let rect = |x: f64, y: f64, x2: f64, y2: f64| BoundingBox {
        x: x * scale + offset.0, y: y * scale + offset.1,
        x2: x2 * scale + offset.0, y2: y2 * scale + offset.1,
    };
    let mut styles = StylePool::new();
    styles.push(CharacterStyle {
        graphic_state: GraphicStateId(0), font_key: Some("Test".into()), font_size: Some(9.9626 * scale),
    });
    let mut regions = vec![
        LayoutParserLayoutRegion::new(LayoutId(1), rect(37., 600., 492., 664.), "table".into(), None),
        LayoutParserLayoutRegion::new(LayoutId(2), rect(36., 664., 326., 677.), "title".into(), None),
    ];
    let mut chars = Vec::new();
    for (s, left, baseline, bottom, top) in [
        (heading, 39.068, 667.270, 665.218, 674.154),
        ("Input: A pre-trained DeepONet", 51.133, 653.653, 651.491, 660.677),
        ("Data: New observations", 51.073, 641.698, 641.559, 648.502),
        ("Output: Prediction", 51.283, 629.743, 627.700, 636.766),
        ("1 Fix the input of the branch net", 42.943, 617.788, 615.625, 624.811),
        ("2 Fine-tune by minimizing the loss", 42.611, 605.833, 603.660, 612.856),
    ] {
        let mut x = left;
        for c in s.chars() {
            if c == ' ' {
                x += 3.;
                continue;
            }
            let bounds = rect(x, baseline, x + 4.5, baseline + 9.9626);
            let order = chars.len() as i64 + 1;
            chars.push(LayoutParserCharacter::new(
                None, None, StyleId(0), bounds, RenderOrder::Original { order, sub: 0 }, 4.5 * scale,
                false, None, false, LayoutParserCharacterPayload::SourceGlyph {
                    cid: c as i64, decode: UnicodeDecodeStatus::Decoded { text: c.to_string() },
                    visual_bbox: rect(x, bottom, x + 4.5, if c == 'f' { top } else { top - 0.4 }),
                    scope: RenderScope::PageMainStream, render_mode: Default::default(), visibility: Default::default(),
                },
            ));
            x += 4.5;
        }
        regions.push(LayoutParserLayoutRegion::new(LayoutId(regions.len() as u32 + 1),
            rect(left, bottom, x, top), "fallback_line".into(), None));
    }
    let mut curves = rules.iter().enumerate().map(|(i, &y)| {
        rule(rect(38.979, y, 505.273, y), RenderScope::PageMainStream, i)
    }).collect();
    edit_rules(&mut curves);
    LayoutParserIrPage::new(PageNumber(number), PageObjectId(number),
        BoundingBox { x: 0., y: 0., x2: 544.252, y2: 742.677 }, PageOcrSignals::default(),
        vec![], vec![], vec![], styles, regions, vec![], vec![], chars, curves, vec![])
}

fn document(page: LayoutParserIrPage, preserve_table_text: bool) -> Result<ParagraphFinderIrDocument, StageError> {
    documents(vec![page], preserve_table_text, HashMap::new())
}

fn documents(
    pages: Vec<LayoutParserIrPage>, preserve_table_text: bool, original_crops: HashMap<u32, [f64; 4]>,
) -> Result<ParagraphFinderIrDocument, StageError> {
    let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/typography-metrics.ttf")).unwrap();
    let family = FontFamily { base: vec![face], ..Default::default() };
    let mapper = FontMapper::new(family, PrimaryFontFamily::None).unwrap();
    let config = ParagraphFinderConfig { preserve_table_text, original_crops, ..Default::default() };
    let mut inputs = ParagraphFinderInputs { config: &config, font_mapper: &mapper, debug_ids: &mut RandomDebugIdSource };
    let objects = pages.iter().map(|p| *p.page_object_id()).collect();
    let document = LayoutParserIrDocument::new(pages, objects,
        GraphicStatePool::new(), FontPool::new(), Default::default(), GraphicOpPool::new(), Default::default());
    let mut context = StageContext::new(&crate::NoopCancellation, &crate::NoopProgress);
    process_with(&mut inputs, document, &mut context)
}

fn find(page: LayoutParserIrPage, preserve_table_text: bool) -> ParagraphFinderIrPage {
    document(page, preserve_table_text).unwrap().pages_mut().pop().unwrap()
}

#[test]
fn preserved_table_only_document_is_distinct_from_an_empty_page() {
    let result = document(page(TITLE, RULES), true).unwrap();
    assert!(result.pages()[0].paragraphs().is_empty());
    assert!(!result.pages()[0].ungrouped_characters().is_empty());

    let mut blank = page(TITLE, RULES);
    blank.ungrouped_characters_mut().clear();
    assert!(matches!(document(blank, true), Err(StageError::ExtractText(_))));
}

fn body_only(label: &str) -> LayoutParserIrPage {
    let mut page = page("", &[]);
    page.layouts_mut().truncate(1);
    page.layouts_mut()[0].set_class_name(label.into());
    page
}

#[test]
fn readable_preserved_tables_and_cells_need_no_header_or_paragraph() {
    for label in ["table", "table_text", "table_cell", "table_cell_hybrid", "wired_table_cell",
        "wireless_table_cell", "form_or_table_hybrid"] {
        let source = body_only(label);
        let count = source.ungrouped_characters().len();
        let result = document(source, true).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert!(result.pages()[0].paragraphs().is_empty(), "{label}");
        assert_eq!(result.pages()[0].ungrouped_characters().len(), count, "{label}");
    }
}

fn blanket_table(number: u32) -> LayoutParserIrPage {
    let mut source = fixture(number, "", &[], 1., (0., 0.), |_| {});
    source.layouts_mut().truncate(1);
    use crate::stages::layout_parser::{Coordinate, convert_box};
    let (w, h) = (source.cropbox().x2, source.cropbox().y2);
    let [x, y, x2, y2] = convert_box([0., 0., w, h].map(Coordinate::F64), [w, h]).unwrap();
    *source.layouts_mut()[0].bounding_box_mut() = BoundingBox { x, y, x2, y2 };
    source
}

#[test]
fn a_blanket_table_does_not_hide_visible_extraction_failures() {
    let outside = [0., 0., 20., 20.];
    let partial = [30., 640., 510., 685.];
    for (pages, crops) in [
        (vec![blanket_table(1)], HashMap::new()),
        (vec![blanket_table(1)], HashMap::from([(1, partial)])),
        (vec![body_only("table_cell"), blanket_table(2)], HashMap::from([(1, outside)])),
    ] {
        assert!(matches!(documents(pages, true, crops), Err(StageError::ExtractText(_))));
    }
    assert!(documents(vec![blanket_table(1)], true, HashMap::from([(1, outside)])).is_ok());
}

#[test]
fn a_tight_crop_needs_visible_cells_or_matching_rules_to_confirm_a_page_sized_table() {
    let clip = HashMap::from([(1, [38.979, 600., 492., 663.])]);
    assert!(matches!(documents(vec![body_only("table")], true, clip.clone()), Err(StageError::ExtractText(_))));
    let mut cells = blanket_table(1);
    cells.layouts_mut().push(LayoutParserLayoutRegion::new(LayoutId(2),
        BoundingBox { x: 49., y: 639., x2: 210., y2: 650. }, "table_cell".into(), None));
    assert!(documents(vec![cells], true, clip).is_ok());
    let mut ruled = page("", RULES);
    ruled.layouts_mut().truncate(1);
    let bounds = *ruled.cropbox();
    *ruled.layouts_mut()[0].bounding_box_mut() = bounds;
    let frame = [38.979, RULES[2], 505.273, RULES[1]];
    assert!(documents(vec![ruled], true, HashMap::from([(1, frame)])).is_ok());
}

#[test]
fn a_table_detection_without_readable_ink_does_not_validate_a_document() {
    for case in ["blank", "cid", "cid_text", "invisible", "clip_only", "transparent", "occluded", "outside"] {
        let mut page = body_only("table");
        for ch in page.ungrouped_characters_mut() {
            edit_ink(ch, |payload| {
                use babeldoc_ir::SourceRenderMode;
                let LayoutParserCharacterPayload::SourceGlyph { decode, render_mode, visibility, visual_bbox, .. } = payload;
                match case {
                    "blank" => *decode = UnicodeDecodeStatus::Decoded { text: " ".into() },
                    "cid" => *decode = UnicodeDecodeStatus::FallbackCid { cid: 88 },
                    "cid_text" => *decode = UnicodeDecodeStatus::Decoded { text: "(cid:88)".into() },
                    "invisible" => *render_mode = SourceRenderMode::Invisible,
                    "clip_only" => *render_mode = SourceRenderMode::ClipOnly,
                    "transparent" => visibility.ca_zero = true,
                    "occluded" => visibility.occluded_by_bg = true,
                    "outside" => { visual_bbox.y -= 200.; visual_bbox.y2 -= 200.; }
                    _ => unreachable!(),
                }
            });
        }
        assert!(matches!(document(page, true), Err(StageError::ExtractText(_))), "{case}");
    }
}

#[test]
fn empty_paragraph_exception_respects_the_table_switch_and_display_math() {
    assert!(matches!(document(body_only("table"), false), Err(StageError::ExtractText(_))));
    assert!(matches!(document(body_only("figure"), true), Err(StageError::ExtractText(_))));
    assert!(!find(body_only("table_cell"), false).paragraphs().is_empty());
    assert!(find(body_only("isolate_formula"), false).paragraphs().is_empty());
}

#[test]
fn preserved_algorithm_replays_the_ruled_header_and_body_as_source_glyphs() {
    let source = page(TITLE, RULES);
    let raw = source.ungrouped_characters().clone();
    let result = find(source, true);
    assert!(result.paragraphs().is_empty(), "the table header would still be sent for translation");
    assert_eq!(result.ungrouped_characters().len(), raw.len());
    for (original, glyph) in raw.iter().zip(result.ungrouped_characters()) {
        assert_eq!(glyph.render_order(), original.render_order());
        assert_eq!(glyph.bounding_box(), original.bounding_box());
        assert!(matches!(glyph.payload(), ParagraphFinderCharacterPayload::SourceGlyph { .. }));
    }
}

#[test]
fn a_rule_cutting_through_the_ink_does_not_split_a_title() {
    // The line intersects only the ascender of the f glyph.
    let result = find(page(TITLE, &[674., 662.852, 599.855]), true);
    let header = result.paragraphs().iter().find(|p| matches!(p.origin(),
        ParagraphOrigin::DocumentText { layout_id: LayoutId(2), .. })).unwrap();
    let text = header.unicode().as_deref().unwrap().replace(' ', "");
    assert_eq!(text, TITLE.replace(' ', ""));
}

fn assert_header_is_translatable(source: LayoutParserIrPage) {
    let result = find(source, true);
    assert!(result.paragraphs().iter().any(|p| matches!(p.origin(),
        ParagraphOrigin::DocumentText { layout_id: LayoutId(2), .. })));
}

#[test]
fn independently_detected_ruled_rows_follow_geometry_across_languages_and_labels() {
    for (label, heading) in [
        ("title", "Mean values for each region"), ("title_hybrid", "各年度降水量"),
        ("paragraph_title", "Échantillons"), ("plain text", "Operating conditions"),
        ("text", "材料成分"), ("paragraph_hybrid", "ΔT (K)"), ("fallback_line", "Validación"),
    ] {
        let mut source = fixture(1, heading, RULES, 0.65, (160., -75.), |curves| curves.reverse());
        source.layouts_mut()[1].set_class_name(label.into());
        let count = source.ungrouped_characters().len();
        let result = find(source, true);
        assert!(result.paragraphs().is_empty(), "{label} {heading}");
        assert_eq!(result.ungrouped_characters().len(), count);
    }
}

#[test]
fn external_captions_and_unrelated_titles_stay_translatable() {
    for label in ["table_caption", "caption", "table_footnote", "footnote"] {
        let mut external = page("Table 1: Accuracy", RULES);
        external.layouts_mut()[1].set_class_name(label.into());
        assert_header_is_translatable(external);
    }
    let mut other_column = page(TITLE, RULES);
    other_column.layouts_mut()[0].bounding_box_mut().x = 335.;
    for source in [other_column, page("3.5. Extrapolation results", &RULES[1..]),
        page("Methods and materials", &[699., 662.852, 599.855]), page(TITLE, &RULES[..1]),
        page(TITLE, &[676.525, 659., 599.855])] {
        assert_header_is_translatable(source);
    }
}

fn edit_ink(ch: &mut LayoutParserCharacter, edit: impl FnOnce(&mut LayoutParserCharacterPayload)) {
    let mut payload = ch.payload().clone();
    edit(&mut payload);
    *ch = LayoutParserCharacter::new(*ch.link_anchor_id(), *ch.horizontal_aspect(), *ch.style(),
        *ch.bounding_box(), ch.render_order().clone(), *ch.advance(), *ch.vertical(), *ch.scale(),
        *ch.is_debug_overlay(), payload);
}

#[test]
fn a_glyph_straddling_the_detection_edge_prevents_partial_preservation() {
    let mut source = page("Measurements", RULES);
    // A raised glyph can still be assigned to the row by its overlapping ink,
    // even when its center lies above both the detection and the table rule.
    edit_ink(&mut source.ungrouped_characters_mut()[0], |payload| {
        let LayoutParserCharacterPayload::SourceGlyph { visual_bbox, .. } = payload;
        visual_bbox.y = 673.;
        visual_bbox.y2 = 682.;
    });
    assert_header_is_translatable(source);
}

#[test]
fn hidden_or_foreign_body_glyphs_are_not_evidence_for_preserving_a_header() {
    for foreign in [false, true] {
        let mut source = page("Measurements", RULES);
        for ch in source.ungrouped_characters_mut().iter_mut().filter(|c| c.bounding_box().y < 664.) {
            edit_ink(ch, |payload| {
                let LayoutParserCharacterPayload::SourceGlyph { visibility, scope, .. } = payload;
                if foreign {
                    *scope = RenderScope::FormXobject { xobj_id: babeldoc_ir::XobjId(7) };
                } else {
                    visibility.ca_zero = true;
                }
            });
        }
        assert_header_is_translatable(source);
    }
}

#[test]
fn a_header_pair_alone_does_not_prove_table_ownership() {
    assert_header_is_translatable(page(TITLE, &RULES[..2]));
    assert_header_is_translatable(page(TITLE, &[676.525, 662.852, 565.]));
    let mut no_body = page(TITLE, RULES);
    no_body.ungrouped_characters_mut().retain(|ch| ch.bounding_box().y > 664.);
    assert_header_is_translatable(no_body);
}

#[test]
fn matching_rules_must_share_both_endpoints_and_render_scope() {
    for i in 0..3 {
        let shifted = fixture(1, TITLE, RULES, 1., (0., 0.), |lines| {
            let mut b = *lines[i].bounding_box();
            b.x2 -= 10.;
            lines[i] = rule(b, RenderScope::PageMainStream, i);
        });
        assert_header_is_translatable(shifted);
        let other_scope = fixture(1, TITLE, RULES, 1., (0., 0.), |lines| {
            let scope = RenderScope::FormXobject { xobj_id: babeldoc_ir::XobjId(7) };
            lines[i] = rule(*lines[i].bounding_box(), scope, i);
        });
        assert_header_is_translatable(other_scope);
    }
}

#[test]
fn ruled_algorithms_outside_preserved_tables_keep_their_titles_and_steps() {
    for (number, preserve) in [(1, true), (3, true), (2, false)] {
        let mut source = page(&format!("Algorithm {number}: Extrapolation"), RULES);
        if preserve {
            source.layouts_mut()[0].set_class_name("plain text".into());
        }
        let result = find(source, preserve);
        let text = result.paragraphs().iter().filter_map(|p| p.unicode().as_deref()).collect::<String>();
        assert!(text.contains("Algorithm") && text.contains("Input") && text.contains("minimizing"), "{text}");
    }
}
