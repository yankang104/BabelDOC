use babeldoc_ir::{
    BoundingBox, CharacterStyle, ClipPool, CurveCtmPool, DebugId, FontId, FontPool, FontResource,
    FontStyleFlags, FormulaPool, FormulaReport, GraphicOpPool, GraphicStatePool, LayoutId,
    PageNumber, PageObjectId, PageOcrSignals, ParagraphId, ParagraphLayoutRole, ParagraphOcrState,
    ParagraphOrigin, ParagraphTranslationOutcome, ParagraphTypesettingOutcome, PassthroughReason,
    RenderOrder, RenderScope, SourceRenderMode, SourceVisibilitySignals, StylePool,
    UnicodeDecodeStatus, WriterCharacter, WriterCharacterPayload, WriterIrDocument, WriterIrPage,
    WriterParagraph, WriterParagraphContent, push_absent_graphic_state,
};
use babeldoc_writer_core::{BuildOptions, build_page_output};

fn bounds(x: f64, y: f64, x2: f64, y2: f64) -> BoundingBox {
    BoundingBox { x, y, x2, y2 }
}

fn source_document(decode: UnicodeDecodeStatus, inferred_equals: Option<Vec<u32>>) -> WriterIrDocument {
    let glyph_box = bounds(70.0, 90.0, 75.0, 100.0);
    let cropbox = bounds(20.0, 30.0, 320.0, 430.0);
    let mut graphic_states = GraphicStatePool::new();
    let graphic_state = push_absent_graphic_state(&mut graphic_states);
    let mut fonts = FontPool::new();
    let font_id = fonts.push(FontResource {
        id: FontId(0),
        source_key: "F1".into(),
        name: "F1".into(),
        encoding_length: 1,
        font_subtype: Some("Type1".into()),
        type3_em_height: None,
        inferred_equals,
        style_flags: FontStyleFlags {
            bold: None,
            italic: None,
            monospace: None,
            serif: None,
        },
        xref_id: None,
    });
    let mut styles = StylePool::new();
    let style = styles.push(CharacterStyle {
        graphic_state,
        font_key: Some("F1".into()),
        font_size: Some(10.0),
    });
    let glyph = WriterCharacter::new(
        Some(0),
        None,
        style,
        glyph_box,
        RenderOrder::Original { order: 0, sub: 0 },
        5.0,
        false,
        None,
        false,
        WriterCharacterPayload::SourceGlyph {
            cid: 2,
            decode,
            visual_bbox: glyph_box,
            scope: RenderScope::PageMainStream,
            render_mode: SourceRenderMode::Fill,
            visibility: SourceVisibilitySignals::default(),
        },
    );
    let paragraph = WriterParagraph::new(
        vec![-1],
        ParagraphId(1),
        ParagraphOrigin::DocumentText {
            debug_id: DebugId("link-geometry".into()),
            layout_id: LayoutId(0),
            layout_role: ParagraphLayoutRole::LlmBody,
            raw_layout_label: "text".into(),
        },
        Some(glyph_box),
        Some(glyph_box),
        Some(style),
        vec![WriterParagraphContent::RenderedCharacter { value: glyph }],
        RenderScope::PageMainStream,
        Some("2".into()),
        None,
        ParagraphOcrState::VisibleVector,
        None,
        ParagraphTranslationOutcome::Passthrough {
            reason: PassthroughReason::ReturnedUnchanged,
            formulas: FormulaReport::empty(),
        },
        ParagraphTypesettingOutcome::PassthroughPreserved,
    );
    let page = WriterIrPage::new(
        PageNumber(2),
        PageObjectId(1),
        cropbox,
        PageOcrSignals::default(),
        Vec::new(),
        vec![font_id],
        styles,
        FormulaPool::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![paragraph],
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    WriterIrDocument::new(
        vec![page],
        vec![PageObjectId(1)],
        graphic_states,
        fonts,
        CurveCtmPool::new(),
        GraphicOpPool::new(),
        ClipPool::new(),
    )
}

#[test]
fn link_and_destination_on_the_same_drawn_glyph_follow_the_page_matrix() {
    let document = source_document(UnicodeDecodeStatus::Decoded { text: "2".into() }, None);
    let page = &document.pages()[0];

    let result = build_page_output(
        &document,
        page,
        &BuildOptions {
            track_links: true,
            ..Default::default()
        },
    )
    .unwrap();

    assert_eq!(
        result.link_boxes,
        [
            (2, 0, 50.0, 60.0, 55.0, 70.0),
            (2, -1, 50.0, 60.0, 55.0, 70.0),
        ]
    );
}

#[test]
fn only_confirmed_outline_replays_supply_replacement_text() {
    let decoded = |s: &str| UnicodeDecodeStatus::Decoded { text: s.into() };
    for (decode, candidates, expected) in [
        (decoded("="), Some(vec![2]), true),
        (decoded("="), None, false),
        (decoded("="), Some(vec![3]), false),
        (decoded("μ"), Some(vec![2]), false),
        (UnicodeDecodeStatus::FallbackCid { cid: 2 }, Some(vec![2]), false),
    ] {
        let doc = source_document(decode, candidates);
        for merge_text_blocks in [false, true] {
            let output = build_page_output(&doc, &doc.pages()[0], &BuildOptions {
                merge_text_blocks, ..Default::default()
            }).unwrap();
            assert_eq!(output.sole_equal_fonts.get("F1").copied(), expected.then_some(2));
            let text = String::from_utf8(output.stream).unwrap();
            assert!(text.contains("<02> Tj"), "{text}");
            assert_eq!(text.contains("/ActualText <FEFF003D>"), expected, "{text}");
            assert_eq!(text.matches("BDC").count(), usize::from(expected));
            assert_eq!(text.matches("EMC").count(), usize::from(expected));
        }
    }
}
