use super::*;
use lopdf::dictionary;

// Minimal, hand-built Type1C font with .notdef and one anonymous glyph. Its
// Type 2 charstring draws 600 x 60 bars at x=100 and y=120,320 (800 advance).
const BARS: &[u8] = &[
    1, 0, 4, 1, 0, 1, 1, 1, 9, 84, 101, 115, 116, 66, 97, 114, 115, 0, 1, 1, 1, 8, 180, 15, 183,
    17, 139, 213, 18, 0, 1, 1, 1, 6, 46, 48, 52, 50, 48, 0, 0, 0, 1, 135, 0, 2, 1, 1, 2, 25, 14,
    249, 180, 239, 247, 12, 21, 248, 236, 199, 252, 236, 6, 139, 247, 32, 21, 248, 236, 199, 252,
    236, 6, 14,
];

fn font(program: &[u8], differences: &[(i64, &str)], cmap: Option<&str>) -> FontBackend {
    let mut doc = Document::new();
    let file = doc.add_object(Stream::new(
        dictionary! {"Subtype" => "Type1C"},
        program.to_vec(),
    ));
    let diff = differences
        .iter()
        .flat_map(|&(code, name)| {
            [
                Object::Integer(code),
                Object::Name(name.as_bytes().to_vec()),
            ]
        })
        .collect();
    let mut spec = dictionary! {
        "Subtype" => "Type1", "BaseFont" => "SUBSET+TestBars",
        "FontDescriptor" => dictionary! { "FontFile3" => file },
        "Encoding" => dictionary! { "Differences" => Object::Array(diff) },
    };
    if let Some(cmap) = cmap {
        let stream = doc.add_object(Stream::new(Dictionary::new(), cmap.as_bytes().to_vec()));
        spec.set("ToUnicode", stream);
    }
    FontBackend::from_object(&doc, &Object::Dictionary(spec)).unwrap()
}

#[test]
fn recovers_anonymous_equal_after_subsetting_and_reencoding() {
    let mut renamed = BARS.to_vec();
    renamed[9..17].copy_from_slice(b"NewNames");
    renamed[34..39].copy_from_slice(b".9174");
    for (program, glyph) in [(BARS, ".0420"), (&renamed[..], ".9174")] {
        let f = font(program, &[(1, glyph), (17, glyph), (31, glyph)], None);
        for code in [1, 17, 31] {
            assert_eq!(f.unicode(code).as_deref(), Some("="), "{glyph} at {code}");
        }
        assert_eq!(f.unicode(2), None);
    }
}

#[test]
fn existing_mappings_take_priority_over_anonymous_outlines() {
    let f = font(
        BARS,
        &[
            (1, ".0420"),
            (2, ".0420"),
            (3, ".0420"),
            (4, ".0420"),
            (5, "uni03BC"),
            (65, "A"),
            (65, ".0420"),
        ],
        Some("1 beginbfchar\n<01> <03BC>\nendbfchar\n1 beginbfrange\n<02> <03> <2264>\nendbfrange"),
    );
    for (code, text) in [(1, "μ"), (2, "≤"), (3, "≥"), (4, "="), (5, "μ"), (65, "A")] {
        assert_eq!(f.unicode(code).as_deref(), Some(text), "code {code}");
    }
}

#[test]
fn ignores_missing_malformed_or_superseded_glyphs() {
    let f = font(
        BARS,
        &[
            (1, ".0420"),
            (1, ".9999"),
            (2, ".notdef"),
            (-1, ".0420"),
            (256, ".0420"),
        ],
        None,
    );
    for code in [0, 1, 2, 256] {
        assert_eq!(f.unicode(code), None);
    }
    for bytes in [&BARS[..20], &[]] {
        assert_eq!(font(bytes, &[(1, ".0420")], None).unicode(1), None);
    }
}

#[test]
fn rejects_offset_uneven_or_overlapping_bars_with_the_same_glyph_name() {
    // Type 2 operands for the second rmoveto and hlineto, respectively.
    for (index, value) in [(63, 169), (64, 251), (69, 229), (68, 220)] {
        let mut changed = BARS.to_vec();
        changed[index] = value;
        assert_eq!(
            font(&changed, &[(1, ".0420")], None).unicode(1),
            None,
            "byte {index}"
        );
    }
}

#[test]
fn explicit_glyph_selection_supersedes_only_the_base_encoding() {
    let f = font(
        BARS,
        &[(65, ".0420"), (66, ".0420"), (67, ".0999")],
        Some("1 beginbfchar\n<42> <0042>\nendbfchar"),
    );
    assert_eq!(f.unicode(65).as_deref(), Some("="));
    assert_eq!(f.unicode(66).as_deref(), Some("B"));
    assert_eq!(f.unicode(67).as_deref(), Some("C"));
}

#[test]
fn rounding_can_change_stroke_thickness_by_one_font_unit() {
    let mut program = BARS.to_vec();
    program[69] += 1;
    assert_eq!(
        font(&program, &[(1, ".0420")], None).unicode(1).as_deref(),
        Some("=")
    );
}

#[test]
fn separately_painted_strokes_are_not_plain_equals() {
    let mut doc = Document::new();
    let file = doc.add_object(Stream::new(
        dictionary! {"Subtype" => "Type1C"},
        BARS.to_vec(),
    ));
    let font = doc.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "SUBSET+TestBars",
        "FontDescriptor" => dictionary! {"FontFile3" => file},
        "FirstChar" => 1, "LastChar" => 1, "Widths" => vec![800.into()],
        "Encoding" => dictionary! {"Differences" => vec![1.into(), Object::Name(b".0420".to_vec())]},
    });
    let pages = doc.new_object_id();
    // Slash, plain sign, third bar, short underline, unrelated table rule,
    // then a larger version of the same underlined glyph on the next line.
    let content = doc.add_object(Stream::new(Dictionary::new(),
        b"103 101 m 113 109 l S BT /F 20 Tf 100 100 Td <01> Tj 30 0 Td <01> Tj 30 0 Td <01> Tj \
          /F 13 Tf 30 0 Td <01> Tj 30 0 Td <01> Tj ET 162 105 m 174 105 l S \
          191.3 98 m 199.1 98 l S 210 98 m 248 98 l S \
          BT /F 20 Tf 100 50 Td <01> Tj ET 102 46.5 m 114 46.5 l S".to_vec()));
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages, "Contents" => content,
        "MediaBox" => vec![0.into(), 0.into(), 250.into(), 200.into()],
        "Resources" => dictionary! {"Font" => dictionary! {"F" => font}},
    });
    doc.objects.insert(
        pages,
        Object::Dictionary(
            dictionary! {"Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1},
        ),
    );
    let root = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages});
    doc.trailer.set("Root", root);
    let parsed =
        crate::parse_loaded(doc, crate::Config::default(), &mut crate::NoObserver).unwrap();
    assert_eq!(parsed.page_text[0], ["(cid:1)", "=", "(cid:1)", "(cid:1)", "=", "(cid:1)"]);
}

#[test]
fn nested_forms_use_page_coordinates_for_strokes_but_local_font_mappings() {
    let mut doc = Document::new();
    let file = doc.add_object(Stream::new(
        dictionary! {"Subtype" => "Type1C"}, BARS.to_vec(),
    ));
    let mut spec = dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "SUBSET+TestBars",
        "FontDescriptor" => dictionary! {"FontFile3" => file},
        "FirstChar" => 17, "LastChar" => 17, "Widths" => vec![800.into()],
        "Encoding" => dictionary! {"Differences" => vec![17.into(), Object::Name(b".0420".to_vec())]},
    };
    let anonymous = doc.add_object(spec.clone());
    let cmap = doc.add_object(Stream::new(
        Dictionary::new(), b"1 beginbfchar\n<11> <03BC>\nendbfchar".to_vec(),
    ));
    spec.set("ToUnicode", cmap);
    let explicit = doc.add_object(spec);
    let form = |resources: Dictionary, ops: &[u8]| Stream::new(dictionary! {
        "Type" => "XObject", "Subtype" => "Form", "Resources" => resources,
        "BBox" => vec![0.into(), 0.into(), 80.into(), 40.into()],
    }, ops.to_vec());
    let inner = doc.add_object(form(
        dictionary! {"Font" => dictionary! {"F" => anonymous}},
        b"BT /F 20 Tf 10 10 Td <11> Tj ET",
    ));
    let outer = doc.add_object(form(
        dictionary! {"XObject" => dictionary! {"Inner" => inner}},
        b"q /Inner Do Q q 1 0 0 1 30 0 cm /Inner Do Q",
    ));
    // Page slash hits only the first invocation of the inner form. The page's
    // own /F has the very same code and outline, with an authoritative mapping.
    let ops = b"q 1 0 0 1 90 90 cm /Outer Do Q 103 101 m 113 109 l S \
                BT /F 20 Tf 160 100 Td <11> Tj ET 163 101 m 173 109 l S";
    let stream = doc.add_object(Stream::new(Dictionary::new(), ops.to_vec()));
    let pages = doc.new_object_id();
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages, "Contents" => stream,
        "MediaBox" => vec![0.into(), 0.into(), 250.into(), 200.into()],
        "Resources" => dictionary! {
            "Font" => dictionary! {"F" => explicit}, "XObject" => dictionary! {"Outer" => outer},
        },
    });
    doc.objects.insert(pages, Object::Dictionary(dictionary! {
        "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
    }));
    let root = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages});
    doc.trailer.set("Root", root);
    let parsed = crate::parse_loaded(doc, crate::Config::default(), &mut crate::NoObserver).unwrap();
    assert_eq!(parsed.page_text[0], ["(cid:17)", "=", "μ"]);
}
