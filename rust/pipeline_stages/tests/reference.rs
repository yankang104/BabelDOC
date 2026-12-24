use babeldoc_pipeline_stages::translation::{
    ordinary::{TranslateInput, parse_output},
    paragraph_helpers as legacy,
    reference::{
        join_spaced_reference_links_owned, reference_metadata_ranges, reference_parts,
    },
};

#[test]
fn inline_identifiers_keep_panel_and_citation_digits_without_freezing_the_label() {
    let text = "See Fig. 3(c), [28] and [3–5, 8]. A DOI (10.1234/test(a)).";
    let fields: Vec<_> = babeldoc_pipeline_stages::translation::reference::inline_references(text)
        .map(|item| (item.label.map(|r| &text[r]), &text[item.identifier])).collect();
    assert_eq!(fields, [(Some("Fig."), "3(c)"), (None, "[28]"), (None, "[3–5, 8]"), (None, "10.1234/test(a)")]);
    let caption = "Fig. 2. Transmission spectrum.";
    let item = babeldoc_pipeline_stages::translation::reference::inline_references(caption).next().unwrap();
    assert_eq!(&caption[item.identifier], "2.");
}
#[test]
fn bibliography_quantities_keep_their_units_and_decimal_parts() {
    let title = "Transmission over 96km, 40 km, 0.5 km, 1–20 km and 100Gbit/s at 25-km intervals";
    let fields: Vec<_> = reference_metadata_ranges(title)
        .into_iter().map(|r| &title[r]).collect();
    assert_eq!(fields, ["96km", "40 km", "0.5 km", "1–20 km", "100Gbit/s", "25-km"]);
}

#[test]
fn bibliography_author_names_can_contain_masked_glyph_anchors() {
    let source = "[8] Cand        es, E.J., Fernandez-Granda, C.: Towards a mathematical theory of superresolution.";
    let fields: Vec<_> = reference_metadata_ranges(source)
        .into_iter()
        .map(|range| &source[range])
        .collect();
    assert_eq!(fields, ["[8] Cand        es, E.J., Fernandez-Granda, C."]);
}

#[test]
fn bibliography_initials_and_surnames_stop_before_the_unquoted_title() {
    for authors in [
        "[12] E. Stone, J. P. Brown, and L. Campos.",
        "            A.-L. Fu and S. van Dijk.",
        "S. Moreno-Díaz et al.",
        "J. Blake.",
    ] {
        let entry = format!("{authors} Measuring waves in shallow water. Journal, 2020.");
        let fields: Vec<_> = reference_metadata_ranges(&entry)
            .into_iter().map(|range| &entry[range]).collect();
        assert_eq!(fields, [authors, "2020"]);
    }
    assert!(reference_metadata_ranges("Supplementary materials. Research notes.").is_empty());
}

#[test]
fn bibliography_keeps_complete_dates_in_one_field() {
    for date in ["28 September 2015", "1 May 2022", "September 28, 2015", "12–14 Feb. 2023", "November 2019", "Jun.2024"] {
        let source = format!("Annual meeting, Brazil, {date}; p. 96343Z.");
        let fields: Vec<_> = reference_metadata_ranges(&source).into_iter().map(|range| &source[range]).collect();
        assert_eq!(fields, [date, "p. 96343Z"]);
    }
}

#[test]
fn bibliography_keeps_the_dot_in_a_paper_code_suffix_after_a_glyph_anchor() {
    let source = "Conference, paper          .7.11. Proceedings, 2024.";
    let fields: Vec<_> = reference_metadata_ranges(source)
        .into_iter().map(|range| &source[range]).collect();
    assert_eq!(fields, [".7.11", "2024"]);
}

#[test]
fn bibliography_author_names_with_masked_diacritics_stay_protected() {
    let authors = "Apicella, A., Donnarumma, F., Isgro             , F., Prevete, R.";
    let entry = format!("{authors}: A survey on modern trainable activation functions. Neural Networks 138, 14–32 (2021)");
    let fields: Vec<_> = reference_metadata_ranges(&entry)
        .into_iter().map(|range| &entry[range]).collect();
    assert_eq!(fields.first(), Some(&authors));
    assert!(fields.contains(&"2021"));
}

#[test]
fn bibliography_preserves_year_suffixes_article_codes_and_volume_series() {
    for (source, expected) in [
        ("Seasonal change. Journal 12, e4827 (2019b).", vec!["12", "e4827", "2019b"]),
        ("Growth rates. Journal B71-A, 8–12 (2020a, 2020c).", vec!["B71-A", "8–12", "2020a", "2020c"]),
        ("Imaging. Proceedings 24, 83412Q–1–83412Q–6.", vec!["24", "83412Q–1–83412Q–6"]),
        ("Title. Journal, Art. no. 76543R, 2024.", vec!["Art. no. 76543R", "2024"]),
        ("Title. Journal, vol. B71-A, Art. no. e143.", vec!["vol. B71-A", "Art. no. e143"]),
        ("Paper. Journal vol.9,no.4, Apr.2020, Art. no.00318.", vec!["vol.9", "no.4", "Apr.2020", "Art. no.00318"]),
        ("Second paper. J. Soc., pp.35–38, Sept.2021b.", vec!["pp.35–38", "Sept.2021b"]),
        ("The slope may change in May. See Fig. 6.", vec!["6"]),
        ("Compare 2DNet and 3d imaging at the 11th edition of 3DV.", vec![]),
    ] {
        let fields: Vec<_> = reference_metadata_ranges(source).into_iter().map(|range| &source[range]).collect();
        assert_eq!(fields, expected, "{source}");
    }
}

#[test]
fn unchanged_reference_links_reuse_the_input_buffer() {
    for source in [
        "J. Zhang. Measurement of μ. https://doi.org/10.1234/example (2026).",
        "No URL or DOI in this entry.",
        "Incomplete URL: h t t p : / / l o c a l h o s t (2026).",
    ] {
        let mut input = String::with_capacity(512);
        input.push_str(source);
        let pointer = input.as_ptr();
        let normalized = join_spaced_reference_links_owned(input);
        assert_eq!(normalized, source);
        assert_eq!(normalized.as_ptr(), pointer, "copied {source:?}");
        assert_eq!(normalized.capacity(), 512);
    }
}

#[test]
fn bibliography_metadata_matches_ieee_and_nature_entries() {
    for (source, author, doi) in [
        (
            "3. Puttnam, P. B. J. et al. Data transmission. Optics 12, 14–21 https://doi.org/10.1234/a8 (2024).",
            "3. Puttnam, P. B. J. et al.",
            "https://doi.org/10.1234/a8",
        ),
        (
            "[3] J. van Weerdenburg et al., “Dispersion estimation,” Optics, vol. 12, pp. 14–21, 2024, doi: 10.1234/a8.",
            "[3] J. van Weerdenburg et al.",
            "doi: 10.1234/a8.",
        ),
    ] {
        let fields: Vec<_> = reference_metadata_ranges(source)
            .into_iter()
            .map(|range| &source[range])
            .collect();
        assert_eq!(fields.first(), Some(&author));
        assert!(fields.contains(&doi));
        assert!(fields.contains(&"2024"));
    }
}

#[test]
fn bibliography_link_joins_discretionary_gaps_without_eating_following_fields() {
    let input = "Opt. Express. 18, 13250. h t t p s : / / d o i . o r g / 1 0 . 1 3 6 4 / O E . 1 8 . 0 1 3 2 5 0 (2010).";
    let title = join_spaced_reference_links_owned(input.to_owned());
    assert_eq!(
        title,
        "Opt. Express. 18, 13250. https://doi.org/10.1364/OE.18.013250 (2010)."
    );
    let field = reference_metadata_ranges(&title)
        .into_iter()
        .last()
        .unwrap();
    assert_eq!(&title[field], "2010");
    assert_eq!(
        legacy::join_spaced_reference_links(
            "h t t p s : / / d o i . o r g / 1 0 . 1 3 6 4 / E C O C . Th . 3 6 (2010).",
        ),
        "https://doi.org/10.1364/ECOC.Th.36 (2010)."
    );
}

#[test]
fn bibliography_fragments_require_consecutive_paired_markers() {
    assert_eq!(
        reference_parts(" <ref-part-0>标题</ref-part-0>\n<ref-part-1> DOI </ref-part-1> "),
        Some(vec!["标题", " DOI "]),
    );
    for malformed in [
        "译文：<ref-part-0>标题</ref-part-0>",
        "<ref-part-0>标题</ref-part-0><ref-part-2>DOI</ref-part-2>",
        "<ref-part-0>标题</ref-part-1>",
        "<ref-part-0>标题</ref-part-0>trailing text",
    ] {
        assert_eq!(reference_parts(malformed), None, "{malformed}");
    }
    assert_eq!(
        legacy::reference_parts("<ref-part-0>标题</ref-part-0>"),
        Some(vec!["标题"]),
    );
    assert_eq!(legacy::reference_metadata_ranges("[1]"), vec![0..3]);
}

#[test]
fn ordinary_text_parser_leaves_bibliography_fragments_for_local_expansion() {
    use babeldoc_pipeline_stages::translation::ordinary::ParsedPart;
    let input = TranslateInput {
        text: "<ref-part-0><ref-0/> Paper title</ref-part-0>".into(),
        placeholders: Vec::new(),
        original_tokens: Vec::new(),
    };
    let output = "<ref-part-0><ref-0/></ref-part-0>";
    assert_eq!(parse_output(&input, output), Some(vec![ParsedPart::Text(output.into())]));
}
