use babeldoc_pipeline_stages::translation::{
    ordinary::{TranslateInput, parse_output},
    paragraph_helpers as legacy,
    reference::{
        join_spaced_reference_links_owned, reference_metadata_ranges, reference_parts,
        reference_title_range, unresolved_reference_title,
    },
};

#[test]
fn quoted_reference_titles_exclude_both_quotes_and_the_bibliographic_comma() {
    for (prefix, title, suffix) in [
        ("1. R. F. Cregan, B. J. Mangan, J. C. Knight, T. A. Birks, P. S. J. Russell, P. J. Roberts, and D. C. Allan, “", "Single- Mode Photonic Band Gap Guidance of Light in Air", ",” Science 285(5433), 1537–1539 (1999)."),
        ("6. ( F2 . 0 P1 o4 l) e. t ti, “", "Nested antiresonant nodeless hollow core fiber", ",” Opt. Express 22(20), 23807–23828 (2014)."),
        ("8. F5 20 2. (4 Y 2– u )5 , 6 a 1n1 4d 6( 2 –J0 . 1 1 C 57 5. ) K (. 2n 0i 1g 6h )t, . “", "Negative curvature hollow-core optical fiber", ",” IEEE J. Sel. Top. Quantum Electron."),
        ("14. F. Gérôme, K. Cook, A. K. George, W. J. Wadsworth, and J. C. Knight, “", "Delivery of sub-100fs pulses through 8m of hollow-core fiber using soliton compression", ",” Opt. Express 15(12), 7126–7131 (2007)."),
        ("[5] A. Müller et al., \"", "Measurements of μ, λ and RI₁ at 2.94 μm", "\", Opt. Lett., vol. 4, pp. 2–5, 2024. doi: 10.1234/example."),
        ("J. Zhang, “  ", "Optical fibers: How low can loss go?", "  ”, Journal 12 (2024)."),
    ] {
        let entry = format!("{prefix}{title}{suffix}");
        assert_eq!(reference_title_range(&entry), Some(prefix.len()..prefix.len() + title.len()), "{entry}");
    }
}

#[test]
fn unquoted_titles_need_an_author_boundary_and_a_publication_field() {
    for (entry, title) in [
        ("9. Su C, Liu D, Li Z, Tai Y, Huang Z, Bao W, et al. Ring-in-ring beam shaping based on a 3D nanoprinted microlens on fiber tip. 2024 14th International Symposium on Communication Systems, 2024, p. 351–3. https://doi.org/10.1109/ CSNDSP60683.2024.10636389", "Ring-in-ring beam shaping based on a 3D nanoprinted microlens on fiber tip"),
        ("[27] Lars Mescheder, Michael Oechsle, Michael Niemeyer, Sebastian Nowozin, and Andreas Geiger. Occupancy networks: Learning 3D reconstruction in function space. CVPR, 2019.", "Occupancy networks: Learning 3D reconstruction in function space"),
        ("[1] A. Chen, High-repetition-rate lasers, Optics 12 (2022).", "High-repetition-rate lasers"),
        ("[2] J. P. Brown and L. Campos. Measuring waves in shallow water. Journal, 2020.", "Measuring waves in shallow water"),
        ("3. Puttnam, P. B. J. et al. Data transmission. Optics 12, 14–21 https://doi.org/10.1234/a8 (2024).", "Data transmission"),
        ("[4] Kimura, R.: Numerical weather prediction. Journal of Wind Engineering 90(12), 1403–1414 (2002)", "Numerical weather prediction"),
        ("Smith, J., & Jones, R. (2020). Fiber loss at 1.55 μm. Optics Letters, 45(7), 1–8.", "Fiber loss at 1.55 μm"),
        ("1. Güemes, A.; Fernández-López, A.; Soller, B. Optical Fiber Distributed Sensing—Physical Principles and Applications. Struct. Health Monit. 2010, 9, 233–245.", "Optical Fiber Distributed Sensing—Physical Principles and Applications"),
        ("2. Yan Q, Yingjie Z, Jing Z, et al. Research progress of laser beam shaping technology. Laser & Optoelectronics Progress 2024;61.", "Research progress of laser beam shaping technology"),
        ("[1] Eirikur Agustsson and Radu Timofte. NTIRE 2017 challenge: Dataset and study. CVPR Workshops, 2017.", "NTIRE 2017 challenge: Dataset and study"),
        ("[1] Kurt Hornik, Maxwell Stinchcombe, Halbert White, Multilayer feedforward networks are universal approximators, Neural Netw. 2 (5) (1989) 359–366.", "Multilayer feedforward networks are universal approximators"),
        ("[21] Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization. ICLR, 2015.", "Adam: A method for stochastic optimization"),
        ("[42] Yaqing Wang, Quanming Yao, James T. Kwok, Lionel M. Ni, Generalizing from a few examples: A survey on few-shot learning, ACM Comput. Surv. 53 (3) (2020) 1–34.", "Generalizing from a few examples: A survey on few-shot learning"),
    ] {
        assert_eq!(reference_title_range(entry).map(|range| &entry[range]), Some(title), "{entry}");
    }
}

#[test]
fn multi_sentence_titles_stop_at_the_explicit_in_field_without_crossing_journals() {
    for (authors, title, publication) in [
        ("[34] Shapiro, H.S.: ", "Stefan Bergman’s theory of doubly-orthogonal functions. An operator-theoretic approach", ". In: Proceedings of the Royal Irish Academy. Section A: Mathematical and Physical Sciences, pp. 49–58 (1979). JSTOR"),
        ("[2] A. Chen. ", "How do waves travel? A numerical study. What changes in shallow water?", " In: Coastal Engineering, pp. 20–35 (2024). https://doi.org/10.1234/example"),
        ("[3] Chen, A.: ", "Measuring optical power", ". Optics Letters 45(2), 11–14 (2020). In: Collected Papers (2024)"),
        ("[4] Chen, A.: ", "Measuring optical power", ". Journal of applied optics. In: Collected Papers (2024)"),
        ("[5] Chen, A.: ", "Measuring optical power", ". Applied Optics. In: Collected Papers (2024)"),
        ("[6] Chen, A.: ", "Measuring optical power", ". Opt. Lett. 45, 11–14 (2020). In: Collected Papers (2024)"),
        ("[7] Chen, A.: ", "Measuring optical power", ". A numerical study. In Proceedings of Optics (2024)"),
    ] {
        let entry = format!("{authors}{title}{publication}");
        assert_eq!(reference_title_range(&entry), Some(authors.len()..authors.len() + title.len()), "{entry}");
    }
    assert_eq!(reference_title_range("[8] Chen, A.: Measuring optical power. A numerical study. In: Proceedings."), None);
}

#[test]
fn reference_titles_preserve_author_suffixes_and_compound_names() {
    for (authors, title, publication) in [
        ("37. Zhuang, Y.; Gerald, R.E., II; Huang, J. ", "Fiber optic sensor embedded smart helmet", ". J. Neurosci. Methods 2021, 351, 109073."),
        ("13. Goad, J.H., Jr. ", "Construction and Performance of a Wavemeter", "; SPIE: Bellingham, WA, USA, 1990; p. 360."),
        ("26. Mazilu, M.; Di Falco, A.; de Barros Cordeiro, C.M. ", "Random super-prism wavelength meter", ". Opt. Lett. 2014, 39, 96."),
        ("[8] Cand`es, E.J., Sch ̈afer, A.M., Isgro`, F., R ́ıo, J.F.: ", "Towards a mathematical theory of super-resolution", ". Communications 67(6), 906–956 (2014)"),
        ("[16] Kirchg¨assner, G., Wolters, J., Hassler, U.: ", "Introduction to Modern Time Series Analysis", ", (2012)"),
        ("[27] Sch¨afer, A.M., Zimmermann, H.G.: ", "Recurrent neural networks are universal approximators", ". In: Artificial Neural Networks–ICANN 2006: 16th International Conference, Athens, Greece, September 10-14, 2006. Proceedings, Part I 16, pp. 632–640 (2006). Springer"),
        ("[37] Scho¨nefeld, V.: ", "Spherical harmonics", ". Computer Graphics and Multimedia Group, Technical Note. RWTH Aachen University, Germany, 18 (2005)"),
        ("[4] Chen, A., M¨uller, P.: ", "Measuring optical power", ". Optics 12 (2024). https://doi.org/10.1234/example"),
        ("[70] Maarten V de Hoop, Andrew M Stuart, ", "Convergence rates for learning linear operators", ", 2021, arXiv preprint arXiv:2108.12515."),
        ("[49] Matthias Gelbrich, ", "On a formula for the L2 Wasserstein metric", ", Math. Nachr. 147 (1) (1990) 185–203."),
        ("[42] Kenneth O. Stanley. ", "Compositional pattern producing networks", ". Genetic Programming and Evolvable Machines, 2007."),
        ("[23] Sook-Lei Liew, Kaori L. Ito, Kim, et al. ", "A large, open source dataset", ". Scientific Data, 2018."),
        ("[38] Shunsuke Saito, , Zeng Huang, and Hao Li. ", "PIFu: Pixel-aligned implicit function", ". ICCV, 2019."),
        ("1. Yan S, Yayak A bora, Xu D-X, Andres V M, et al. ", "Deep learning based phase retrieval", ". Optics Express 2025;33:10806–34."),
        ("7. Schroder SE, Yin W, Kristiansen M. ", "Beam Shaping to Control Weld Pool Oscillations", ". In: Laser Symposium, 2024."),
        ("10. Moon JB, Kim N, Han GW, Kim JW. ", "Generation of a quasi-Bessel beam", ". Applied Optics 2024;22:901–10."),
        ("23. Galka L. ", "Optimized deep isolation forest", ". Pattern Recognition Letters 2025;197:88–94."),
    ] {
        let entry = format!("{authors}{title}{publication}");
        assert_eq!(reference_title_range(&entry), Some(authors.len()..authors.len() + title.len()), "{entry}");
    }
}

#[test]
fn reference_titles_end_before_preprints_books_and_online_publications() {
    for (authors, title, publication) in [
        ("[6] Chenxi Wu, Min Zhu, Lu Lu, ", "A comprehensive study of adaptive sampling", ", 2022, arXiv preprint arXiv:2207.10289."),
        ("[26] Xuhui Meng, Ling Guo, ", "Uncertainty quantification: Methods, metrics, and comparisons", ", 2022, arXiv preprint arXiv:2201.07766."),
        ("[32] Xin-Yang Liu, Hao Sun, ", "Predicting parametric spatiotemporal dynamics", ", 2022, http://dx.doi.org/10.48550/ARXIV.2205.03990, arXiv preprint arXiv:2205.03990."),
        ("[53] Trevor Hastie, Robert Tibshirani, ", "The Elements of Statistical Learning: Data Mining, Inference, and Prediction", ", vol. 2, Springer, 2009."),
        ("[36] B ́erard, P.H.: ", "Spectral Geometry: Direct and Inverse Problems", " vol. 1207. Springer, Berlin, Germany (2006)"),
        ("[16] Kirchg ̈assner, G., Wolters, J.: ", "Introduction to Modern Time Series Analysis", ", (2012)"),
        ("[39] MASON, J., HANDSCOMB, D.: ", "Chebyshev Polynomials", " (2003)"),
        ("[44] Martin J. Wainwright. ", "Reproducing Kernel Hilbert Spaces", ", page 383–415. Cambridge University Press, 2019."),
        ("[17] LeCun, Y., Bengio, Y.: ", "Deep learning", ". nature 521(7553), 436–444 (2015)"),
        ("[44] Weisstein, E.W.: ", "Associated Legendre polynomial", ". https://mathworld. wolfram. com/ (2011)"),
        ("[8] James Bradbury, and Skye Wanderman-Milne. ", "JAX: composable transformations of Python+NumPy programs", ", 2018. http://github.com/google/jax."),
        ("[15] David Ha. ", "Generating abstract patterns with tensorflow", ". blog.otoro.net, 2016. https://blog.otoro.net/"),
    ] {
        let entry = format!("{authors}{title}{publication}");
        assert_eq!(reference_title_range(&entry), Some(authors.len()..authors.len() + title.len()), "{entry}");
    }
}

#[test]
fn reference_review_distinguishes_uncertain_titles_from_standalone_metadata() {
    for entry in [
        "[12] A. Chen, Optical methods, Part II, Journal 9 (2024).",
        "[2] A. Brown. Paper title. 2024 12:50–80.",
        "[4] A. Chen, “Unfinished title, Journal, 2020.",
    ] {
        assert!(reference_title_range(entry).is_none(), "{entry}");
        assert!(unresolved_reference_title(entry), "{entry}");
    }
    for entry in [
        "", "[4]", "2024", "https://doi.org/10.1063/5.0283179", "[1] Smith, A.",
        "[2] A. Chen, Optics 12 (2022).", "[3] A. Chen, Optics Letters, vol. 4, pp. 1–2, 2021.",
        "[14] A. Chen. Journal of Optical Science, vol. 2, 2024.",
        "[15] M¨uller, P.: Journal of Optical Science (2024)",
        "[16] Sch¨afer, A.M.: Recurrent neural networks. doi: 10.1234/example.",
        "[17] Scho¨ nefeld, V.: Spherical harmonics. Technical Note 18 (2005)",
        "[28] Michael Dawson-Haggerty et al. trimesh, 2019. https://trimsh.org/.",
        "[6] A. Chen, “https://doi.org/10.1234/example,” Optics 12 (2022).",
        "[8] A. Chen, A. Jones, B. White, et al.", "Optical Engineering 24 (2022) 3–9.",
        "[3] Chin, A.; Gerald, R.E., II; Huang, J. Opt. Lett. 2014, 39, 96.",
        "[5] Chen, A.: Optical Engineering 24(3) (2021)",
        "[6] A. Chen, Optical Engineering 24 (2021), 22–38.",
        "[7] A. Chen. Journal of Optical Science, 2021. https://example.org/.",
        "[9] Chen, A.: Transactions on Image Processing (2019)",
        "[10] Brown, B., IV; Garcia, P. Optical Engineering 24, 12–18 (2022).",
    ] {
        assert!(reference_title_range(entry).is_none(), "{entry}");
        assert!(!unresolved_reference_title(entry), "{entry}");
    }
}

#[test]
fn uncertain_or_combined_references_send_no_text() {
    for entry in [
        "[28] Michael Dawson-Haggerty et al. trimesh, 2019. https://trimsh.org/.",
        "[2] A. Brown. Paper title. 2024 12:50–80.",
        "", "References", "[1]", "[1] Smith, A.", "Supplementary materials. Research notes.",
        "[2] A. Chen, Optics 12 (2022).", "[3] A. Chen, Optics Letters, vol. 4, pp. 1–2, 2021.",
        "[4] A. Chen, “Unfinished title, Journal, 2020.", "[5] A. Chen, “”, Optics 12 (2022).",
        "[6] A. Chen, “https://doi.org/10.1234/example,” Optics 12 (2022).",
        "[7] A. Chen, “One title,” Optics 12 (2022). [8] B. Li, “Another title,” Nature, 2023.",
        "[9] A. Chen. One title. Optics 12 (2022). [10] B. Li. Another title. Nature, 2023.",
        "[11] A. Chen, “A paper,” “An ambiguous second field,” 2024.",
        "1. A. Chen. One title. Optics 2021. 2. B. Li. Another title. Nature 2023.",
        "[12] A. Chen, Optical methods, Part II, Journal 9 (2024).",
        "[13] A. Chen, P. van der Meer Jr., Measuring optical power, Science 12 (2024).",
        "[14] A. Chen. Journal of Optical Science, vol. 2, 2024.",
    ] {
        assert_eq!(reference_title_range(entry), None, "{entry}");
    }
}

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
