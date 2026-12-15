use babeldoc_pipeline_stages::translation::ordinary::{TranslateInput, parse_output};
use babeldoc_pipeline_stages::translation::llm_only::{
    ParagraphFacts, batch_json, interpret_response, plan_batches, render_batch_prompt,
};

#[test]
fn page_headers_and_abandoned_layout_text_are_not_submitted_for_translation() {
    let paragraphs = ["abandon", "header", "page_header", "plain text"]
        .into_iter()
        .enumerate()
        .map(|(index, label)| ParagraphFacts {
            debug_id: Some(format!("p{index}")),
            unicode: Some(format!("paragraph {index}")),
            layout_label: Some(label.into()),
            ..Default::default()
        })
        .collect::<Vec<_>>();

    let batches = plan_batches(&[paragraphs], 1);
    let submitted = batches
        .iter()
        .flat_map(|batch| batch.paragraphs.iter().map(|paragraph| paragraph.index))
        .collect::<Vec<_>>();

    assert_eq!(submitted, vec![3]);
}

#[test]
fn the_first_page_elsevier_masthead_title_is_submitted_between_its_labels() {
    let first_page = [
        ("journal_masthead_label", "Contents lists available at"),
        ("journal_masthead_title", "Optics Communications"),
        (
            "journal_masthead_label",
            "journal homepage:",
        ),
        ("page_header", "Contents lists available at ScienceDirect"),
        ("plain text", "The article body remains eligible for translation."),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (label, text))| ParagraphFacts {
        debug_id: Some(format!("p{index}")),
        unicode: Some(text.into()),
        layout_label: Some(label.into()),
        ..Default::default()
    })
    .collect::<Vec<_>>();
    let later_page = vec![ParagraphFacts {
        debug_id: Some("p5".into()),
        unicode: Some("Contents lists available at ScienceDirect".into()),
        layout_label: Some("abandon".into()),
        ..Default::default()
    }];

    let submitted = plan_batches(&[first_page, later_page], 1)
        .iter()
        .flat_map(|batch| {
            batch
                .paragraphs
                .iter()
                .map(|paragraph| (paragraph.page, paragraph.index))
        })
        .collect::<Vec<_>>();

    assert_eq!(submitted, vec![(0, 0), (0, 1), (0, 2), (0, 4)]);
}

#[test]
fn cross_column_pair_prompt_translates_the_continuation_as_one_sentence() {
    let values = [
        (
            "For optical fiber design, compared with the Gaussian profile at a certain".into(),
            Some("cross_column_body:0:start".into()),
            None,
        ),
        (
            "wavelength, the M-type fiber is easier to obtain FT beam".into(),
            Some("cross_column_body:0:continuation".into()),
            None,
        ),
    ];
    let json_input = batch_json(&values, false);
    let prompt = render_batch_prompt("", "Chinese", &json_input, "", None, None, &[]);

    assert!(json_input.contains("cross_column_body:0:start"));
    assert!(json_input.contains("cross_column_body:0:continuation"));
    assert!(prompt.contains(
        "Translate each cross-column start/continuation pair as one continuous sentence."
    ));
}

#[test]
fn author_names_after_the_article_title_are_excluded_from_ordinary_body_translation() {
    let paragraphs = [
        ("abandon", "Optics Communications 481 (2021)", false),
        ("title", "An improved tandem neural network for nanophotonics", true),
        (
            "plain text",
            "Xiaopeng Xu, Chonglei Sun, Yu Li∗, Jia Zhao, Junlei Han, Weiping Huang",
            false,
        ),
        (
            "plain text",
            "School of Information Science and Engineering, Shandong University, Qingdao, China",
            false,
        ),
        ("title", "A R T I C L E I N F O", true),
        (
            "plain text",
            "The method, which uses two neural networks, improves the design accuracy.",
            false,
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (label, text, title))| ParagraphFacts {
        debug_id: Some(format!("p{index}")),
        unicode: Some(text.into()),
        layout_label: Some(label.into()),
        title,
        ..Default::default()
    })
    .collect::<Vec<_>>();

    let batches = plan_batches(&[paragraphs], 1);
    let submitted = batches
        .iter()
        .flat_map(|batch| batch.paragraphs.iter().map(|paragraph| paragraph.index))
        .collect::<Vec<_>>();

    assert!(!submitted.contains(&2), "the byline has an independent request");
    assert!(!submitted.contains(&3), "preserve the affiliation alongside the byline");
    assert!(submitted.contains(&5), "ordinary prose with commas should still be translated");
}

#[test]
fn byline_marker_can_contain_a_separator_without_changing_the_link_or_duplicate_names() {
    use babeldoc_pipeline_stages::translation::{author_names::{detect, reconstruct}, ordinary::{FormulaInput, InputPlaceholder}};
    let page: Vec<_> = ["New perspectives on ice", "Jo Lane [2], Jo Lane a,†", "North Coast University"]
        .into_iter().enumerate().map(|(i, text)| ParagraphFacts {
            debug_id: Some(i.to_string()), unicode: Some(text.into()), layout_label: Some("plain text".into()),
            title: i == 0, ..Default::default()
        }).collect();
    let input = TranslateInput {
        text: "Jo Lane {v2}Jo Lane a,†".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 2, composition_index: 1, token: "{v2}".into(), pattern: String::new(),
            source_chars: "[2], ".into(), hint_source: false,
        })], original_tokens: vec![],
    };
    let group = detect(&page, |_| Some(&input)).unwrap();
    let names = &group.rows[0].1;
    assert_eq!(names.len(), 2);
    let row = reconstruct(
        &input.text,
        names,
        &["甲甲".into(), "乙乙".into()],
        &Default::default(),
    ).unwrap();
    assert_eq!(row.text, "甲甲 {v2}乙乙 a,†");
    assert!(!row.unresolved);
}

#[test]
fn single_byline_requires_a_run_strictly_below_85_percent_of_the_largest_size() {
    use babeldoc_ir::{
        BoundingBox, CharacterStyle, GraphicStateId, StylePool,
        StylesAndFormulasParagraphContent, StylesAndFormulasStyledSourceText,
    };
    use babeldoc_pipeline_stages::translation::{author_names::detect, llm_only::byline_typography};

    for (marker, expected) in [(8.0, true), (8.5, false)] {
        let mut styles = StylePool::new();
        let content = [Some(marker), None, Some(10.0)].map(|font_size| {
            let style = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0), font_key: None, font_size,
            });
            let bounds = BoundingBox { x: 0., y: 0., x2: 10., y2: 10. };
            StylesAndFormulasParagraphContent::StyledSourceText {
                value: StylesAndFormulasStyledSourceText::new(false, bounds, style, vec![]),
            }
        });
        let (font_size, has_superscript) = byline_typography(&content, &styles);
        assert_eq!(font_size, Some(10.0));
        let page = [
            ParagraphFacts {
                title: true, unicode: Some("Coastal ecosystems".into()), ..Default::default()
            },
            ParagraphFacts {
                debug_id: Some("person".into()), unicode: Some("Nora Bell a".into()),
                layout_label: Some("plain text".into()), font_size, has_superscript,
                ..Default::default()
            },
        ];
        assert_eq!(detect(&page, |_| None).is_some(), expected, "marker size {marker}");
    }
}

#[test]
fn byline_accepts_a_single_person_but_not_prose_or_contact_information() {
    use babeldoc_pipeline_stages::translation::author_names::detect;
    for (text, expected) in [("R. Álvarez-Soto", true), ("A. Reed studies", false),
        ("Case Study, Methods Overview", false), ("Contact Name <mail@example.test>", false)] {
        let page: Vec<_> = ["REGIONAL CLIMATE VARIATIONS", text, "North Coast University"]
            .into_iter().enumerate().map(|(i, text)| ParagraphFacts {
                debug_id: Some(i.to_string()), unicode: Some(text.into()), layout_label: Some("plain text".into()),
                title: i == 0, ..Default::default()
            }).collect();
        assert_eq!(detect(&page, |_| None).is_some(), expected, "{text}");
    }
}

#[test]
fn auto_glossary_ignores_author_echoes_but_keeps_manual_terms_and_acronyms() {
    use babeldoc_pipeline_stages::{runtime::shared_context::SharedContextRoot,
        translation::glossary::{Glossary, GlossaryEntry}};
    let user = Glossary::new("custom", vec![GlossaryEntry::new("Jo Reed", "Jo Reed")]).unwrap();
    let root = SharedContextRoot::new(vec![user]);
    for (key, value) in [("Jo Reed", "Jo Reed"), ("R. Lane", "R. Lane"),
        ("R. Lane", "莱恩"), ("Nora Dale", "NORA DALE"), ("CJK", "CJK")] {
        root.add_raw_extracted_term_pair(key.into(), value.into());
    }
    root.finalize_auto_extracted_glossary().unwrap();
    root.ignore_author_echoes(["Jo Reed", "R. Lane", "Nora Dale"]);
    let terms = root.get_glossaries_for_translation(true);
    assert_eq!(terms[0].entries, [GlossaryEntry::new("Jo Reed", "Jo Reed")]);
    assert_eq!(terms[1].entries, [GlossaryEntry::new("R. Lane", "莱恩"), GlossaryEntry::new("CJK", "CJK")]);
    root.add_raw_extracted_term_pair("Nora Dale".into(), "Nora Dale".into());
    root.finalize_auto_extracted_glossary().unwrap();
    assert_eq!(root.auto_extracted_glossary().unwrap().entries, terms[1].entries);
}

#[test]
fn author_continuations_and_markers_do_not_leak_into_body_batches() {
    let page: Vec<_> = [
        ("title", "A survey of forest ecosystems and biodiversity"),
        ("plain text", "A.-B. Reed a,*, Lynn Pike b,"),
        ("plain text", "Maya Bell a,c,† and Jo Finch b"),
        ("plain text", "School of Biology, North Valley University"),
        ("plain text", "The study, which surveyed forest ecosystems, lasted two years."),
        ("reference_entry:1:0", "A. Bell, L. Pike, Journal of Forestry"),
    ].into_iter().enumerate().map(|(i, (label, text))| ParagraphFacts {
        debug_id: Some(i.to_string()), unicode: Some(text.into()), layout_label: Some(label.into()),
        title: label == "title", ..Default::default()
    }).collect();
    let ids: Vec<_> = plan_batches(&[page], 1).into_iter()
        .flat_map(|b| b.paragraphs.into_iter().map(|p| p.index)).collect();
    assert_eq!(ids, [0, 4]);
}

#[test]
fn a_translated_reference_can_move_words_across_unchanged_style_boundaries() {
    let input = TranslateInput {
        text: "<ref-part-0><style id='1'>neural</style> <style id='2'>network, J.</style> <style id='3'>Alloys Compd.</style> <ref-0/></ref-part-0>".into(),
        placeholders: vec![], original_tokens: vec![],
    };
    let output = "<ref-part-0><style id='1'>神经网络</style> <style id='2'>，《</style> <style id='3'>合金与化合物杂志》</style> <ref-0/></ref-part-0>";
    assert!(parse_output(&input, output).is_some());
    let missing = "<ref-part-0><style id='1'></style> <style id='2'></style> <style id='3'></style> <ref-0/></ref-part-0>";
    assert!(parse_output(&input, missing).is_none());
}

#[test]
fn marker_validation_rejects_loss_duplicates_and_invented_html_but_allows_formula_reordering() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput,InputPlaceholder};
    let input=TranslateInput {
        text:"A {v1} then {v2}.".into(),
        placeholders:(1..=2).map(|id|InputPlaceholder::Formula(FormulaInput {
            id,composition_index:id as usize,token:format!("{{v{id}}}"),pattern:format!("{{v{id}}}"),
            source_chars:id.to_string(),hint_source:true,
        })).collect(),original_tokens:vec![],
    };
    assert!(parse_output(&input,"甲 {v1} 接着 {v2}。").is_some());
    assert!(parse_output(&input,"甲 {v2} 接着 {v1}。").is_some());
    for broken in ["甲 {v1}。","甲 {v1} {v1} {v2}。","甲 <sup>1</sup> {v1} {v2}。"] {
        assert!(parse_output(&input,broken).is_none(),"{broken}");
    }
}

#[test]
fn empty_unmarked_reply_is_not_a_successful_translation() {
    use babeldoc_ir::{TranslationPath,PassthroughReason,TranslationFailureKind};
    use babeldoc_pipeline_stages::translation::ordinary::classify_passthrough_reason;
    let input=TranslateInput{text:"The source paragraph.".into(),placeholders:vec![],original_tokens:vec![]};
    assert!(parse_output(&input,"").is_none());
    assert!(parse_output(&input," \n\t").is_none());
    assert!(matches!(classify_passthrough_reason(&[],false,TranslationPath::Ordinary),
        Some(PassthroughReason::Failed{failure:TranslationFailureKind::EmptyResponse{..}})));
}

#[test]
fn invalid_ids_only_invalidate_ambiguous_or_missing_items() {
    let inputs = ["Apples are red.".into(), "Oceans are blue.".into()];
    for id in ["-1", "1.5", "true", "\"1\"", "0", "2", "null"] {
        let reply = format!(r#"[{{"id":0,"output":"苹果是红色的。"}},{{"id":{id},"output":"海洋是蓝色的。"}}]"#);
        let result = interpret_response(&reply, &inputs, false);
        let duplicate = id == "0";
        assert_eq!(result.items.len(), usize::from(!duplicate), "{id}");
        assert_eq!(result.fallback_indices, if duplicate { vec![0, 1] } else { vec![1] }, "{id}");
    }
    let reordered = interpret_response(r#"[{"id":1,"output":"海洋是蓝色的。"},{"id":0,"output":"苹果是红色的。"}]"#, &inputs, false);
    assert_eq!(reordered.ok_count, 2);
    assert!(reordered.items.iter().any(|i| i.id == 0 && i.output == "苹果是红色的。"));
}

#[test]
fn missing_outputs_and_short_echoes_only_retry_the_affected_items() {
    let inputs = ["Apples are red.".into(), "Oceans are blue.".into()];
    for field in [r#""input":"Apples are red.""#, r#""output":"Apples are red.""#, r#""output":"  ""#] {
        let reply = format!(r#"[{{"id":0,{field}}},{{"id":1,"output":"海洋是蓝色的。"}}]"#);
        let result = interpret_response(&reply, &inputs, false);
        assert_eq!(result.fallback_indices, vec![0], "{field}");
        assert_eq!(result.ok_count, 1);
    }
    let reply = r#"[{"id":0,"output":"Apples are red."}]"#;
    assert_eq!(interpret_response(reply, &inputs[..1], true).ok_count, 1);
}

#[test]
fn protected_measurements_cannot_swap_between_metrics() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder};
    let input = TranslateInput {
        text: "A {v1}, B {v2} after {v3}.".into(),
        placeholders: ["99.63%", "89.63%", "380 ns"].into_iter().enumerate().map(|(i, value)| {
            let id = i as i64 + 1;
            InputPlaceholder::Formula(FormulaInput {
                id, composition_index: i, token: format!("{{v{id}}}"), pattern: format!("{{v{id}}}"),
                source_chars: value.into(), hint_source: true,
            })
        }).collect(),
        original_tokens: vec![],
    };
    assert!(parse_output(&input, "经过{v3}后，甲为{v1}，乙为{v2}。").is_some());
    assert!(parse_output(&input, "经过{v3}后，甲为{v2}，乙为{v1}。").is_none());
}

#[test]
fn fallback_checks_sign_unit_exponent_and_citation_even_without_markup() {
    let input = TranslateInput { text: "Measured −3.1e-2 mV [21–23].".into(),
        placeholders: vec![], original_tokens: vec![] };
    assert!(parse_output(&input, "测得 -3.1e-2 mV[21–23]。").is_some());
    for text in ["3.1e-2 mV [21–23]", "−3.1e-3 mV [21–23]", "−3.1e-2 V [21–23]", "−3.1e-2 mV [21–24]"] {
        assert!(parse_output(&input, text).is_none(), "{text}");
    }
}

#[test]
fn six_paragraph_batch_keeps_five_good_results_when_one_is_missing_or_damaged() {
    let inputs = vec!["Apples are red.".to_string(); 6];
    let good = [5, 0, 3, 1, 4].map(|id| format!(r#"{{"id":{id},"output":"苹果是红色的。"}}"#)).join(",");
    for bad in ["", r#",{"id":2,"output":""}"#, r#",{"id":2,"output":"错误","output":"正常"}"#,
        r#",{"id":2,"id":2,"output":"译文"}"#, r#",{"id":2,"output":"译文"},{"id":2,"output":"译文"}"#] {
        let result = interpret_response(&format!("[{good}{bad}]"), &inputs, false);
        assert_eq!(result.fallback_indices, [2], "{bad}");
        assert_eq!((result.ok_count, result.fallback_count, result.processed), (5, 1, 6));
    }
    let broken = interpret_response("[", &inputs, false);
    assert_eq!(broken.fallback_count, 6);
    assert_eq!(broken.fallback_indices, [0, 1, 2, 3, 4, 5]);
}

#[test]
fn short_cjk_headings_allow_token_expansion_but_not_runaway_text() {
    let inputs = ["Abstract".into(), "Introduction".into(), "Scope".into()];
    let reply = r#"[{"id":0,"output":"研究内容摘要"},{"id":1,"output":"研究背景与介绍"},{"id":2,"output":"这是一段很长的内容，模型在标题之外编写了许多原文没有的说明文字。"}]"#;
    let result = interpret_response(reply, &inputs, false);
    assert_eq!(result.fallback_indices, [2]);
}

#[test]
fn compound_measurements_cannot_lose_or_change_a_denominator() {
    let input = TranslateInput { text: "Measured 5,100.5 nm/RIU at 140 g / L and 3 ps/nm/km.".into(),
        placeholders: vec![], original_tokens: vec![] };
    let good = "测得5,100.5 nm/RIU，浓度140 g/L和3 ps/nm/km。";
    assert!(parse_output(&input, good).is_some());
    for unit in ["/RIU", "/L", "/km"] {
        assert!(parse_output(&input, &good.replace(unit, "")).is_none(), "{unit}");
    }
}

#[test]
fn resistance_unit_is_checked_alongside_chinese_text() {
    let input = TranslateInput { text: "Resistance is 50 kΩ.".into(),
        placeholders: vec![], original_tokens: vec![] };
    assert!(parse_output(&input, "电阻为50 kΩ。").is_some());
    assert!(parse_output(&input, "电阻为50 Ω。").is_none());
    assert!(parse_output(&input, "电阻为50。").is_none());
}
