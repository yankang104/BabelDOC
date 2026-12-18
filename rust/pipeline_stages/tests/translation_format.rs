use babeldoc_pipeline_stages::translation::llm_only::{
    ParagraphFacts, batch_json, interpret_response, plan_batches, render_batch_prompt,
};
use babeldoc_pipeline_stages::translation::ordinary::{TranslateInput, parse_output};

#[test]
fn academic_guidance_is_shared_by_batch_and_single_translation() {
    use babeldoc_pipeline_stages::translation::ordinary::{render_prompt, role_block};

    let role = role_block(None, "zh-CN");
    let text = "The association may not be causal.";
    let json = batch_json(&[(text.into(), None, None, vec![])], false);
    let batch = render_batch_prompt(&role, "zh-CN", &json, text, None, None, &[]);
    let single = render_prompt(&role, "zh-CN", "", "", text);
    for prompt in [batch, single] {
        assert!(prompt.starts_with("Use natural zh-CN phrasing and academic style for scholarly text."));
        assert!(prompt.contains("Choose terms by field and context."));
        assert!(prompt.contains("Preserve logical relationships, negation and degrees of certainty."));
        assert!(prompt.contains(text));
    }
    let custom = "Use a conversational style.\nFollow all rules strictly.";
    assert_eq!(role_block(Some(custom), "fr"), custom);
    assert_eq!(role_block(Some("Use a conversational style."), "fr"), custom);
}

#[test]
fn terminology_uses_context_and_keeps_user_glossary_priority() {
    use babeldoc_pipeline_stages::translation::{
        glossary::{Glossary, GlossaryEntry},
        term_extraction::{TermTracking, plan_page},
    };

    let facts = [ParagraphFacts {
        debug_id: Some("p1".into()),
        unicode: Some("Keywords: statistical power, confidence intervals, CI".into()),
        ..Default::default()
    }];
    let entry = GlossaryEntry::new("statistical power", "puissance statistique");
    let glossary = Glossary::new("custom", vec![entry]).unwrap();
    let mut tracking = TermTracking { page: vec![Default::default()] };
    let (batches, skipped) = plan_page(0, &facts, "fr", &[glossary], &mut tracking);
    assert_eq!((batches.len(), skipped), (1, 0));
    let prompt = &batches[0].prompt;
    assert!(prompt.contains("Resolve ambiguity by field and context."));
    assert_eq!(prompt.matches("Translate each concept consistently.").count(), 1);
    assert!(prompt.contains("Keep standard acronyms unchanged"));
    assert!(prompt.contains("Use exact reference glossary translations"));
    assert!(prompt.contains("statistical power → puissance statistique"));
    assert!(prompt.contains("conventional fr translation"));
}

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
        ("journal_masthead_label", "journal homepage:"),
        ("page_header", "Contents lists available at ScienceDirect"),
        (
            "plain text",
            "The article body remains eligible for translation.",
        ),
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
            vec![],
        ),
        (
            "wavelength, the M-type fiber is easier to obtain FT beam".into(),
            Some("cross_column_body:0:continuation".into()),
            None,
            vec![],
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
        (
            "title",
            "An improved tandem neural network for nanophotonics",
            true,
        ),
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

    assert!(
        !submitted.contains(&2),
        "the byline has an independent request"
    );
    assert!(
        !submitted.contains(&3),
        "preserve the affiliation alongside the byline"
    );
    assert!(
        submitted.contains(&5),
        "ordinary prose with commas should still be translated"
    );
}

#[test]
fn byline_marker_can_contain_a_separator_without_changing_the_link_or_duplicate_names() {
    use babeldoc_pipeline_stages::translation::{
        author_names::{detect, reconstruct},
        ordinary::{FormulaInput, InputPlaceholder},
    };
    let page: Vec<_> = [
        "New perspectives on ice",
        "Jo Lane [2], Jo Lane a,†",
        "North Coast University",
    ]
    .into_iter()
    .enumerate()
    .map(|(i, text)| ParagraphFacts {
        debug_id: Some(i.to_string()),
        unicode: Some(text.into()),
        layout_label: Some("plain text".into()),
        title: i == 0,
        ..Default::default()
    })
    .collect();
    let input = TranslateInput {
        text: "Jo Lane {v2}Jo Lane a,†".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 2,
            composition_index: 1,
            token: "{v2}".into(),
            pattern: String::new(),
            source_chars: "[2], ".into(),
            hint_source: false,
        })],
        original_tokens: vec![],
    };
    let group = detect(&page, |_| Some(&input)).unwrap();
    let names = &group.rows[0].1;
    assert_eq!(names.len(), 2);
    let row = reconstruct(
        &input.text,
        names,
        &["甲甲".into(), "乙乙".into()],
        &Default::default(),
    )
    .unwrap();
    assert_eq!(row.text, "甲甲 {v2}乙乙 a,†");
    assert!(!row.unresolved);
}

#[test]
fn single_byline_requires_a_run_strictly_below_85_percent_of_the_largest_size() {
    use babeldoc_ir::{
        BoundingBox, CharacterStyle, GraphicStateId, StylePool, StylesAndFormulasParagraphContent,
        StylesAndFormulasStyledSourceText,
    };
    use babeldoc_pipeline_stages::translation::{
        author_names::detect, llm_only::byline_typography,
    };

    for (marker, expected) in [(8.0, true), (8.5, false)] {
        let mut styles = StylePool::new();
        let content = [Some(marker), None, Some(10.0)].map(|font_size| {
            let style = styles.push(CharacterStyle {
                graphic_state: GraphicStateId(0),
                font_key: None,
                font_size,
            });
            let bounds = BoundingBox {
                x: 0.,
                y: 0.,
                x2: 10.,
                y2: 10.,
            };
            StylesAndFormulasParagraphContent::StyledSourceText {
                value: StylesAndFormulasStyledSourceText::new(false, bounds, style, vec![]),
            }
        });
        let (font_size, has_superscript) = byline_typography(&content, &styles);
        assert_eq!(font_size, Some(10.0));
        let page = [
            ParagraphFacts {
                title: true,
                unicode: Some("Coastal ecosystems".into()),
                ..Default::default()
            },
            ParagraphFacts {
                debug_id: Some("person".into()),
                unicode: Some("Nora Bell a".into()),
                layout_label: Some("plain text".into()),
                font_size,
                has_superscript,
                ..Default::default()
            },
        ];
        assert_eq!(
            detect(&page, |_| None).is_some(),
            expected,
            "marker size {marker}"
        );
    }
}

#[test]
fn byline_accepts_a_single_person_but_not_prose_or_contact_information() {
    use babeldoc_pipeline_stages::translation::author_names::detect;
    for (text, expected) in [
        ("R. Álvarez-Soto", true),
        ("A. Reed studies", false),
        ("Case Study, Methods Overview", false),
        ("Contact Name <mail@example.test>", false),
    ] {
        let page: Vec<_> = [
            "REGIONAL CLIMATE VARIATIONS",
            text,
            "North Coast University",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, text)| ParagraphFacts {
            debug_id: Some(i.to_string()),
            unicode: Some(text.into()),
            layout_label: Some("plain text".into()),
            title: i == 0,
            ..Default::default()
        })
        .collect();
        assert_eq!(detect(&page, |_| None).is_some(), expected, "{text}");
    }
}

#[test]
fn auto_glossary_ignores_author_echoes_but_keeps_manual_terms_and_acronyms() {
    use babeldoc_pipeline_stages::{
        runtime::shared_context::SharedContextRoot,
        translation::glossary::{Glossary, GlossaryEntry},
    };
    let user = Glossary::new("custom", vec![GlossaryEntry::new("Jo Reed", "Jo Reed")]).unwrap();
    let root = SharedContextRoot::new(vec![user]);
    for (key, value) in [
        ("Jo Reed", "Jo Reed"),
        ("R. Lane", "R. Lane"),
        ("R. Lane", "莱恩"),
        ("Nora Dale", "NORA DALE"),
        ("CJK", "CJK"),
    ] {
        root.add_raw_extracted_term_pair(key.into(), value.into());
    }
    root.finalize_auto_extracted_glossary().unwrap();
    root.ignore_author_echoes(["Jo Reed", "R. Lane", "Nora Dale"]);
    let terms = root.get_glossaries_for_translation(true);
    assert_eq!(terms[0].entries, [GlossaryEntry::new("Jo Reed", "Jo Reed")]);
    assert_eq!(
        terms[1].entries,
        [
            GlossaryEntry::new("R. Lane", "莱恩"),
            GlossaryEntry::new("CJK", "CJK")
        ]
    );
    root.add_raw_extracted_term_pair("Nora Dale".into(), "Nora Dale".into());
    root.finalize_auto_extracted_glossary().unwrap();
    assert_eq!(
        root.auto_extracted_glossary().unwrap().entries,
        terms[1].entries
    );
}

#[test]
fn author_continuations_and_markers_do_not_leak_into_body_batches() {
    let page: Vec<_> = [
        ("title", "A survey of forest ecosystems and biodiversity"),
        ("plain text", "A.-B. Reed a,*, Lynn Pike b,"),
        ("plain text", "Maya Bell a,c,† and Jo Finch b"),
        ("plain text", "School of Biology, North Valley University"),
        (
            "plain text",
            "The study, which surveyed forest ecosystems, lasted two years.",
        ),
        (
            "reference_entry:1:0",
            "A. Bell, L. Pike, Journal of Forestry",
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (label, text))| ParagraphFacts {
        debug_id: Some(i.to_string()),
        unicode: Some(text.into()),
        layout_label: Some(label.into()),
        title: label == "title",
        ..Default::default()
    })
    .collect();
    let ids: Vec<_> = plan_batches(&[page], 1)
        .into_iter()
        .flat_map(|b| b.paragraphs.into_iter().map(|p| p.index))
        .collect();
    assert_eq!(ids, [0, 4]);
}

#[test]
fn garbage_output_is_rejected_for_measurement_placeholders() {
    let input = TranslateInput {
        text: "Resistance is {v1} [21–23].".into(),
        placeholders: vec![
            babeldoc_pipeline_stages::translation::ordinary::InputPlaceholder::Formula(
                babeldoc_pipeline_stages::translation::ordinary::FormulaInput {
                    id: 1,
                    composition_index: 0,
                    token: "{v1}".into(),
                    pattern: String::new(),
                    source_chars: "50 kΩ".into(),
                    hint_source: true,
                },
            ),
        ],
        original_tokens: vec![],
    };
    for output in [
        "Resistance is {v1}.",
        "1",
        "测量结果为 40 V。",
        ".........................",
        "  ",
    ] {
        if output == "Resistance is {v1}." {
            assert!(parse_output(&input, output).is_some());
        } else {
            assert!(parse_output(&input, output).is_none(), "{output}");
        }
    }
}

#[test]
fn local_objects_follow_their_markers_in_translated_order() {
    use babeldoc_pipeline_stages::translation::ordinary::{
        FormulaInput, InputPlaceholder, ParsedPart,
    };
    let input = TranslateInput {
        text: "A {v1} and B {v2}.".into(),
        placeholders: ["99.63%", "89.63%"]
            .into_iter()
            .enumerate()
            .map(|(i, value)| {
                let id = i as i64 + 1;
                InputPlaceholder::Formula(FormulaInput {
                    id,
                    composition_index: i,
                    token: format!("{{v{id}}}"),
                    pattern: String::new(),
                    source_chars: value.into(),
                    hint_source: true,
                })
            })
            .collect(),
        original_tokens: vec![],
    };
    assert_eq!(
        parse_output(&input, "{v2} 和 {v1}"),
        Some(vec![
            ParsedPart::Formula {
                composition_index: 1
            },
            ParsedPart::Text(" 和 ".into()),
            ParsedPart::Formula {
                composition_index: 0
            },
        ])
    );
    assert!(parse_output(&input, "仅有 {v1}").is_none());
}

#[test]
fn values_are_exposed_for_measurements_only() {
    let values = vec![(
        "x {v1} {v2} {v3}".into(),
        Some("plain text".into()),
        None,
        vec![
            ("{v1}".into(), "99.63%".into()),
            ("{v2}".into(), "[21–23]".into()),
            ("{v3}".into(), "Fig. 3".into()),
        ],
    )];
    let json = batch_json(&values, false);
    let items: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(items[0]["values"]["{v1}"], "99.63%");
    assert!(!json.contains("[21–23]"));
    assert!(!json.contains("Fig. 3"));
    let prompt = render_batch_prompt("", "Chinese", &json, "", None, None, &[]);
    assert!(prompt.contains("values maps each placeholder to the text it replaces."));
    assert!(prompt.contains("After reordering clauses, a placeholder carrying a measurement"));
}

#[test]
fn caption_and_citation_markers_are_not_extra_measurements() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder};
    let input = TranslateInput {
        text: "Fig. {v1} Efficiency {v2} [{v3}]".into(),
        placeholders: ["7.", "99.63%", "12"]
            .into_iter()
            .enumerate()
            .map(|(i, value)| InputPlaceholder::Formula(FormulaInput {
                id: i as i64 + 1,
                composition_index: i,
                token: format!("{{v{}}}", i + 1),
                pattern: String::new(),
                source_chars: value.into(),
                hint_source: true,
            }))
            .collect(),
        original_tokens: vec![],
    };
    assert!(parse_output(&input, "图 {v1} 效率为 {v2} [{v3}]").is_some());
    assert!(parse_output(&input, "图 {v1} 效率为 {v2} {v2} [{v3}]").is_none());
    assert!(parse_output(&input, "图 {v1} 效率为 {v2} 83% [{v3}]").is_none());
}

#[test]
fn count_words_can_be_written_as_digits_without_relaxing_measurement_checks() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder};
    let mut input = TranslateInput {
        text: "Nineteen holes, two elliptical, four modes at {v1}, group 31.".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 1, composition_index: 0, token: "{v1}".into(), pattern: String::new(),
            source_chars: "1.282 μm".into(), hint_source: true,
        })],
        original_tokens: vec![],
    };
    for valid in ["第31组，19个孔，2个椭圆孔，{v1} 时有4种模式。", "19个孔，两个椭圆孔，四种模式 {v1}，第31组。"] {
        assert!(parse_output(&input, valid).is_some(), "{valid}");
    }
    for bad in ["第31组，18个孔 {v1}", "第31组，2个孔，2个纤芯 {v1}", "4种模式 {v1}",
                "第31组，19 μm {v1}", "第31组，4% {v1}", "第31组，19个孔 {v1} {v1}"] {
        assert!(parse_output(&input, bad).is_none(), "{bad}");
    }
    input.text = "Fig. {v1} Four super modes".into();
    assert!(parse_output(&input, "图 {v1} 4种超模").is_some());
    input.text = "Twenty-four modes at {v1}".into();
    assert!(parse_output(&input, "{v1} 时有4种模式").is_none());
}

#[test]
fn reordered_measurements_still_pass() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder};
    let input = TranslateInput {
        text: "at {v1} the efficiency is {v2}".into(),
        placeholders: [(1, "25 °C"), (2, "99.63%")]
            .into_iter()
            .enumerate()
            .map(|(i, (id, value))| {
                InputPlaceholder::Formula(FormulaInput {
                    id,
                    composition_index: i,
                    token: format!("{{v{id}}}"),
                    pattern: String::new(),
                    source_chars: value.into(),
                    hint_source: true,
                })
            })
            .collect(),
        original_tokens: vec![],
    };
    assert!(parse_output(&input, "效率为 {v2}（{v1}）").is_some());
}

#[test]
fn tampered_or_dropped_measurement_fails() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder};
    let input = TranslateInput {
        text: "{v1} and {v2}".into(),
        placeholders: [(1, "99.63%"), (2, "25 °C")]
            .into_iter()
            .enumerate()
            .map(|(i, (id, value))| {
                InputPlaceholder::Formula(FormulaInput {
                    id,
                    composition_index: i,
                    token: format!("{{v{id}}}"),
                    pattern: String::new(),
                    source_chars: value.into(),
                    hint_source: true,
                })
            })
            .collect(),
        original_tokens: vec![],
    };
    assert!(parse_output(&input, "{v1} 89.63% and {v2}").is_none());
    assert!(parse_output(&input, "{v1}").is_none());
}

#[test]
fn duplicate_same_token_markers_advance_to_the_next_occurrence() {
    use babeldoc_pipeline_stages::translation::ordinary::{
        FormulaInput, InputPlaceholder, ParsedPart,
    };
    let input = TranslateInput {
        text: "{v1} and {v1}".into(),
        placeholders: [0, 1]
            .into_iter()
            .map(|composition_index| {
                InputPlaceholder::Formula(FormulaInput {
                    id: 1,
                    composition_index,
                    token: "{v1}".into(),
                    pattern: String::new(),
                    source_chars: "99.63%".into(),
                    hint_source: true,
                })
            })
            .collect(),
        original_tokens: vec![],
    };
    assert_eq!(
        parse_output(&input, "{v1} 和 {v1}"),
        Some(vec![
            ParsedPart::Formula {
                composition_index: 0
            },
            ParsedPart::Text(" 和 ".into()),
            ParsedPart::Formula {
                composition_index: 1
            },
        ])
    );
}

#[test]
fn rich_text_is_bound_to_the_local_style_by_its_delimiters() {
    use babeldoc_pipeline_stages::translation::ordinary::{
        InputPlaceholder, ParsedPart, RichInput,
    };
    let input = TranslateInput {
        text: "<b1>Title</b1>".into(),
        placeholders: vec![InputPlaceholder::Rich(RichInput {
            id: 1,
            composition_index: 7,
            left: "<b1>".into(),
            right: "</b1>".into(),
            left_pattern: String::new(),
            right_pattern: String::new(),
            source_text: "Title".into(),
        })],
        original_tokens: vec![],
    };
    assert_eq!(
        parse_output(&input, "<b1>标题</b1>"),
        Some(vec![ParsedPart::Rich {
            composition_index: 7,
            text: "标题".into(),
            matches_source: false,
        }])
    );
    assert!(parse_output(&input, "<b1>标题").is_none());
    assert!(parse_output(&input, "<b1>标题</b1></b1>").is_none());
}

#[test]
fn recover_only_whitespace_styles_attached_to_an_identifiable_object() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder, RichInput};
    let style = |id: i64, source: &str| InputPlaceholder::Rich(RichInput {
        id, composition_index: id as usize, left: format!("<style id='{id}'>"),
        right: "</style>".into(), left_pattern: String::new(), right_pattern: String::new(),
        source_text: source.into(),
    });
    let mut input = TranslateInput {
        text: "Fig. {v1}<style id='2'> </style>Test samples".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 1, composition_index: 1, token: "{v1}".into(), pattern: String::new(),
            source_chars: "4.".into(), hint_source: true,
        }), style(2, "   ")],
        original_tokens: vec![],
    };
    let expected = parse_output(&input, "图 {v1}<style id='2'> </style>测试样本").unwrap();
    for output in ["图 {v1}测试样本", "图 {v1} 测试样本"] {
        assert_eq!(parse_output(&input, output), Some(expected.clone()));
    }
    for bad in ["图 测试样本", "图 {v1}</style>测试样本", "图 {v1}<style id='2'>测试样本",
                "图 {v1}<style id='3'> </style>测试样本"] {
        assert!(parse_output(&input, bad).is_none(), "{bad}");
    }
    input.text = "<style id='1'>.1784</style><style id='2'> </style><style id='3'> </style><style id='4'>(2014).</style>".into();
    input.placeholders = vec![style(1, ".1784"), style(2, " "), style(3, " "), style(4, "(2014).")];
    let expected = parse_output(&input, &input.text).unwrap();
    assert_eq!(parse_output(&input, "<style id='1'>.1784</style><style id='4'>(2014).</style>"), Some(expected));
    assert!(parse_output(&input, "<style id='1'>.1784</style> (2014).").is_none());
    input.text = "Heading <style id='2'> </style>Title".into();
    input.placeholders = vec![style(2, " ")];
    assert!(parse_output(&input, "标题").is_none());
}

#[test]
fn bind_an_unambiguous_decimal_literal_back_to_its_source_glyphs() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder};
    let mut input = TranslateInput {
        text: "Creative Commons Attribution {v1}International License".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 1, composition_index: 3, token: "{v1}".into(), pattern: String::new(),
            source_chars: "4.0".into(), hint_source: true,
        })],
        original_tokens: vec![],
    };
    let expected = parse_output(&input, "署名 {v1} 国际许可").unwrap();
    assert_eq!(parse_output(&input, "署名 4.0 国际许可"), Some(expected));
    for bad in ["署名 3.0 国际许可", "署名 4.00 国际许可", "署名 14.0 国际许可", "署名 -4.0 国际许可",
                "署名 4.0% 国际许可", "署名 4.0 4.0 国际许可", "署名 4.0 μm 国际许可", "署名 {v2} 4.0 国际许可"] {
        assert!(parse_output(&input, bad).is_none(), "{bad}");
    }
    input.text.push_str(" and 4.0");
    assert!(parse_output(&input, "署名 4.0 国际许可").is_none());
}

#[test]
fn missing_or_ambiguous_ids_leave_only_their_slots_unassigned() {
    for bad in [
        "",
        r#",{"id":1,"input":"a"}"#,
        r#",{"id":1,"output":false}"#,
        r#",{"id":1,"id":1,"output":"a"}"#,
        r#",{"id":1,"output":"a","output":"b"}"#,
        r#",{"id":1,"output":"a"},{"id":1,"output":"b"}"#,
        r#",{"id":"1","output":"a"}"#,
        r#",{"id":999,"output":"a"}"#,
        r#",{"id":-1,"output":"a"}"#,
    ] {
        let reply = format!(r#"[{{"id":2,"output":"右"}},{{"id":0,"output":"左"}}{bad}]"#);
        assert_eq!(
            interpret_response(&reply, 3),
            [Some("左".into()), None, Some("右".into())],
            "{bad}"
        );
    }
    let conflict = r#"[{"id":0,"output":"a"},{"id":1,"id":0,"output":"b"}]"#;
    assert_eq!(interpret_response(conflict, 2), [None, None]);
    assert_eq!(interpret_response("[", 2), [None, None]);
}
