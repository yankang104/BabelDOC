use babeldoc_pipeline_stages::translation::llm_only::{
    ParagraphFacts, RequestRow, batch_json, interpret_response, plan_batches, render_batch_prompt,
};
use babeldoc_pipeline_stages::translation::ordinary::{TranslateInput, parse_output, render_prompt};

fn row(text: &str, layout: Option<&str>) -> RequestRow {
    RequestRow {
        input: text.into(), layout_label: layout.map(str::to_owned), math_context: None,
    }
}

#[test]
fn reading_degree_and_following_sentence_have_distinct_owners() {
    use babeldoc_pipeline_stages::translation::passage::plan_body_passage;
    let input = TranslateInput {
        text: "She received the Ph.D. degree in optical engineering. She now studies lasers.".into(),
        placeholders: vec![], original_tokens: vec![],
    };
    let items = plan_body_passage(&[&input], false, false, true);
    assert_eq!(items.iter().map(|v| v.input.text.as_str()).collect::<Vec<_>>(), [
        "She received the Ph.D. degree in optical engineering.", "She now studies lasers.",
    ]);
}

#[test]
fn reading_styled_initials_do_not_separate_the_example_from_its_subject() {
    use babeldoc_pipeline_stages::translation::{ordinary::{InputPlaceholder, RichInput}, passage::plan_body_passage};
    let marked = "We use natural images (<i>e</i>.<b>g</b>. the pixels of a photograph).";
    let input = TranslateInput {
        text: format!("{marked} The samples remain independent."),
        placeholders: [("i", "e"), ("b", "g")].into_iter().enumerate().map(|(i, (tag, value))| {
            InputPlaceholder::Rich(RichInput {
                id: i as i64, composition_index: i, left: format!("<{tag}>"), right: format!("</{tag}>"),
                left_pattern: String::new(), right_pattern: String::new(), source_text: value.to_owned(),
            })
        }).collect(), original_tokens: vec![],
    };
    let items = plan_body_passage(&[&input], false, false, true);
    assert_eq!(items[0].input.text, marked);
    assert_eq!(items[0].input.placeholders, input.placeholders);
    assert_eq!(items[1].input.text, "The samples remain independent.");
}

#[test]
fn reading_short_conclusion_is_a_separate_request_without_detaching_caption_numbers() {
    use babeldoc_pipeline_stages::translation::passage::plan_body_passage;
    let input = TranslateInput {
        text: "Fig. 2. The new method converges. It fails. We disagree.".into(),
        placeholders: vec![], original_tokens: vec![],
    };
    let planned = plan_body_passage(&[&input], false, false, true);
    assert_eq!(planned.iter().map(|item| item.input.text.as_str()).collect::<Vec<_>>(),
        ["Fig. 2. The new method converges.", "It fails.", "We disagree."]);
    assert_eq!(plan_body_passage(&[&input], false, false, false).len(), 1);
}

#[test]
fn reading_complete_short_sentences_keep_caption_labels_and_abbreviations() {
    use babeldoc_pipeline_stages::translation::passage::plan_body_passage;
    for (source, expected) in [
        ("Fig. 4b. It works! We agree.", vec!["Fig. 4b. It works!", "We agree."]),
        ("Table IV. Results follow. I agree.", vec!["Table IV. Results follow.", "I agree."]),
        ("She earned a Ph.D. degree. We agree.", vec!["She earned a Ph.D. degree.", "We agree."]),
        ("We use i.i.d. Gaussian noise. It persists.", vec!["We use i.i.d. Gaussian noise.", "It persists."]),
        ("The new method converges. We expect", vec!["The new method converges. We expect"]),
        ("The new method converges. An example.", vec!["The new method converges. An example."]),
    ] {
        let input = TranslateInput { text: source.into(), placeholders: vec![], original_tokens: vec![] };
        let items = plan_body_passage(&[&input], false, false, true);
        assert_eq!(items.iter().map(|item| item.input.text.as_str()).collect::<Vec<_>>(), expected, "{source}");
        let restored = items.iter().map(|item| &source[item.sources[0].range.clone()]).collect::<String>();
        assert_eq!(restored, source);
    }
}

#[test]
fn reading_planner_keeps_page_neighbours_independent_and_references_together() {
    use babeldoc_pipeline_stages::translation::llm_only::{plan_body_batches, plan_body_requests};
    let fact = |source: &str, label: &str| ParagraphFacts {
        debug_id: Some(source.into()), unicode: Some(source.into()), layout_label: Some(label.into()), ..Default::default()
    };
    let pages = vec![
        vec![fact("The pressure remains stable.", "plain text"), fact("The instrument is ready.", "plain text")],
        vec![fact("We repeat the experiment.", "plain text"), fact("First citation.", "reference_entry:3:1"),
            fact("Second citation.", "reference_entry:3:2")],
    ];
    let planned = plan_body_requests(&pages, 1, None, |id| id.page == 0 || id.index == 0);
    assert_eq!(planned.iter().map(|batch| batch.paragraphs.len()).collect::<Vec<_>>(), [1, 1, 1, 2]);
    assert!(planned.iter().all(|batch| !batch.joined));
    assert!(plan_body_batches(&pages, 1, None).iter().any(|batch| batch.paragraphs.len() > 1));
    let continuation = vec![vec![fact("The result depends on", "plain text")], vec![fact("the applied pressure.", "plain text")]];
    let joined = plan_body_requests(&continuation, 1, None, |_| true);
    assert_eq!(joined.len(), 1);
    assert!(joined[0].joined);
    assert_eq!(joined[0].paragraphs.len(), 2);
}

#[test]
fn reading_short_generated_loop_does_not_consume_a_caption() {
    use babeldoc_pipeline_stages::translation::ordinary::generated_loop;
    assert!(generated_loop("A comparison of the fitted curves.", &format!("曲线对比{}。", "帽子".repeat(9))));
    assert!(!generated_loop("Go go go go go go go go go!", &"前进".repeat(9)));
    assert!(!generated_loop("The sequence is periodic.", &"01".repeat(15)));
    assert!(!generated_loop("Eight test points.", &"甲、".repeat(4)));
}

#[test]
fn reading_an_isolated_reply_cannot_take_the_first_slot_of_a_foreign_batch() {
    let swapped = r#"[{"id":0,"output":"站点记录气温。"},{"id":1,"output":"研究组重复测量。"}]"#;
    assert_eq!(interpret_response(swapped, 1), [None]);
    let reversed = r#"[{"id":1,"output":"站点记录气温。"},{"id":0,"output":"研究组重复测量。"}]"#;
    assert_eq!(interpret_response(reversed, 2), [Some("研究组重复测量。".into()), Some("站点记录气温。".into())]);
    assert_eq!(interpret_response(r#"{"id":0,"output":"研究组重复测量。"}"#, 1), [Some("研究组重复测量。".into())]);
}

#[test]
fn display_equations_stay_out_of_requests_and_the_batch_budget() {
    use babeldoc_pipeline_stages::translation::{math_request::context_tokens, token_count::count_tokens};

    let context = serde_json::json!({
        "equations": [{"label": "(21)", "lines": ["u = v + w".repeat(44)]}],
        "variables": {"v": "initial speed ".repeat(120)},
    });
    let text = "Use Equation (21).";
    let mut related = row(text, Some("plain text"));
    related.math_context = Some(context.clone());
    let serialized = batch_json(&[related, row("Independent sentence.", None)]);
    let items: serde_json::Value = serde_json::from_str(&serialized).unwrap();
    let visible = serde_json::json!({"variables":context["variables"]});
    assert_eq!(items[0]["math_context"], visible);
    assert!(items[1].get("math_context").is_none());
    assert_eq!(context_tokens(Some(&context)), context_tokens(Some(&visible)));
    let mut local = row(text, None);
    local.math_context = Some(serde_json::json!({"equations":context["equations"]}));
    assert_eq!(context_tokens(local.math_context.as_ref()), 0);
    assert!(!batch_json(&[local]).contains("math_context"));
    let paragraph = |index: usize, source: &str, math_tokens| ParagraphFacts {
        debug_id: Some(index.to_string()), unicode: Some(source.into()),
        layout_label: Some("plain text".into()), math_tokens, ..Default::default()
    };
    let math_tokens = context_tokens(Some(&context));
    let paragraphs = vec![
        paragraph(1, "Reported results follow.", 0),
        paragraph(2, text, math_tokens),
        paragraph(3, "Independent sentence.", 0),
    ];
    let planned = plan_batches(&[paragraphs.clone()], 1);
    assert_eq!(planned.len(), 3);
    assert_eq!(planned[1].token_count, math_tokens + count_tokens(text));
    assert_eq!(planned[1].paragraphs[0].index, 1);
    let individual_pages = paragraphs.into_iter().map(|paragraph| vec![paragraph]).collect::<Vec<_>>();
    assert_eq!(plan_batches(&individual_pages, 1).len(), 3);
}

#[test]
fn returned_read_only_fields_leave_the_corresponding_reply_unassigned() {
    let reply = r#"[{"id":0,"output":"左"},{"id":1,"output":"右","math_context":{"inline":{"v5":"U"}}}]"#;
    assert_eq!(interpret_response(reply, 2), [Some("左".into()), None]);
}

#[test]
fn academic_guidance_is_shared_by_batch_and_single_translation() {
    use babeldoc_pipeline_stages::translation::ordinary::role_block;

    let role = role_block(None, "zh-CN");
    let text = "The association may not be causal.";
    let json = batch_json(&[row(text, None)]);
    let batch = render_batch_prompt(&role, "zh-CN", &json, text, None, None, &[], false);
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
fn cross_column_prompt_receives_one_complete_sentence() {
    let sentence = "For optical fiber design, the M-type fiber is easier to obtain at this wavelength.";
    let json_input = batch_json(&[row(sentence, Some("cross_column_sentence"))]);
    let prompt = render_batch_prompt("", "Chinese", &json_input, "", None, None, &[], false);
    assert_eq!(json_input.matches("\"id\"").count(), 1);
    assert!(prompt.contains(sentence));
    assert!(!prompt.contains("start/continuation"));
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
            composition_range: 1..2,
            token: "{v2}".into(),
            pattern: String::new(),
            source_chars: "[2], ".into(),
            is_list_marker: false,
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
                    composition_range: 0..1,
                    token: "{v1}".into(),
                    pattern: String::new(),
                    source_chars: "50 kΩ".into(),
                    is_list_marker: false,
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
                    composition_range: i..i + 1,
                    token: format!("{{v{id}}}"),
                    pattern: String::new(),
                    source_chars: value.into(),
                    is_list_marker: false,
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
fn list_markers_and_leading_measurements_keep_distinct_roles() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder, OutputError, try_parse_output};
    let mut input = TranslateInput {
        text: "{v1} Inspect the sample".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 1, composition_range: 0..1, token: "{v1}".into(), pattern: String::new(),
            source_chars: "(iv)".into(), is_list_marker: true,
        })],
        original_tokens: vec![],
    };
    assert_eq!(try_parse_output(&input, "检查样品{v1}").unwrap().0, "{v1} 检查样品");
    assert_eq!(try_parse_output(&input, "检查样品"), Err(OutputError::MissingFormula));
    assert_eq!(try_parse_output(&input, "检查{v1}样品{v1}"), Err(OutputError::DuplicateMarker));
    let InputPlaceholder::Formula(formula) = &mut input.placeholders[0] else { unreachable!() };
    formula.is_list_marker = false;
    formula.source_chars = "2.5 mm".into();
    assert_eq!(try_parse_output(&input, "检查样品{v1}").unwrap().0, "检查样品{v1}");
}

#[test]
fn only_prose_counts_when_distinguishing_titles_from_markup_and_acronyms() {
    use babeldoc_pipeline_stages::translation::ordinary::{OutputError, unchanged_output};
    for source in ["References", "<style id='7'>Methods</style>", "DATA AVAILABILITY", "{v7} Compare"] {
        let unchanged = Some(OutputError::Unchanged { has_words: true });
        assert_eq!(unchanged_output(source, source), unchanged);
        assert_eq!(unchanged_output(source, &format!("{source}。")), unchanged);
        assert_eq!(unchanged_output(source, "研究方法"), None);
    }
    for source in ["LIDAR", "<style id='3'>DNA</style>", "{v7}", r#"<f id="7">2.5 mm</f>"#,
                   r#"<f id="8">formula image</f>"#, "<b3>0.5</b3>", "x = y", "DNA 序列"] {
        assert_eq!(unchanged_output(source, source), Some(OutputError::Unchanged { has_words: false }));
        assert_eq!(unchanged_output(source, &format!("{source}。")), None);
    }
}

#[test]
fn list_item_keeps_its_marker_and_shows_only_the_quantity() {
    let values = vec![row(r#"{v1} x <f id="2">99.63%</f> {v3} {v4}"#, Some("list_item"))];
    let json = batch_json(&values);
    let items: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(items[0], serde_json::json!({"id": 0, "input": values[0].input, "layout_label": "list_item"}));
    let prompt = render_batch_prompt("", "Chinese", &json, "", None, None, &[], true);
    assert!(prompt.contains("Keep each list item separate."));
    assert_eq!(prompt.matches("99.63%").count(), 1);
}

#[test]
fn plain_prose_does_not_carry_formula_instructions() {
    for source in ["Preserve complete sentences.", "Enter the literal {7:4}."] {
        let json = batch_json(&[row(source, Some("plain text"))]);
        for prompt in [render_batch_prompt("", "zh", &json, source, None, None, &[], false),
                       render_prompt("", "zh", "", "", source)] {
            assert!(!prompt.contains("math_context"));
            assert!(!prompt.contains("{id:original value}"));
            assert!(!prompt.contains(r#"<f id="2">RI₁</f>"#));
            assert_eq!(prompt.matches(source).count(), 1);
        }
    }
}

#[test]
fn batch_and_single_send_only_one_marked_sentence() {
    let input = concat!(
        r#"<style id='1'>An input layer</style> (<f id="1">9</f> nodes), <f id="2">4</f> hidden layers "#,
        r#"(<f id="3">50</f> nodes in each layer) and an output layer (<f id="4">4</f> nodes)."#,
    );
    let json = batch_json(&[row(input, Some("figure_caption"))]);
    let batch = render_batch_prompt("", "zh-CN", &json, input, None, None, &[], false);
    let single = render_prompt("", "zh-CN", "", "", input);
    let (_, payload) = batch.rsplit_once("## Here is the input:").unwrap();
    let rows: serde_json::Value = serde_json::from_str(payload).unwrap();
    assert_eq!(rows[0]["input"], input);
    assert!(payload.contains(r#"<f id=\"1\">9</f>"#));
    assert_eq!(single.matches(input).count(), 1);
    for prompt in [batch, single] {
        assert!(!prompt.contains(r#"<f id="2">RI₁</f>"#), "id 2 is already in the source");
        assert!(prompt.contains("Read each inline <f> block for meaning"));
        assert!(!prompt.contains("{id:original value}"));
        assert!(!prompt.contains("source_text"));
        assert!(!prompt.contains("\"values\""));
        assert_eq!(prompt.matches("an output layer").count(), 1);
    }
}

#[test]
fn json_round_trip_keeps_xml_entities_and_binds_the_original_formula() {
    use babeldoc_pipeline_stages::translation::ordinary::{InputPlaceholder, ParsedPart, inline_placeholder};
    let marker = inline_placeholder("", 35, 6, "x < y & z > t", "x < y & z > t");
    let input = TranslateInput {
        text: format!("Use {}.", marker.token),
        placeholders: vec![InputPlaceholder::Formula(marker)],
        original_tokens: vec![],
    };
    let payload = batch_json(&[row(&input.text, None)]);
    let records: serde_json::Value = serde_json::from_str(&payload).unwrap();
    assert_eq!(records[0]["input"], r#"Use <f id="35">x &lt; y &amp; z &gt; t</f>."#);
    let response = r#"[{"id":0,"output":"采用<f id=\"35\">x &lt; y &amp; z &gt; t</f>。"}]"#;
    let replies = interpret_response(response, 1);
    let reply = replies[0].as_deref().unwrap();
    assert_eq!(reply, r#"采用<f id="35">x &lt; y &amp; z &gt; t</f>。"#);
    assert_eq!(parse_output(&input, reply), Some(vec![
        ParsedPart::Text("采用".into()),
        ParsedPart::Formula { composition_index: 6 },
        ParsedPart::Text("。".into()),
    ]));
}

#[test]
fn only_complete_measurements_get_inline_values() {
    use babeldoc_pipeline_stages::translation::ordinary::measurement_placeholder;
    for value in ["4", "99.63%", "−2.5 mm", "1.2 × 10^−3", "50 μm", "3 nm/RIU"] {
        let marker = measurement_placeholder("", 17, 3, value).unwrap();
        assert_eq!(marker.token, format!(r#"<f id="17">{value}</f>"#));
    }
    for value in ["x(cid:6)", "[22],", "2.", "x² + 4", "1{2}", "10.1234/5678", "2\nmm"] {
        assert!(measurement_placeholder("", 17, 3, value).is_none(), "{value}");
    }
    let literal = measurement_placeholder("Use {7:4}", 7, 3, "4").unwrap();
    assert_eq!(literal.token, r#"<f id="7">4</f>"#);
    let reserved = measurement_placeholder(r#"Use <f id="7">4</f>"#, 7, 3, "4").unwrap();
    assert_eq!(reserved.token, r#"<f id="8">4</f>"#);
}

#[test]
fn formulas_move_with_their_clauses_and_keep_the_original_pdf_object() {
    use babeldoc_pipeline_stages::translation::ordinary::{InputPlaceholder, ParsedPart, inline_placeholder};
    let positive = inline_placeholder(r#"<f id="17">U</f>"#, 17, 3, "x > 0", "x > 0");
    assert_eq!(positive.token, r#"<f id="18">x &gt; 0</f>"#);
    let threshold = inline_placeholder("", 19, 6, "∆neff,min ≤ 10−3", "∆n_(eff,min) ≤ 10^(−3)");
    let input = TranslateInput {
        text: format!("{} and {}", positive.token, threshold.token),
        placeholders: vec![InputPlaceholder::Formula(positive), InputPlaceholder::Formula(threshold)],
        original_tokens: vec![],
    };
    let reply = r#"<f id="19">∆n_(eff,min) ≤ 10^(−3)</f> 且 <f id="18">x &gt; 0</f>"#;
    let parts = parse_output(&input, reply).unwrap();
    assert_eq!(parts[0], ParsedPart::Formula { composition_index: 6 });
    assert_eq!(parts[2], ParsedPart::Formula { composition_index: 3 });
    for wrong in [
        reply.replace('≤', "≥"),
        reply.replace('−', ""),
        reply.replace("&gt;", ">"),
        reply.replace(r#"id="19""#, r#"id="18""#),
        reply.replace(r#"<f id="18">x &gt; 0</f>"#, ""),
        format!(r#"{reply}<f id="18">x &gt; 0</f>"#),
        format!(r#"{reply}<f id="20">U</f>"#),
    ] {
        assert!(parse_output(&input, &wrong).is_none(), "{wrong}");
    }
}

#[test]
fn one_multiline_marker_restores_each_source_row_in_order_after_reordering() {
    use babeldoc_pipeline_stages::translation::ordinary::{InputPlaceholder, ParsedPart, inline_placeholder};
    let mut wrapped = inline_placeholder("", 21, 2, "F(x,y) =z+1", "F(x,y) = z+1");
    wrapped.composition_range.end = 4;
    let independent = inline_placeholder("", 22, 5, "v", "v");
    let input = TranslateInput {
        text: format!("Compute {} and {}.", wrapped.token, independent.token),
        placeholders: vec![InputPlaceholder::Formula(wrapped), InputPlaceholder::Formula(independent)],
        original_tokens: vec![],
    };
    let reply = r#"<f id="22">v</f> 和 <f id="21">F(x,y) = z+1</f>"#;
    assert_eq!(parse_output(&input, reply).unwrap(), [
        ParsedPart::Formula { composition_index: 5 },
        ParsedPart::Text(" 和 ".into()),
        ParsedPart::Formula { composition_index: 2 },
        ParsedPart::Formula { composition_index: 3 },
    ]);
    for altered in [
        r#"<f id="22">v</f> 和 <f id="21">F(x,y) =</f>"#,
        r#"<f id="22">v</f>"#,
        r#"<f id="22">v</f> <f id="21">F(x,y) = z+1</f> <f id="21">F(x,y) = z+1</f>"#,
    ] {
        assert!(parse_output(&input, altered).is_none(), "{altered}");
    }
}

#[test]
fn identical_values_bind_distinct_pdf_objects_and_reject_changed_marker_values() {
    use babeldoc_pipeline_stages::translation::ordinary::{InputPlaceholder, ParsedPart, measurement_placeholder};
    let input = TranslateInput {
        text: r#"<f id="2">4</f> hidden layers, output layer (<f id="4">4</f> nodes)"#.into(),
        placeholders: [(2, 7), (4, 9)].into_iter().map(|(id, index)| {
            InputPlaceholder::Formula(measurement_placeholder("", id, index, "4").unwrap())
        }).collect(),
        original_tokens: vec![],
    };
    let parts = parse_output(&input, r#"输出层有<f id="4">4</f>个节点，共<f id="2">4</f>个隐藏层"#).unwrap();
    assert_eq!(parts[1], ParsedPart::Formula { composition_index: 9 });
    assert_eq!(parts[3], ParsedPart::Formula { composition_index: 7 });
    for reply in [
        r#"<f id="2">4</f>层，<f id="4">5</f>个"#,
        r#"<f id="2">4</f>层，4个"#,
        r#"<f id="2">4</f>层，<f id="2">4</f><f id="4">4</f>个"#,
        r#"<f id="2">4</f>层，<f id="4">4</f>个<f id="9">5</f>"#,
        r#"{v2}层，<f id="4">4</f>个"#,
        r#"{2:4}层，<f id="4">4</f>个"#,
    ] {
        assert!(parse_output(&input, reply).is_none(), "{reply}");
    }
}

#[test]
fn literal_braces_do_not_reserve_or_replace_a_real_formula_id() {
    use babeldoc_pipeline_stages::translation::ordinary::{InputPlaceholder, ParsedPart, measurement_placeholder};
    let marker = measurement_placeholder("Enter {7:4} before 4.", 7, 3, "4").unwrap();
    let input = TranslateInput {
        text: format!("Enter {{7:4}} before {}.", marker.token),
        placeholders: vec![InputPlaceholder::Formula(marker)],
        original_tokens: vec![],
    };
    let reply = r#"在<f id="7">4</f>前输入 {7:4}。"#;
    assert_eq!(parse_output(&input, reply), Some(vec![
        ParsedPart::Text("在".into()),
        ParsedPart::Formula { composition_index: 3 },
        ParsedPart::Text("前输入 {7:4}。".into()),
    ]));
    assert!(parse_output(&input, "输入 {7:4}。").is_none());
}

#[test]
fn repeated_inline_values_are_rejected_on_either_side_of_the_marker() {
    use babeldoc_pipeline_stages::translation::ordinary::{InputPlaceholder, inline_placeholder, try_parse_output};
    for (source, value) in [("U", "U"), ("x < y", "x < y"), ("λi", "λ_(i)"), ("µm", "µm")] {
        let formula = inline_placeholder("", 2, 0, source, value);
        let input = TranslateInput {
            text: format!("Use {}.", formula.token),
            placeholders: vec![InputPlaceholder::Formula(formula)],
            original_tokens: vec![],
        };
        let marker = input.placeholders[0].opening();
        for copied in [
            format!("使用{marker}{value}测量。"),
            format!("使用{value}{marker}测量。"),
            format!("Apply {marker} {value}."),
            format!("Apply {value} {marker}."),
        ] {
            assert_eq!(try_parse_output(&input, &copied).unwrap_err().code(), "duplicate_inline_value", "{copied}");
        }
        assert!(parse_output(&input, &format!("使用{marker}测量。")).is_some());
    }
}

#[test]
fn inline_values_can_move_next_to_original_literals_words_or_units() {
    use babeldoc_pipeline_stages::translation::ordinary::{
        InputPlaceholder, OutputFailure, checked_output, inline_placeholder, try_parse_output,
    };
    let mut input = TranslateInput {
        text: r#"Use <f id="9">U</f> and <f id="10">m</f> then <f id="11">U</f>."#.into(),
        placeholders: [(9, "U"), (10, "m"), (11, "U")].into_iter().enumerate().map(|(index, (id, value))| {
            InputPlaceholder::Formula(inline_placeholder("", id, index, value, value))
        }).collect(),
        original_tokens: vec![],
    };
    for reply in [
        r#"<f id="11">U</f><f id="9">U</f> and <f id="10">m</f>"#,
        r#"GPU<f id="9">U</f> with <f id="11">U</f> Units and <f id="10">m</f> m/s."#,
        r#"<f id="11">U</f> U0 with <f id="10">m</f> mm and <f id="9">U</f> U_test."#,
    ] {
        assert_eq!(try_parse_output(&input, reply).unwrap().0, reply);
    }
    let repeated = r#"<f id="11">U</f>U与<f id="9">U</f>以及<f id="10">m</f>"#;
    let failure = checked_output(&input, repeated, false).unwrap_err();
    assert!(matches!(failure, OutputFailure::Marker { issue, index: 2 } if issue.code() == "duplicate_inline_value"));
    input.text.push_str(" See U.");
    let reordered = r#"先用<f id="11">U</f>，后用<f id="10">m</f>，再用<f id="9">U</f> U。"#;
    assert_eq!(try_parse_output(&input, reordered).unwrap().0, reordered);
    assert!(parse_output(&input, r#"<f id="9">U</f>U与<f id="11">U</f>U以及<f id="10">m</f>"#).is_none());
}

#[test]
fn a_single_exact_quantity_echo_is_still_repaired_next_to_an_inline_marker() {
    use babeldoc_pipeline_stages::translation::ordinary::{InputPlaceholder, inline_placeholder, try_parse_output};
    let input = TranslateInput {
        text: r#"Spacing: <f id="7">3 nm</f>."#.into(),
        placeholders: vec![InputPlaceholder::Formula(inline_placeholder("", 7, 0, "3 nm", "3 nm"))],
        original_tokens: vec![],
    };
    let expected = try_parse_output(&input, r#"间距为<f id="7">3 nm</f>。"#).unwrap();
    for reply in [r#"间距为<f id="7">3 nm</f> 3 nm。"#, r#"间距为3 nm<f id="7">3 nm</f>。"#] {
        assert_eq!(try_parse_output(&input, reply).unwrap(), expected);
    }
}

#[test]
fn restore_word_spaces_keeps_the_original_number_boundaries() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder};
    let input = TranslateInput {
        text: "an input layer ({v1}nodes)".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 1, composition_range: 1..2, token: "{v1}".into(), pattern: String::new(),
            source_chars: "9".into(), is_list_marker: false,
        })],
        original_tokens: vec![],
    };
    let mut source = "aninput layer (9 nodes)".to_owned();
    input.restore_word_spaces(&mut source);
    assert_eq!(source, "an input layer (9 nodes)");
    let mut different = "aninput layer (90 nodes)".to_owned();
    input.restore_word_spaces(&mut different);
    assert_eq!(different, "aninput layer (90 nodes)");
}

#[test]
fn equation_references_can_continue_an_unfinished_sentence() {
    use babeldoc_pipeline_stages::translation::paragraph_helpers::sentence_continues;
    for prefix in ["See Eq.", "We use Equation", "Substitute in Eqs.", "根据公式"] {
        assert!(sentence_continues(prefix, "(4) to obtain the rate."));
        assert!(!sentence_continues(prefix, "(4)"));
    }
    assert!(!sentence_continues("We report the results.", "(4) Trials are complete."));
    assert!(!sentence_continues("We use Equation", "(FEM) Method"));
}

#[test]
fn a_parenthesized_abbreviation_can_continue_an_unfinished_sentence() {
    use babeldoc_pipeline_stages::translation::paragraph_helpers::sentence_continues;
    let name = "We use the finite element method";
    assert!(sentence_continues(name, "(FEM) to simulate heat."));
    assert!(sentence_continues(name, "（FEM） to simulate heat."));
    assert!(!sentence_continues("We use the finite element method.", "(FEM) to simulate heat."));
    assert!(!sentence_continues(name, "(II) Experimental setup"));
    assert!(!sentence_continues(name, "(4) Another example."));
}

#[test]
fn abbreviation_guidance_is_shared_and_only_sent_for_definitions() {
    let sentence = "We use the Finite Element Method (FEM).";
    let json = batch_json(&[row(sentence, None)]);
    let rule = "Keep each parenthesized abbreviation unchanged immediately after its translated full name";
    for prompt in [
        render_batch_prompt("", "zh-CN", &json, sentence, None, None, &[], false),
        render_prompt("", "zh-CN", "", "", sentence),
    ] {
        assert!(prompt.contains(rule));
        assert_eq!(prompt.matches(sentence).count(), 1);
    }
    assert!(!render_prompt("", "zh-CN", "", "", "FEM simulation (4 nodes)").contains(rule));
}

#[test]
fn glossary_pairs_follow_their_names_in_either_order() {
    use babeldoc_pipeline_stages::translation::glossary::{Glossary, GlossaryEntry, missing_term};
    let glossaries = [Glossary::new("auto", vec![
        GlossaryEntry::new("Explainable AI (XAI)", "可解释人工智能（XAI）"),
        GlossaryEntry::new("Shapley Additive Explanations (SHAP)", "沙普利加性解释（SHAP）"),
        GlossaryEntry::new("FEM simulation", "有限元仿真"),
        GlossaryEntry::new("an output layer (4 nodes)", "输出层（4 个节点）"),
    ]).unwrap()];
    let source = "Explainable AI (XAI) using Shapley Additive Explanations (SHAP)";
    let missing = |output| missing_term(&glossaries, "auto", source, output, None);
    assert!(missing("基于沙普利加性解释 (SHAP) 的可解释人工智能（XAI）").is_none());
    for output in [
        "沙普利加性解释（XAI）和可解释人工智能（SHAP）",
        "沙普利加性解释（SHAP）和可解释人工智能",
        "沙普利加性解释（SHAP）和可解释人工智能（xai）",
        "沙普利加性解释（SHAP）和可解释人工智能的研究（XAI）",
    ] {
        assert_eq!(missing(output).unwrap().source, "Explainable AI (XAI)");
    }
    assert!(missing_term(&glossaries, "auto", "FEM simulation with an output layer (4 nodes)", "模拟", None).is_none());
}

#[test]
fn manual_full_name_takes_priority_over_an_automatic_definition() {
    use babeldoc_pipeline_stages::runtime::shared_context::SharedContextRoot;
    use babeldoc_pipeline_stages::translation::glossary::{Glossary, GlossaryEntry, missing_term};
    let manual = Glossary::new("user", vec![GlossaryEntry::new("Finite Element Method", "有限单元法")]).unwrap();
    let root = SharedContextRoot::new(vec![manual]);
    root.add_raw_extracted_term_pair("Finite Element Method (FEM)".into(), "有限元法（FEM）".into());
    root.finalize_auto_extracted_glossary().unwrap();
    let glossaries = root.get_glossaries_for_translation(true);
    let automatic = root.unique_name();
    let source = "using the Finite Element Method (FEM)";
    assert_eq!(glossaries[1].entries[0].target, "有限单元法（FEM）");
    assert!(missing_term(&glossaries, &automatic, source, "采用有限单元法（FEM）", None).is_none());
    for incorrect in ["采用有限元法（FEM）", "采用有限单元法（XAI）", "采用有限单元法"] {
        assert_eq!(missing_term(&glossaries, &automatic, source, incorrect, None).unwrap().target, "有限单元法（FEM）");
    }
}

#[test]
fn manual_name_keeps_only_the_abbreviation_from_the_paper() {
    use babeldoc_pipeline_stages::runtime::shared_context::SharedContextRoot;
    use babeldoc_pipeline_stages::translation::glossary::{Glossary, GlossaryEntry, missing_term};
    let source = "Finite Element Method (FEM)";
    for (manual_name, expected) in [("有限单元法（FE）", "有限单元法（FEM）"), ("有限单元法 (FEM)", "有限单元法 (FEM)")] {
        let manual = Glossary::new("user", vec![GlossaryEntry::new("Finite Element Method", manual_name)]).unwrap();
        let root = SharedContextRoot::new(vec![manual]);
        root.add_raw_extracted_term_pair(source.into(), "有限元法（FEM）".into());
        root.finalize_auto_extracted_glossary().unwrap();
        let glossaries = root.get_glossaries_for_translation(true);
        assert_eq!(glossaries[1].entries[0].target, expected);
        assert!(missing_term(&glossaries, &root.unique_name(), source, expected, None).is_none());
        let sentence = format!("{source} or Finite Element Method");
        let json = batch_json(&[row(&sentence, None)]);
        let block = babeldoc_pipeline_stages::translation::ordinary::glossary_block(&sentence, &glossaries);
        for prompt in [
            render_batch_prompt("", "zh-CN", &json, &sentence, None, None, &glossaries, false),
            render_prompt("", "zh-CN", &block, "", &sentence),
        ] {
            assert!(prompt.contains("use only the longest matching source term at each occurrence"));
            assert!(prompt.contains(&format!("| {source} | {expected} |")));
            assert!(prompt.contains(&format!("| Finite Element Method | {manual_name} |")));
        }
        assert_eq!(root.user_glossaries()[0].entries[0].target, manual_name);
        assert_eq!(root.auto_extracted_glossary().unwrap().entries[0].target, "有限元法（FEM）");
    }
}

#[test]
fn shared_abbreviation_matches_the_longest_translated_name_first() {
    use babeldoc_pipeline_stages::translation::glossary::{Glossary, GlossaryEntry, missing_term};
    let terms = [Glossary::new("auto", vec![
        GlossaryEntry::new("Node Network (NN)", "节点网络（NN）"),
        GlossaryEntry::new("Neural Node Network (NN)", "神经节点网络（NN）"),
    ]).unwrap()];
    let source = "Node Network (NN) and Neural Node Network (NN)";
    let missing = |output| missing_term(&terms, "auto", source, output, None);
    assert!(missing("神经节点网络（NN）和节点网络（NN）").is_none());
    assert_eq!(missing("神经节点网络（NN）").unwrap().target, "节点网络（NN）");
    assert_eq!(missing("节点网络（NN）").unwrap().target, "神经节点网络（NN）");
}

#[test]
fn repeated_definitions_require_distinct_pairs_but_standalone_abbreviations_can_expand() {
    use babeldoc_pipeline_stages::translation::glossary::{Glossary, GlossaryEntry, missing_term};
    let terms = [Glossary::new("auto", vec![
        GlossaryEntry::new("Photonic Crystal Fibers (PCFs)", "光子晶体光纤（PCFs）"),
    ]).unwrap()];
    let source = "Photonic Crystal Fibers（PCFs） and Photonic Crystal Fibers ( PCFs ). PCFs are useful.";
    assert_eq!(terms[0].active_entries_for_text("Photonic Crystal Fibers（PCFs）").len(), 1);
    let missing = |output| missing_term(&terms, "auto", source, output, None);
    assert!(missing("光子晶体光纤（PCFs）和光子晶体光纤 (PCFs)。光子晶体光纤很有用。").is_none());
    assert!(missing("光子晶体光纤（PCFs）和光子晶体光纤。PCFs 很有用。").is_some());
    assert!(missing("光子晶体光纤（PCFs）和光子晶体光纤（P CFs）。").is_some());
}

#[test]
fn automatic_quantity_labels_are_only_required_in_captions() {
    use babeldoc_pipeline_stages::translation::glossary::{Glossary, GlossaryEntry, missing_term};
    let glossaries = [Glossary::new("auto", vec![
        GlossaryEntry::new("output layer", "输出层"),
        GlossaryEntry::new("nodes", "节点"),
        GlossaryEntry::new("computational demands", "计算需求"),
    ]).unwrap()];
    let source = "Computational demands of an output layer ( nodes).";
    let caption = "Computational demands of an output layer (4 nodes).";
    let missing = missing_term(&glossaries, "auto", source, "计算资源（ 个节点）", Some(caption));
    assert_eq!(missing.unwrap().target, "输出层");
    assert!(missing_term(&glossaries, "auto", source, "输出 层（ 个节点）的计算资源", Some(caption)).is_none());
    assert!(missing_term(&glossaries, "auto", source, "计算资源（ 个节点）", None).is_none());
    for sentence in ["The output layer (last stage)", "The nodes (4 samples)", "The output layer has 4 nodes."] {
        assert!(missing_term(&glossaries, "auto", sentence, "示例", Some(sentence)).is_none());
    }
}

#[test]
fn manual_terms_ignore_style_boundaries_protected_formulas_and_nested_matches() {
    use babeldoc_pipeline_stages::translation::glossary::{Glossary, GlossaryEntry, missing_term};
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder, RichInput};
    let glossaries = [Glossary::new("manual", vec![
        GlossaryEntry::new("modes", "模式"),
        GlossaryEntry::new("super modes", "超模"),
        GlossaryEntry::new("ANN", "ANN"),
        GlossaryEntry::new("NaCl", "氯化钠"),
    ]).unwrap()];
    let input = TranslateInput {
        text: "ANN super <b1>modes</b1> in {v2}".into(),
        placeholders: vec![
            InputPlaceholder::Rich(RichInput {
                id: 1, composition_index: 1, left: "<b1>".into(), right: "</b1>".into(),
                left_pattern: String::new(), right_pattern: String::new(), source_text: "modes".into(),
            }),
            InputPlaceholder::Formula(FormulaInput {
                id: 2, composition_range: 2..3, token: "{v2}".into(), pattern: String::new(),
                source_chars: "NaCl".into(), is_list_marker: false,
            }),
        ],
        original_tokens: vec![],
    };
    let source = input.unmarked_text(&input.text);
    let accepted = input.unmarked_text("{v2} 中的 ANN 超<b1>模</b1>");
    assert!(missing_term(&glossaries, "auto", &source, &accepted, None).is_none());
    let with_separate_term = format!("{source} and modes");
    assert_eq!(missing_term(&glossaries, "auto", &with_separate_term, &accepted, None).unwrap().source, "modes");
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
                composition_range: i..i + 1,
                token: format!("{{v{}}}", i + 1),
                pattern: String::new(),
                source_chars: value.into(),
                is_list_marker: false,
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
            id: 1, composition_range: 0..1, token: "{v1}".into(), pattern: String::new(),
            source_chars: "1.282 μm".into(), is_list_marker: false,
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
fn a_styled_volume_next_to_an_abbreviation_is_not_a_decimal() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder, RichInput};
    let style = |id: i64, text: &str| InputPlaceholder::Rich(RichInput {
        id,
        composition_index: id as usize,
        left: format!("<style id='{id}'>"),
        right: "</style>".into(),
        left_pattern: String::new(),
        right_pattern: String::new(),
        source_text: text.into(),
    });
    let mut input = TranslateInput {
        text: "<style id='1'>J. Forest Sci.</style><style id='2'>72</style>, 31–49. {v3} (2021).".into(),
        placeholders: vec![style(1, "J. Forest Sci."), style(2, "72"), InputPlaceholder::Formula(FormulaInput {
            id: 3, composition_range: 3..4, token: "{v3}".into(), pattern: String::new(),
            source_chars: "https://doi.org/10.0000/abc.33".into(), is_list_marker: false,
        })],
        original_tokens: vec![],
    };
    let valid = "<style id='1'>森林科学杂志</style><style id='2'>72</style>, 31–49. {v3} (2021).";
    assert!(parse_output(&input, valid).is_some());
    for bad in [valid.replace("72", "7"), valid.replace("31–49", "31–48"),
        valid.replace("2021", "2020"), valid.replace("{v3}", "")] {
        assert!(parse_output(&input, &bad).is_none(), "{bad}");
    }
    input.text = "<style id='1'>3.</style><style id='2'>72</style> μm, .72 mm at {v3}.".into();
    input.placeholders[0] = style(1, "3.");
    let valid = "{v3} 时为 <style id='1'>3.</style><style id='2'>72</style> μm 和 .72 mm。";
    assert!(parse_output(&input, valid).is_some());
    assert!(parse_output(&input, &valid.replace("3.", "3 ")).is_none());
    assert!(parse_output(&input, &valid.replace(".72 mm", "72 mm")).is_none());
    input.placeholders.drain(..2);
    input.text = "J. Forest Sci.72, 31–49. {v3} (2021).".into();
    let plain = "森林科学杂志 72, 31–49. {v3} (2021).";
    assert!(parse_output(&input, plain).is_some());
    assert!(parse_output(&input, &plain.replace("72", "27")).is_none());
    input.text = "The distance was .72 mm at {v3}.".into();
    assert!(parse_output(&input, "在 {v3} 时距离为 72 mm。").is_none());
}

#[test]
fn chemical_subscripts_keep_their_formula_and_multiplicity() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder};
    let input = TranslateInput {
        text: "Al2O3, H2O and H2O at {v1}, .5 mm (No4).".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 1, composition_range: 0..1, token: "{v1}".into(), pattern: String::new(),
            source_chars: "23 °C".into(), is_list_marker: false,
        })],
        original_tokens: vec![],
    };
    let valid = "{v1} 下H₂O、Al₂O₃和H2O，.5 mm（编号4）。";
    assert!(parse_output(&input, valid).is_some());
    for bad in [valid.replace("Al₂O₃", "Al₃O₂"), valid.replace("Al₂O₃", "Al₂O₄"),
        valid.replace("H₂O", ""), valid.replace("H₂O", "H₂O、H₂O"), valid.replace("H₂O", "N₂O"),
        valid.replace("编号4", "编号5"),
        valid.replace(".5 mm", "5 mm"), valid.replace(".5 mm", ".5 cm")] {
        assert!(parse_output(&input, &bad).is_none(), "{bad}");
    }
}

#[test]
fn number_diagnostics_share_the_quantity_validator_and_exclude_prose() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder, OutputError, try_parse_output_detailed};
    let mut input = TranslateInput {
        text: "Private experiment at {v1} and 4.2 nm, 4.2 nm.".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 1, composition_range: 0..1, token: "{v1}".into(), pattern: String::new(),
            source_chars: "99.63%".into(), is_list_marker: false,
        })],
        original_tokens: vec![],
    };
    let diagnose = |input: &TranslateInput, output: &str| {
        let (issue, diff) = try_parse_output_detailed(input, output).unwrap_err();
        assert_eq!(issue, OutputError::MeasurementMismatch);
        diff.unwrap().to_string()
    };
    assert_eq!(diagnose(&input, "保密内容 {v1} 4.2 mm"), "missing=4.2nm|4.2nm extra=4.2mm");
    assert_eq!(diagnose(&input, "{v1} 4.2 nm 4.2 nm 89.63%"), "missing=- extra=89.63%");
    assert_eq!(diagnose(&input, "{v1} 1 2 3 4 5 6"), "missing=4.2nm|4.2nm extra=1|2|3|...");
    assert_eq!(diagnose(&input, "{v1} 123456789012345678901234567890"), "missing=4.2nm|4.2nm extra=[long]");
    input.text = "H2O at {v1}.".into();
    assert_eq!(diagnose(&input, "{v1} 下的H₃O"), "detail=formula_indices");
    assert!(matches!(try_parse_output_detailed(&input, "删掉占位符"), Err((OutputError::MissingFormula, None))));
}

#[test]
fn only_one_unambiguous_adjacent_unit_expansion_is_recoverable() {
    use babeldoc_pipeline_stages::translation::ordinary::{FormulaInput, InputPlaceholder, try_parse_output};
    let mut input = TranslateInput {
        text: "Efficiency was {v1}.".into(),
        placeholders: vec![InputPlaceholder::Formula(FormulaInput {
            id: 1, composition_range: 0..1, token: "{v1}".into(), pattern: String::new(),
            source_chars: "99.63%".into(), is_list_marker: false,
        })],
        original_tokens: vec![],
    };
    let expected = try_parse_output(&input, "效率为{v1}。").unwrap();
    for echoed in ["效率为{v1} 99.63%。", "效率为99.63%{v1}。", "效率为{v1}99.63%。"] {
        assert_eq!(try_parse_output(&input, echoed).unwrap(), expected);
    }
    for bad in ["{v1} 89.63%", "{v1} 99.63 mm", "{v1} 99.63%/s", "{v1} 99.63%%", "−99.63% {v1}",
                "{v1} 99.63% /s", "{v1} 99.63% ⁻¹", "99.63% {v1} /Hz", "−{v1} 99.63%",
                "{v1} 99.63% 99.63%", "{v1}，另一个为99.63%", "{v1} {v1} 99.63%", "{v1} 99.63%²"] {
        assert!(parse_output(&input, bad).is_none(), "{bad}");
    }
    input.text = "First {v1}, second 99.63%.".into();
    let both = "两次为{v1} 99.63%。";
    assert_eq!(try_parse_output(&input, both).unwrap().0, both);
    assert!(parse_output(&input, "{v1} 99.63%，另一次为99.63%。").is_none());
    assert!(parse_output(&input, "{v1}").is_none());
    input.text = "First {v1}, second 8.2%.".into();
    assert!(parse_output(&input, "{v1} 99.63%").is_none());
    input.text = "Version {v1}.".into();
    let InputPlaceholder::Formula(f) = &mut input.placeholders[0] else { unreachable!() };
    f.source_chars = "4.0".into();
    assert!(parse_output(&input, "{v1} 4.0").is_none());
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
                    composition_range: i..i + 1,
                    token: format!("{{v{id}}}"),
                    pattern: String::new(),
                    source_chars: value.into(),
                    is_list_marker: false,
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
                    composition_range: i..i + 1,
                    token: format!("{{v{id}}}"),
                    pattern: String::new(),
                    source_chars: value.into(),
                    is_list_marker: false,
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
                    composition_range: composition_index..composition_index + 1,
                    token: "{v1}".into(),
                    pattern: String::new(),
                    source_chars: "99.63%".into(),
                    is_list_marker: false,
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
            id: 1, composition_range: 1..2, token: "{v1}".into(), pattern: String::new(),
            source_chars: "4.".into(), is_list_marker: false,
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
            id: 1, composition_range: 3..4, token: "{v1}".into(), pattern: String::new(),
            source_chars: "4.0".into(), is_list_marker: false,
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
