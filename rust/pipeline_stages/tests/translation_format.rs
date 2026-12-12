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
fn author_names_after_the_article_title_remain_in_the_source_script() {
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

    assert!(!submitted.contains(&2), "author names must stay in their source script");
    assert!(submitted.contains(&3), "the affiliation paragraph should still be translated");
    assert!(submitted.contains(&5), "ordinary prose with commas should still be translated");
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
fn invalid_ids_invalidate_the_entire_batch_without_partial_writes() {
    let inputs = ["Apples are red.".into(), "Oceans are blue.".into()];
    for id in ["-1", "1.5", "true", "\"1\"", "0", "2", "null"] {
        let reply = format!(r#"[{{"id":0,"output":"苹果是红色的。"}},{{"id":{id},"output":"海洋是蓝色的。"}}]"#);
        let result = interpret_response(&reply, &inputs, false);
        assert!(result.items.is_empty(), "{id}");
        assert_eq!(result.fallback_indices, vec![0, 1], "{id}");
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
