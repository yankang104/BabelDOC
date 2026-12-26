use babeldoc_ir::StylesAndFormulasIrDocument;
use super::{author_names, llm_only, paragraph_helpers::caption_heading};
use super::{
    math_context::MathIndex,
    ordinary::{InputPlaceholder, InputTextPart, ParagraphPart, TranslateInput, character_fragments, compose_input_text, paragraph_parts},
    passage::{submitted_passage_text, submitted_selected_text},
};
use crate::translation::{
    glossary::Glossary,
    python_semantics::{
        PythonJsonValue, clean_json_output, format_named_template, json_dumps, json_loads,
    },
    token_count::count_tokens,
};

pub const STAGE_NAME: &str = "Automatic Term Extraction";
pub const LLM_PROMPT_TEMPLATE: &str = r#"
You are an expert multilingual terminologist. Extract key terms from the text and translate them into {target_language}.

### Extraction Rules
1. Include only: named entities (people, orgs, locations, theorem/algorithm names, dates) and domain-specific nouns/noun phrases essential to meaning.
2. No full sentences. Ignore function words.
3. Use minimal noun phrases (≤5 words unless a named entity). No generic academic nouns (e.g., model, case, property) unless part of a standard term.
4. No mathematical items: variables (X1, a, ε), symbols (=, +, →, ⊥⊥, ∈), subscripts/superscripts, formula fragments, mappings (T: H1→H2), etc. Keep only natural-language concepts.
5. Extract each term once. Keep order of first appearance.
6. Read protected values inside the supplied <f> spans for context only. Each occurrence has its own ID, even when values match. Never extract the tags or their contents as terms.

### Translation Rules
1. Use exact reference glossary translations when available.
2. Translate technical terms in full, including keywords and index terms. For terms named after people, use the conventional {target_language} translation or transliteration of the surname.
3. Preserve author names in bylines and references. Keep standard acronyms unchanged.
4. Keep other proper names unchanged unless an established translation exists.
5. Resolve ambiguity by field and context. Translate each concept consistently.

{reference_glossary_section}

### Output Format
Return only a JSON array of objects like {{"src": "source term", "tgt": "translated term"}}. Return [] if there are no terms.

Input Text:
```
{text_to_process}
```

Return JSON ONLY. NO OTHER TEXT.
Result:
"#;

pub use llm_only::ParagraphFacts as TermParagraphFacts;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackingParagraph {
    pub pdf_unicodes: Vec<String>,
    pub output: Option<PythonJsonValue>,
    pub input: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackingPage {
    pub paragraph: Vec<TrackingParagraph>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TermTracking {
    pub page: Vec<TrackingPage>,
}

#[derive(Clone, Debug)]
pub struct TermBatch {
    pub page_index: usize,
    pub tracking_index: usize,
    pub paragraphs: Vec<String>,
    pub token_count: usize,
    pub prompt: String,
}

#[derive(Clone, Debug)]
pub enum PageAction {
    Skipped,
    Batch(TermBatch),
}

impl TermTracking {
    pub fn to_json(&self) -> String {
        let pages = self
            .page
            .iter()
            .map(|page| {
                let paragraphs = page
                    .paragraph
                    .iter()
                    .filter(|paragraph| !paragraph.pdf_unicodes.is_empty())
                    .map(|paragraph| {
                        PythonJsonValue::Object(vec![
                            (
                                "pdf_unicodes".into(),
                                PythonJsonValue::Array(
                                    paragraph
                                        .pdf_unicodes
                                        .iter()
                                        .cloned()
                                        .map(PythonJsonValue::String)
                                        .collect(),
                                ),
                            ),
                            (
                                "output".into(),
                                paragraph.output.clone().unwrap_or(PythonJsonValue::Null),
                            ),
                            (
                                "input".into(),
                                paragraph
                                    .input
                                    .clone()
                                    .map(PythonJsonValue::String)
                                    .unwrap_or(PythonJsonValue::Null),
                            ),
                        ])
                    })
                    .collect();
                PythonJsonValue::Object(vec![(
                    "paragraph".into(),
                    PythonJsonValue::Array(paragraphs),
                )])
            })
            .collect();
        json_dumps(&PythonJsonValue::Object(vec![(
            "page".into(),
            PythonJsonValue::Array(pages),
        )]))
    }
}

pub fn plan_page(
    page_index: usize,
    facts: &[TermParagraphFacts],
    lang_out: &str,
    user_glossaries: &[Glossary],
    tracking: &mut TermTracking,
) -> (Vec<TermBatch>, usize) {
    let actions = plan_page_actions(page_index, facts, lang_out, user_glossaries, tracking);
    actions
        .into_iter()
        .fold((Vec::new(), 0), |mut result, action| {
            match action {
                PageAction::Skipped => result.1 += 1,
                PageAction::Batch(batch) => result.0.push(batch),
            }
            result
        })
}

pub fn plan_page_actions(
    page_index: usize,
    facts: &[TermParagraphFacts],
    lang_out: &str,
    user_glossaries: &[Glossary],
    tracking: &mut TermTracking,
) -> Vec<PageAction> {
    let mut actions = Vec::new();
    let mut paragraphs = Vec::new();
    let mut tokens = 0;
    let page_tracking = &mut tracking.page[page_index];
    for facts in facts {
        let Some(text) = facts.unicode.as_deref() else {
            actions.push(PageAction::Skipped);
            continue;
        };
        if facts.debug_id.is_none() || facts.cid || facts.pure_numeric || facts.placeholder_only
            || !has_term_candidate(text) {
            actions.push(PageAction::Skipped);
            continue;
        }
        tokens += count_tokens(text);
        paragraphs.push(text.to_owned());
        if tokens > 600 || paragraphs.len() > 12 {
            actions.push(PageAction::Batch(make_batch(
                page_index,
                paragraphs,
                tokens,
                lang_out,
                user_glossaries,
                page_tracking,
            )));
            paragraphs = Vec::new();
            tokens = 0;
        }
    }
    if !paragraphs.is_empty() {
        actions.push(PageAction::Batch(make_batch(
            page_index,
            paragraphs,
            tokens,
            lang_out,
            user_glossaries,
            page_tracking,
        )));
    }
    actions
}

// A lone Latin or Greek letter, sometimes followed by a period, is typically
// a list marker or a variable. A single character in other scripts can be a term.
fn has_term_candidate(text: &str) -> bool {
    let mut letters = text.chars().filter(|c| c.is_alphabetic());
    let Some(first) = letters.next() else { return false };
    !(first.is_ascii_alphabetic() || matches!(first, '\u{370}'..='\u{3ff}' | '\u{1f00}'..='\u{1fff}'))
        || letters.next().is_some()
}

#[test]
fn reject_lone_variable_or_list_marker_as_glossary_input() {
    for noise in ["i", "d.", "(α)", "—", "1.2"] {
        assert!(!has_term_candidate(noise), "{noise}");
    }
    for term in ["图", "図", "표", "AI", "I. Results", "pH"] {
        assert!(has_term_candidate(term), "{term}");
    }
}

#[test]
fn term_prompt_keeps_readable_formula_contents_for_context_only() {
    let source = r#"The detection threshold is <f id="89">x &lt; y</f>."#;
    let batch = make_batch(0, vec![source.into()], 0, "zh", &[], &mut TrackingPage::default());
    let (rules, input) = batch.prompt.split_once("Input Text:\n```\n").unwrap();
    assert!(rules.contains("<f> spans") && !rules.contains("<f id="));
    assert!(rules.contains("for context only"));
    assert!(!batch.prompt.contains("<eq/>"));
    assert!(!rules.contains("{1:"));
    assert_eq!(input.split_once("\n```").unwrap().0, source);
    assert_eq!(batch.prompt.matches("x &lt; y").count(), 1);
}

#[test]
fn printed_underscores_are_source_text_even_with_wide_tracking() {
    use babeldoc_ir::{BoundingBox, RenderOrder, RenderScope, SourceRenderMode, SourceVisibilitySignals,
        StyleId, StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload, StylesAndFormulasStyledSourceText,
        UnicodeDecodeStatus};
    use super::ordinary::inline_placeholder;
    for (source, gap) in [
        ("Delta_Index Layer_", 0.), ("Delta_Index Layer_", 2.5),
        ("Results_and_discussion uses --max_depth with validation_set", 0.),
        ("`sample_data` or random_state = 42", 0.),
        ("https://a.org/word_list.pdf or a_b@example.org", 0.),
        ("A_1, a_b, x_i, Dense_3, a__b, __name__", 0.),
    ] {
        let mut x = 0.;
        let glyphs = source.chars().enumerate().map(|(i, ch)| {
            if ch == '_' { x += gap; }
            let b = BoundingBox { x, y: 0., x2: x + 5., y2: 10. };
            x = b.x2 + if ch == '_' { gap } else { 0. };
            StylesAndFormulasCharacter::new(None, None, StyleId(0), b,
                RenderOrder::Original { order: i as i64, sub: 0 }, 1., false, None, false, None,
                StylesAndFormulasCharacterPayload::SourceGlyph {
                    cid: ch as i64, decode: UnicodeDecodeStatus::Decoded { text: ch.to_string() },
                    visual_bbox: b, scope: RenderScope::PageMainStream,
                    render_mode: SourceRenderMode::Fill, visibility: SourceVisibilitySignals::default(),
                })
        }).collect();
        let prose = StylesAndFormulasStyledSourceText::new(false,
            BoundingBox { x: 0., y: 0., x2: x, y2: 10. }, StyleId(0), glyphs);
        let input = term_input(vec![ParagraphPart::Prose(0, &prose),
            ParagraphPart::Protected(inline_placeholder("", 7, 1, "42", "42"))]).unwrap();
        let prefix = input.text.strip_suffix(r#"<f id="7">42</f>"#).unwrap();
        assert_eq!(prefix.replace(' ', ""), source.replace(' ', ""));
    }
}

#[test]
fn one_unreadable_protected_value_excludes_the_whole_term_paragraph() {
    use super::ordinary::inline_placeholder;
    let parts = |last| vec![
        ParagraphPart::Protected(inline_placeholder("", 41, 0, "RI₂", "RI₂")),
        ParagraphPart::Space,
        ParagraphPart::Protected(inline_placeholder("", 87, 1, last, last)),
    ];
    assert!(term_input(parts("")).is_none());
    assert_eq!(term_input(parts("RI₂")).unwrap().text, r#"<f id="41">RI₂</f> <f id="87">RI₂</f>"#);
}

#[cfg(test)]
fn term_test_document(
    first: &[(&str, bool)], second: &[(&str, bool)], columns: bool,
) -> StylesAndFormulasIrDocument {
    use babeldoc_ir::{
        BoundingBox, DebugId, Formula, FormulaPool, LayoutId, PageNumber, PageObjectId,
        PageOcrSignals, ParagraphId, ParagraphLayoutRole, ParagraphOcrState, ParagraphOrigin,
        RenderOrder, RenderScope, SourceRenderMode, SourceVisibilitySignals, StyleId,
        StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload, StylesAndFormulasIrPage,
        StylesAndFormulasParagraph, StylesAndFormulasParagraphContent as Part,
        StylesAndFormulasStyledSourceText, UnicodeDecodeStatus,
    };
    let bounds = BoundingBox { x: 20., y: 10., x2: 280., y2: 30. };
    let page = |number, lines: &[(&str, bool)]| {
        let mut formulas = FormulaPool::new();
        let paragraphs = lines.iter().enumerate().map(|(index, &(text, unreadable))| {
            let (bounds, label) = match (columns, index) {
                (true, 0) => (BoundingBox { x2: 135., ..bounds }, "cross_column_body:1:start"),
                (true, 1) => (BoundingBox { x: 165., ..bounds }, "cross_column_body:1:continuation"),
                _ => (bounds, "plain text"),
            };
            let characters = text.chars().map(|ch| StylesAndFormulasCharacter::new(
                None, None, StyleId(0), bounds, RenderOrder::Original { order: 0, sub: 0 },
                1., false, None, false, None, StylesAndFormulasCharacterPayload::SourceGlyph {
                    cid: ch as i64, decode: UnicodeDecodeStatus::Decoded { text: ch.to_string() },
                    visual_bbox: bounds, scope: RenderScope::PageMainStream,
                    render_mode: SourceRenderMode::Fill, visibility: SourceVisibilitySignals::default(),
                },
            )).collect();
            let mut content = vec![Part::StyledSourceText {
                value: StylesAndFormulasStyledSourceText::new(false, bounds, StyleId(0), characters),
            }];
            if unreadable {
                content.push(Part::Formula { id: formulas.push(Formula {
                    expression: None, continues_previous: false, bounding_box: bounds,
                    characters: vec![], curves: vec![], forms: vec![], x_offset: 0., y_offset: 0.,
                    x_advance: 0., protection_reasons: vec![],
                }) });
            }
            StylesAndFormulasParagraph::new(
                vec![], ParagraphId(index as u32), ParagraphOrigin::DocumentText {
                    debug_id: DebugId(index.to_string()), layout_id: LayoutId(0),
                    layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: label.into(),
                }, Some(bounds), Some(StyleId(0)), content, RenderScope::PageMainStream,
                Some(text.into()), false, false, None, ParagraphOcrState::VisibleVector, None, None,
            )
        }).collect();
        StylesAndFormulasIrPage::new(
            PageNumber(number), PageObjectId(number), bounds, PageOcrSignals::default(), vec![], vec![],
            Default::default(), formulas, vec![], vec![], vec![], paragraphs, vec![], vec![], vec![],
        )
    };
    StylesAndFormulasIrDocument::new(
        vec![page(1, first), page(2, second)],
        vec![PageObjectId(1), PageObjectId(2)], Default::default(), Default::default(),
        Default::default(), Default::default(), Default::default(),
    )
}

#[test]
fn protected_body_still_separates_term_extraction_passages() {
    let left = "To find out the re-";
    let right = "neglect the small amount of radiation.";
    let document = term_test_document(
        &[(left, false)], &[("flectance at the interface.", true), (right, false)], false,
    );
    let facts = extract_document_facts(&document, &MathIndex::default(), 0, &Default::default());
    assert_eq!(facts[0][0].unicode.as_deref(), Some(left));
    assert_eq!(facts[1][0].unicode, None);
    assert!(!facts[1][0].non_prose);
    assert_eq!(facts[1][1].unicode.as_deref(), Some(right));
}

#[test]
fn selected_chain_excludes_entire_opening_from_terms_after_filtering() {
    let edges = llm_only::SelectionEdges::from([(2, (Some("We measured the diameter".into()), false))]);
    for prefix in [vec![], vec![("https://example.com", false)]] {
        let mut left = prefix;
        left.push(("of the optical", false));
        let document = term_test_document(&left, &[("fibre. The detector was calibrated.", false)], false);
        let extract = |selection| {
            extract_document_facts(&document, &MathIndex::default(), 0, selection)
                .into_iter().flatten().filter_map(|row| row.unicode).collect::<Vec<_>>()
        };
        assert_eq!(extract(&edges), ["The detector was calibrated."]);
        assert_eq!(extract(&Default::default()), ["of the optical fibre. The detector was calibrated."]);
    }
}

#[test]
fn selected_chain_excludes_entire_unfinished_ending_from_terms() {
    let lines = [("The fibre was dry. We recorded the", false), ("diameter of the", false)];
    for (document, last_page) in [
        (term_test_document(&lines[..1], &lines[1..], false), 3),
        (term_test_document(&lines, &[], true), 2),
    ] {
        let edges = llm_only::SelectionEdges::from([(last_page, (None, true))]);
        let facts = extract_document_facts(&document, &MathIndex::default(), 0, &edges);
        assert_eq!(facts[0][0].unicode.as_deref(), Some("The fibre was dry."));
        assert_eq!(facts.iter().flatten().filter(|row| row.unicode.is_some()).count(), 1);
    }
}

#[test]
fn term_request_keeps_assigned_ids_without_repeating_protected_values_in_hints() {
    use super::{glossary::GlossaryEntry, ordinary::inline_placeholder};
    let mut first = inline_placeholder("", 41, 0, "RI₁", "RI₁");
    first.composition_range.end = 2;
    first.assign_inline_id(2);
    let input = term_input(vec![
        ParagraphPart::Protected(first),
        ParagraphPart::Space,
        ParagraphPart::Protected(inline_placeholder("", 87, 2, "RI₁", "RI₁")),
    ]).unwrap();
    let glossary = Glossary::new("manual", vec![GlossaryEntry::new("RI₁", "不应出现")]).unwrap();
    let batch = make_batch(0, vec![input.text], 0, "zh", &[glossary], &mut TrackingPage::default());
    let (rules, text) = batch.prompt.split_once("Input Text:\n```\n").unwrap();
    assert!(!rules.contains("RI₁") && !rules.contains("不应出现"));
    assert_eq!(text.split_once("\n```").unwrap().0, r#"<f id="2">RI₁</f> <f id="87">RI₁</f>"#);
}

fn make_batch(
    page_index: usize,
    paragraphs: Vec<String>,
    token_count: usize,
    lang_out: &str,
    user_glossaries: &[Glossary],
    tracking_page: &mut TrackingPage,
) -> TermBatch {
    let text = paragraphs.join("\n\n");
    let reference = reference_glossary_section(user_glossaries, &text);
    let values = std::collections::HashMap::from([
        ("target_language", lang_out),
        ("reference_glossary_section", reference.as_str()),
        ("text_to_process", text.as_str()),
    ]);
    let prompt = format_named_template(LLM_PROMPT_TEMPLATE, &values)
        .expect("fixed automatic term extraction prompt template is valid");
    let tracking_index = tracking_page.paragraph.len();
    tracking_page.paragraph.push(TrackingParagraph {
        pdf_unicodes: Vec::new(),
        output: None,
        input: None,
    });
    TermBatch {
        page_index,
        tracking_index,
        paragraphs,
        token_count,
        prompt,
    }
}

pub fn record_input(tracking: &mut TermTracking, batch: &TermBatch) {
    let paragraph = &mut tracking.page[batch.page_index].paragraph[batch.tracking_index];
    paragraph.pdf_unicodes.clone_from(&batch.paragraphs);
    paragraph.input = Some(batch.prompt.clone());
}

fn reference_glossary_section(glossaries: &[Glossary], text: &str) -> String {
    let mut grouped: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for glossary in glossaries {
        let active = glossary.active_entries_for_text(text);
        if !active.is_empty() {
            if let Some((_, entries)) = grouped.iter_mut().find(|(name, _)| name == &glossary.name)
            {
                *entries = active;
            } else {
                grouped.push((glossary.name.clone(), active));
            }
        }
    }
    if grouped.is_empty() {
        return String::new();
    }
    let mut result = String::from("Reference Glossaries (for consistency and quality):\n");
    for (name, entries) in grouped {
        result.push_str(&format!("\n{name}:\n"));
        let mut entries = entries;
        entries.sort();
        entries.dedup();
        for (source, target) in entries {
            result.push_str(&format!("- {source} → {target}\n"));
        }
    }
    result.push_str("\nPlease consider these existing translations for consistency when extracting new terms. IMPORTANT: You should also extract terms that appear in the reference glossaries above if they are found in the input text - don't skip them just because they already exist in the reference.");
    result
}

pub fn parse_terms(response: &str) -> Result<Vec<(String, String)>, String> {
    let cleaned = clean_json_output(response);
    let value = json_loads(&cleaned).map_err(|error| error.to_string())?;
    let values = match value {
        PythonJsonValue::Array(values) => values,
        value => vec![value],
    };
    let mut terms = Vec::new();
    for value in values {
        let PythonJsonValue::Object(fields) = value else {
            continue;
        };
        let Some(source) = fields
            .iter()
            .find(|(key, _)| key == "src")
            .map(|(_, value)| value)
        else {
            continue;
        };
        let Some(target) = fields
            .iter()
            .find(|(key, _)| key == "tgt")
            .map(|(_, value)| value)
        else {
            continue;
        };
        let source = python_str(source).trim().to_owned();
        let target = python_str(target).trim().to_owned();
        if source == target && source.chars().count() < 3 {
            continue;
        }
        if !source.is_empty() && !target.is_empty() && source.chars().count() < 100 {
            terms.push((source, target));
        }
    }
    Ok(terms)
}

fn python_str(value: &PythonJsonValue) -> String {
    match value {
        PythonJsonValue::Null => "None".into(),
        PythonJsonValue::Bool(value) => if *value { "True" } else { "False" }.into(),
        PythonJsonValue::Integer(value) => value.clone(),
        PythonJsonValue::Float(value) => super::python_semantics::python_float_str(*value),
        PythonJsonValue::String(value) => value.clone(),
        PythonJsonValue::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(python_repr)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        PythonJsonValue::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(key, value)| format!(
                    "{}: {}",
                    python_repr(&PythonJsonValue::String(key.clone())),
                    python_repr(value)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn python_repr(value: &PythonJsonValue) -> String {
    match value {
        PythonJsonValue::String(text) => {
            format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"))
        }
        PythonJsonValue::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(python_repr)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        PythonJsonValue::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(key, value)| format!(
                    "{}: {}",
                    python_repr(&PythonJsonValue::String(key.clone())),
                    python_repr(value)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => python_str(other),
    }
}

pub fn record_output(tracking: &mut TermTracking, batch: &TermBatch, output: PythonJsonValue) {
    tracking.page[batch.page_index].paragraph[batch.tracking_index].output = Some(output);
}

pub fn frequency_json(raw_terms: &[(String, String)]) -> String {
    let values = raw_terms
        .iter()
        .map(|(source, target)| {
            PythonJsonValue::Array(vec![
                PythonJsonValue::String(source.clone()),
                PythonJsonValue::String(target.clone()),
            ])
        })
        .collect();
    json_dumps(&PythonJsonValue::Array(values))
}

fn term_input(parts: Vec<ParagraphPart<'_>>) -> Option<TranslateInput> {
    let mut fragments = Vec::new();
    let mut placeholders = Vec::new();
    for part in parts {
        match part {
            ParagraphPart::Space => fragments.push(InputTextPart::Text(" ".into())),
            ParagraphPart::Prose(_, prose) => fragments.extend(character_fragments(prose.characters())),
            ParagraphPart::Protected(marker) => {
                if !marker.has_readable_value() {
                    return None;
                }
                fragments.push(InputTextPart::Text(marker.token.clone()));
                placeholders.push(InputPlaceholder::Formula(marker));
            }
        }
    }
    Some(TranslateInput {
        text: compose_input_text(&fragments),
        placeholders,
        original_tokens: Vec::new(),
    })
}

/// Strictly read-only TermExtraction input extraction from `&StylesAndFormulasIrDocument` (`J1`).
pub fn extract_document_facts(
    doc: &StylesAndFormulasIrDocument,
    math: &MathIndex,
    page_offset: usize,
    edges: &llm_only::SelectionEdges,
) -> Vec<Vec<TermParagraphFacts>> {
    let mut pages = llm_only::extract_paragraph_facts(doc);
    // Keep the source text for boundary detection. Marked values are for the
    // request only and may hide the actual beginning or end of a fragment.
    let mut inputs = Vec::with_capacity(pages.len());
    for (facts, page) in pages.iter_mut().zip(doc.pages()) {
        let number = page_offset + page.page_number().0 as usize;
        let mut prepared = vec![None; facts.len()];
        for (index, (row, paragraph)) in facts.iter_mut().zip(page.paragraphs()).enumerate() {
            (row.display_above, row.display_below) = math.adjacent_displays(number, index);
            if row.non_prose { continue; }
            let non_prose = llm_only::non_prose_source(paragraph, math.is_display_part(number, index));
            row.non_prose = non_prose || row.unicode.as_deref().is_some_and(caption_heading);
            if paragraph.source_artwork().is_some() || row.invisible_metadata
                || llm_only::preserve_source_layout(row.layout_label.as_deref()) || non_prose {
                row.unicode = None;
                continue;
            }
            row.source_page = Some(number);
            let (mut parts, _) = paragraph_parts(paragraph, page.formulas(), number);
            for part in &mut parts {
                if let ParagraphPart::Protected(marker) = part
                    && let Some(id) = math.inline_id(
                        number, index, marker.composition_range.start, marker.composition_range.end,
                    )
                {
                    marker.assign_inline_id(id);
                }
            }
            prepared[index] = term_input(parts).filter(|input| !input.text.is_empty());
            if prepared[index].is_none() {
                row.unicode = None;
            }
        }
        inputs.push(prepared);
    }
    if let Some(first) = pages.first_mut().filter(|_| page_offset == 0 && doc.pages()[0].page_number().0 == 0) {
        let page = &doc.pages()[0];
        let mut context = llm_only::page_paragraph_facts(page);
        for (facts, p) in context.iter_mut().zip(page.paragraphs()) {
            (facts.font_size, facts.has_superscript) = llm_only::byline_typography(p.content(), page.styles());
        }
        if let Some(byline) = author_names::reading_byline(&context, |_| None) {
            for (index, _) in byline.rows { first[index].unicode = None; }
        }
    }
    for (facts, page) in pages.iter_mut().zip(doc.pages()) {
        let number = page_offset + page.page_number().0 as usize + 1;
        llm_only::mark_source_selection_edges(page, facts, number, edges);
    }
    let (passages, _) = llm_only::body_passages(&pages, |_, _| false);
    for chain in passages {
        let first = chain[0];
        let last = chain.last().unwrap();
        let fragments = chain.iter().map(|part| {
            inputs[part.page][part.index].as_ref().expect("eligible term paragraph")
        }).collect::<Vec<_>>();
        let selected = submitted_passage_text(
            &fragments,
            pages[first.page][first.index].unselected_page_before,
            pages[last.page][last.index].unselected_page_after,
        );
        for part in chain {
            inputs[part.page][part.index] = None;
            pages[part.page][part.index].unicode = None;
        }
        pages[first.page][first.index].unicode = selected;
    }
    for (row, input) in pages.iter_mut().flatten().zip(inputs.into_iter().flatten()) {
        if row.unicode.is_some() && let Some(input) = input {
            row.unicode = submitted_selected_text(
                &input, row.unselected_page_before, row.unselected_page_after,
            );
        }
    }
    pages
}

pub fn batch_priority(token_count: usize) -> i64 {
    1_048_576 - token_count as i64
}

