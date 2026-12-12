//! Native planning and Python-compatible response interpretation for the
//! legacy LLM-only translation stage.

use babeldoc_ir::{
    FormulaPool, ParagraphLayoutRole, ParagraphOrigin, StylesAndFormulasIrDocument,
    StylesAndFormulasParagraph,
};

use super::ordinary::{PageTracking, ParagraphTracking};
use super::paragraph_helpers::{
    is_cid_paragraph, is_placeholder_only_paragraph, is_pure_numeric_paragraph,
};
use super::python_semantics::{
    PythonJsonValue as V, clean_json_output, json_dumps, levenshtein_distance_at_most,
};
use super::token_count::count_tokens;

pub const STAGE_NAME: &str = "Translate Paragraphs";

const PROMPT_TEMPLATE: &str = "$role_block\n\n## Structure Rules\n1. Keep **the same number of paragraphs as the input**.\n2. An input pair labeled `cross_column_body:<group>:start` and `cross_column_body:<group>:continuation` represents one original paragraph split at a column boundary. Translate each cross-column start/continuation pair as one continuous sentence. Read both pieces together for meaning and target-language word order, then return one output for each original id in source order. Keep the start output as the opening portion and the continuation output as the following portion, with no omissions or duplicated text. Preserve each piece's formulas and citation markers.\n3. Every paragraph without a cross-column label is an independent, fixed unit. Do NOT merge or split those paragraphs or move content between them.\n4. Within a paragraph or marked pair, you may adjust word order for fluency, but do NOT change the meaning. Keep every formula and citation marker attached to the same clause. Preserve the exact order and spelling of all placeholders and tags. Do not invent any new tags.\n5. Translate ALL human-readable content into $lang_out.\n6. If a paragraph contains <ref-part-N>…</ref-part-N> spans, they form one bibliography entry. Translate the titles and publication venues using the complete entry for context. Keep every <ref-N/> field and each span boundary exactly as supplied, and write nothing outside the spans.\n\n## Do NOT Modify\n- Tags (e.g., <style>, <b>, <code>): keep them exactly the same.  \n  *Translate tag-internal text except code blocks (<code>…</code>)*.\n- Placeholders: `{v1}`, `{name}`, `%s`, `%d`, `[[...]]`, `%%...%%` — keep exactly unchanged.\n- JSON keys or structure.\n\n$glossary_usage_rules_block\n## Output Format\nReturn a JSON array of the same length.  \nFor each item:\n- Keep the same \"id\" and remove other fields like \"input\" and \"layout_label\".\n- Add \"output\" with the translated text only.\n- No extra text, no ```json blocks.\n\n## Style\n- Produce fluent, professional $lang_out.\n- Preserve punctuation unless needed for target language fluency.\n\n### Example\nInput:\n[\n    {\n    \"id\": 0,\n    \"input\": \"{v1}<style id='2'>hello</style>, world!\",\n    \"layout_label\": \"text\"\n    }\n]\nOutput:\n[\n    {\n    \"id\": 0,\n    \"output\": \"{v1}<style id='2'>你好</style>，世界！\"\n    }\n]\n\n$contextual_hints_block\n\n$glossary_tables_block\n\n## Here is the input:\n\n$json_input_str";

pub fn render_batch_prompt(
    role_block: &str,
    lang_out: &str,
    json_input: &str,
    batch_text_for_glossary: &str,
    title: Option<(&str, &str)>,
    local_title: Option<(&str, &str)>,
    glossaries: &[super::glossary::Glossary],
) -> String {
    let mut contextual_lines = Vec::new();
    if let Some((_, text)) = title {
        contextual_lines.push(format!("1. First title in full text: {text}"));
    }
    if let Some((local_id, text)) = local_title {
        if title.is_none_or(|(title_id, _)| title_id != local_id) {
            contextual_lines.push(format!(
                "{}. The most recent title is: {text}",
                contextual_lines.len() + 1
            ));
        }
    }
    let contextual_hints_block = if contextual_lines.is_empty() {
        String::new()
    } else {
        format!(
            "## Contextual Hints for Better Translation\n{}\n",
            contextual_lines.join("\n")
        )
    };
    let mut by_name = Vec::<(String, Vec<(String, String)>)>::new();
    for glossary in glossaries {
        let mut entries = glossary.active_entries_for_text(batch_text_for_glossary);
        entries.sort();
        if !entries.is_empty() {
            by_name.push((glossary.name.clone(), entries));
        }
    }
    let glossary_usage_rules_block = if by_name.is_empty() {
        String::new()
    } else {
        "## Glossary\nIf a glossary is provided:\n- Always use the exact target term.\n- Apply glossary items even inside tags or when broken by hyphens/line breaks.\n- If glossary does NOT include a term, translate it naturally.\n\n".into()
    };
    let mut tables = Vec::new();
    if !by_name.is_empty() {
        tables.extend(["## Glossary Tables".into(), String::new()]);
        for (name, entries) in by_name {
            tables.push(format!("### Glossary: {name}"));
            tables.push(String::new());
            tables.push("| Source Term | Target Term |\n|-------------|-------------|".into());
            for (source, target) in entries {
                tables.push(format!("| {source} | {target} |"));
            }
            tables.push(String::new());
        }
    }
    let glossary_tables_block = tables.join("\n");
    let mut values = std::collections::HashMap::new();
    values.insert("role_block", role_block);
    values.insert("lang_out", lang_out);
    values.insert(
        "glossary_usage_rules_block",
        glossary_usage_rules_block.as_str(),
    );
    values.insert("contextual_hints_block", contextual_hints_block.as_str());
    values.insert("glossary_tables_block", glossary_tables_block.as_str());
    values.insert("json_input_str", json_input);
    super::python_semantics::template_substitute(PROMPT_TEMPLATE, &values)
        .unwrap_or_else(|_| String::new())
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParagraphFacts {
    pub debug_id: Option<String>,
    pub unicode: Option<String>,
    pub layout_label: Option<String>,
    pub cid: bool,
    pub pure_numeric: bool,
    pub placeholder_only: bool,
    pub invisible_metadata: bool,
    pub box_x: Option<f64>,
    pub box_y2: Option<f64>,
    pub title: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ParagraphId {
    pub page: usize,
    pub index: usize,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum GroupKind {
    CrossPage,
    CrossColumn,
    Page,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BatchPlan {
    pub kind: GroupKind,
    pub id: usize,
    pub paragraphs: Vec<ParagraphId>,
    pub token_count: usize,
}

pub fn is_body(label: Option<&str>) -> bool {
    matches!(label, Some("text" | "plain text" | "paragraph_hybrid"))
        || label.is_some_and(|label| label.starts_with("cross_column_body:"))
}

fn cross_column_part(label: Option<&str>) -> Option<(usize, &str)> {
    let suffix = label?.strip_prefix("cross_column_body:")?;
    let (group, part) = suffix.split_once(':')?;
    Some((group.parse().ok()?, part))
}

pub fn is_body_role(role: &ParagraphLayoutRole) -> bool {
    matches!(role, ParagraphLayoutRole::LlmBody)
}

fn preserve_source_layout(label: Option<&str>) -> bool {
    matches!(
        label,
        Some("abandon" | "header" | "page_header" | "page_header_hybrid" | "footer" | "page_footer")
    )
}

pub fn paragraph_facts_from_ir(
    paragraph: &StylesAndFormulasParagraph,
    formulas: &FormulaPool,
) -> ParagraphFacts {
    let (debug_id, layout_label, title) = match paragraph.origin() {
        ParagraphOrigin::DocumentText {
            debug_id,
            layout_role,
            raw_layout_label,
            ..
        } => (
            Some(debug_id.0.clone()),
            Some(raw_layout_label.clone()),
            matches!(layout_role, ParagraphLayoutRole::Title),
        ),
        ParagraphOrigin::ContentFilterHint { .. } => (None, None, false),
    };
    ParagraphFacts {
        debug_id,
        unicode: paragraph.unicode().clone(),
        layout_label,
        cid: is_cid_paragraph(paragraph, formulas),
        pure_numeric: is_pure_numeric_paragraph(paragraph),
        placeholder_only: is_placeholder_only_paragraph(paragraph),
        invisible_metadata: *paragraph.ocr_state()
            == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip,
        box_x: paragraph.bounding_box().map(|b| b.x),
        box_y2: paragraph.bounding_box().map(|b| b.y2),
        title,
    }
}

pub fn extract_paragraph_facts(doc: &StylesAndFormulasIrDocument) -> Vec<Vec<ParagraphFacts>> {
    doc.pages()
        .iter()
        .map(|page| {
            page.paragraphs()
                .iter()
                .map(|p| paragraph_facts_from_ir(p, page.formulas()))
                .collect()
        })
        .collect()
}

pub fn stage_total(pages: &[Vec<ParagraphFacts>]) -> usize {
    pages
        .iter()
        .flatten()
        .filter(|p| p.debug_id.is_some() && p.unicode.is_some())
        .count()
}

fn eligible(p: &ParagraphFacts, min_text_length: usize, body: bool, author: bool) -> bool {
    !p.invisible_metadata
        && p.debug_id.is_some()
        && p.unicode
            .as_ref()
            .is_some_and(|s| s.chars().count() >= min_text_length)
        && !p.cid
        && !author
        && !preserve_source_layout(p.layout_label.as_deref())
        && (!body || is_body(p.layout_label.as_deref()))
}

fn looks_like_author_list(text: &str) -> bool {
    let mut without_placeholders = String::with_capacity(text.len());
    let mut in_placeholder = false;
    for character in text.chars() {
        match character {
            '{' => in_placeholder = true,
            '}' => in_placeholder = false,
            _ if !in_placeholder => without_placeholders.push(character),
            _ => {}
        }
    }
    let names = without_placeholders
        .split([',', ';'])
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect::<Vec<_>>();
    if !(2..=20).contains(&names.len()) || text.chars().count() > 240 {
        return false;
    }
    names.iter().all(|name| {
        let name = name.trim_end_matches(|character: char| {
            matches!(character, '*' | '∗' | '†' | '‡' | '0'..='9')
        });
        let parts = name.split_whitespace().collect::<Vec<_>>();
        (2..=4).contains(&parts.len())
            && parts.iter().all(|part| {
                part.chars()
                    .all(|character| character.is_alphabetic() || matches!(character, '-' | '\'' | '.'))
            })
    })
}

fn author_rows(paragraphs: &[ParagraphFacts]) -> std::collections::HashSet<usize> {
    let Some((title_index, title)) = paragraphs.iter().enumerate().find(|(_, paragraph)| {
        paragraph.title
            && paragraph
                .unicode
                .as_deref()
                .is_some_and(|text| text.split_whitespace().count() >= 5)
    }) else {
        return std::collections::HashSet::new();
    };
    if title.unicode.as_deref().is_none_or(|text| text.chars().count() < 25) {
        return std::collections::HashSet::new();
    }
    let candidate_index = title_index + 1;
    let Some(candidate) = paragraphs.get(candidate_index) else {
        return std::collections::HashSet::new();
    };
    if !is_body(candidate.layout_label.as_deref())
        || !candidate
            .unicode
            .as_deref()
            .is_some_and(looks_like_author_list)
    {
        return std::collections::HashSet::new();
    }
    [candidate_index].into_iter().collect()
}

/// Produces submissions in source order. `multi_paragraph_id` is assigned at
/// submission time, before any worker can finish.
pub fn plan_batches(pages: &[Vec<ParagraphFacts>], min_text_length: usize) -> Vec<BatchPlan> {
    let mut translated = std::collections::HashSet::<ParagraphId>::new();
    let authors = pages.iter().map(|page| author_rows(page)).collect::<Vec<_>>();
    let mut batches = Vec::new();
    let mut next_id = 1usize;
    for page in 0..pages.len().saturating_sub(1) {
        let left = pages[page]
            .iter()
            .enumerate()
            .filter(|(index, p)| {
                eligible(p, min_text_length, true, authors[page].contains(index))
            })
            .map(|(index, _)| ParagraphId { page, index })
            .filter(|id| !translated.contains(id))
            .last();
        let right = pages[page + 1]
            .iter()
            .enumerate()
            .find(|(index, p)| {
                eligible(
                    p,
                    min_text_length,
                    true,
                    authors[page + 1].contains(index),
                )
            })
            .map(|(index, _)| ParagraphId {
                page: page + 1,
                index,
            })
            .filter(|id| !translated.contains(id));
        if let (Some(left), Some(right)) = (left, right) {
            let token_count = [left, right]
                .iter()
                .map(|id| {
                    pages[id.page][id.index]
                        .unicode
                        .as_deref()
                        .unwrap_or_default()
                })
                .map(count_tokens)
                .sum();
            translated.insert(left);
            translated.insert(right);
            batches.push(BatchPlan {
                kind: GroupKind::CrossPage,
                id: next_id,
                paragraphs: vec![left, right],
                token_count,
            });
            next_id += 1;
        }
    }
    for (page, values) in pages.iter().enumerate() {
        let body = values
            .iter()
            .enumerate()
            .filter(|(index, p)| {
                eligible(p, min_text_length, true, authors[page].contains(index))
            })
            .map(|(index, _)| ParagraphId { page, index })
            .filter(|id| !translated.contains(id))
            .collect::<Vec<_>>();
        for pair in body.windows(2) {
            let first = pair[0];
            let second = pair[1];
            if translated.contains(&first) || translated.contains(&second) {
                continue;
            }
            let first_facts = &pages[first.page][first.index];
            let second_facts = &pages[second.page][second.index];
            let marked_pair = matches!(
                (
                    cross_column_part(first_facts.layout_label.as_deref()),
                    cross_column_part(second_facts.layout_label.as_deref()),
                ),
                (Some((first_group, "start")), Some((second_group, "continuation")))
                    if first_group == second_group
            );
            if !marked_pair
                || !matches!((first_facts.box_x, second_facts.box_x), (Some(left), Some(right)) if right - left > 40.0)
            {
                continue;
            }
            let y1 = first_facts.box_y2;
            let y2 = second_facts.box_y2;
            if !matches!((y1, y2), (Some(a), Some(b)) if b - a > 20.0) {
                continue;
            }
            let token_count = [first, second]
                .iter()
                .map(|id| {
                    pages[id.page][id.index]
                        .unicode
                        .as_deref()
                        .unwrap_or_default()
                })
                .map(count_tokens)
                .sum();
            translated.insert(first);
            translated.insert(second);
            batches.push(BatchPlan {
                kind: GroupKind::CrossColumn,
                id: next_id,
                paragraphs: vec![first, second],
                token_count,
            });
            next_id += 1;
        }
    }
    for (page, values) in pages.iter().enumerate() {
        let mut group = Vec::new();
        let mut tokens = 0usize;
        for (index, paragraph) in values.iter().enumerate() {
            let id = ParagraphId { page, index };
            if translated.contains(&id) {
                continue;
            }
            if paragraph.invisible_metadata
                || paragraph.debug_id.is_none()
                || paragraph.unicode.is_none()
            {
                continue;
            }
            if paragraph.cid {
                continue;
            }
            if authors[page].contains(&index)
                || preserve_source_layout(paragraph.layout_label.as_deref())
            {
                continue;
            }
            let text = paragraph.unicode.as_deref().unwrap_or_default();
            if text.chars().count() < min_text_length
                || paragraph.pure_numeric
                || paragraph.placeholder_only
            {
                continue;
            }
            tokens += count_tokens(text);
            group.push(id);
            if paragraph.title {
                // Recent-title selection is maintained by the bridge while scanning.
            }
            if tokens > 200 || group.len() > 5 {
                batches.push(BatchPlan {
                    kind: GroupKind::Page,
                    id: next_id,
                    paragraphs: std::mem::take(&mut group),
                    token_count: tokens,
                });
                next_id += 1;
                tokens = 0;
            }
        }
        if !group.is_empty() {
            batches.push(BatchPlan {
                kind: GroupKind::Page,
                id: next_id,
                paragraphs: group,
                token_count: tokens,
            });
            next_id += 1;
        }
    }
    batches
}

pub fn batch_json(
    values: &[(String, Option<String>, Option<String>)],
    formula_hints: bool,
) -> String {
    let items = values
        .iter()
        .enumerate()
        .map(|(id, (input, label, hint))| {
            let mut fields = vec![
                ("id".into(), V::Integer(id.to_string())),
                ("input".into(), V::String(input.clone())),
                (
                    "layout_label".into(),
                    label.clone().map_or(V::Null, V::String),
                ),
            ];
            if formula_hints && let Some(hint) = hint {
                fields.push(("formula_placeholders_hint".into(), V::String(hint.clone())));
            }
            V::Object(fields)
        })
        .collect();
    json_dumps(&V::Array(items))
}

#[derive(Clone, Debug, PartialEq)]
pub struct InterpretedItem {
    pub id: usize,
    pub output: String,
    pub input_index: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InterpretResult {
    pub items: Vec<InterpretedItem>,
    pub fallback_indices: Vec<usize>,
    pub fallback_errors: Vec<(usize, String, bool)>,
    pub processed: usize,
    pub ok_count: usize,
    pub fallback_count: usize,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DocumentTracking {
    pub cross_page: Vec<PageTracking>,
    pub cross_column: Vec<PageTracking>,
    pub page: Vec<PageTracking>,
}

impl DocumentTracking {
    pub fn new(page_lengths: &[usize]) -> Self {
        Self {
            cross_page: Vec::new(),
            cross_column: Vec::new(),
            page: page_lengths
                .iter()
                .map(|length| PageTracking {
                    paragraph: vec![ParagraphTracking::default(); *length],
                })
                .collect(),
        }
    }

    pub fn new_group(&mut self, kind: GroupKind, paragraph_count: usize) -> &mut PageTracking {
        let values = match kind {
            GroupKind::CrossPage => &mut self.cross_page,
            GroupKind::CrossColumn => &mut self.cross_column,
            GroupKind::Page => &mut self.page,
        };
        values.push(PageTracking {
            paragraph: vec![ParagraphTracking::default(); paragraph_count],
        });
        values.last_mut().expect("just pushed tracking group")
    }

    pub fn to_json(&self) -> String {
        use super::ordinary::LlmTracking;
        use super::python_semantics::{PythonJsonValue as V, json_dumps};
        fn convert(page: &PageTracking) -> V {
            let paragraphs = page
                .paragraph
                .iter()
                .filter_map(|item| {
                    let (Some(input), Some(pdf_unicode)) = (&item.input, &item.pdf_unicode) else {
                        return None;
                    };
                    Some(V::Object(vec![
                        ("input".into(), V::String(input.clone())),
                        (
                            "output".into(),
                            item.output.clone().map_or(V::Null, V::String),
                        ),
                        ("pdf_unicode".into(), V::String(pdf_unicode.clone())),
                        (
                            "llm_translate_trackers".into(),
                            V::Array(
                                item.llm_translate_trackers
                                    .iter()
                                    .map(LlmTracking::to_json_value)
                                    .collect(),
                            ),
                        ),
                        (
                            "placeholders".into(),
                            V::Array(
                                item.placeholders
                                    .iter()
                                    .map(|v| v.to_json_value())
                                    .collect(),
                            ),
                        ),
                        (
                            "multi_paragraph_id".into(),
                            item.multi_paragraph_id
                                .map(|v| V::Integer(v.to_string()))
                                .unwrap_or(V::Null),
                        ),
                        (
                            "multi_paragraph_index".into(),
                            item.multi_paragraph_index
                                .map(|v| V::Integer(v.to_string()))
                                .unwrap_or(V::Null),
                        ),
                        (
                            "original_placeholders".into(),
                            pairs_to_object(&item.original_placeholders),
                        ),
                        (
                            "removed_hallucinated_placeholders".into(),
                            pairs_to_object(&item.removed_hallucinated_placeholders),
                        ),
                    ]))
                })
                .collect();
            V::Object(vec![("paragraph".into(), V::Array(paragraphs))])
        }
        fn pairs_to_object(values: &[(String, usize)]) -> V {
            V::Object(
                values
                    .iter()
                    .map(|(key, value)| (key.clone(), V::Integer(value.to_string())))
                    .collect(),
            )
        }
        json_dumps(&V::Object(vec![
            (
                "cross_page".into(),
                V::Array(self.cross_page.iter().map(convert).collect()),
            ),
            (
                "cross_column".into(),
                V::Array(self.cross_column.iter().map(convert).collect()),
            ),
            (
                "page".into(),
                V::Array(self.page.iter().map(convert).collect()),
            ),
        ]))
    }
}

/// Validate the complete ID mapping before accepting any paragraph from a batch.
pub fn interpret_response(
    response: &str,
    inputs: &[String],
    disable_same_text_fallback: bool,
) -> InterpretResult {
    let parsed = match super::python_semantics::json_loads(clean_json_output(response).trim()) {
        Ok(value) => value,
        Err(error) => {
            return InterpretResult {
                items: vec![],
                fallback_indices: (0..inputs.len()).collect(),
                fallback_errors: vec![],
                processed: 0,
                ok_count: 0,
                fallback_count: 0,
                error: Some(python_json_error(response, &error.to_string())),
            };
        }
    };
    let parsed = match parsed {
        V::Object(fields)
            if fields
                .iter()
                .rfind(|(k, _)| k == "output")
                .or_else(|| fields.iter().rfind(|(k, _)| k == "input"))
                .is_some_and(|(_, value)| truthy(value)) =>
        {
            V::Array(vec![V::Object(fields)])
        }
        value => value,
    };
    let values = match parsed {
        V::Array(values) => values,
        _ => {
            return InterpretResult {
                items: vec![],
                fallback_indices: (0..inputs.len()).collect(),
                fallback_errors: vec![],
                processed: 0,
                ok_count: 0,
                fallback_count: 0,
                error: Some("'{}' object is not iterable".into()),
            };
        }
    };
    let mut results = Vec::with_capacity(inputs.len());
    let mut seen = vec![false; inputs.len()];
    for item in values {
        let V::Object(fields) = item else {
            return InterpretResult {
                items: vec![],
                fallback_indices: (0..inputs.len()).collect(),
                fallback_errors: vec![],
                processed: 0,
                ok_count: 0,
                fallback_count: 0,
                error: Some("list indices must be integers or slices, not str".into()),
            };
        };
        let index = fields.iter().find(|(key, _)| key == "id").and_then(|(_, id)| {
            if let V::Integer(raw) = id { raw.parse::<usize>().ok() } else { None }
        });
        let Some(index) = index.filter(|&id| id < inputs.len()) else {
            return InterpretResult {
                items: vec![],
                fallback_indices: (0..inputs.len()).collect(),
                fallback_errors: vec![],
                processed: 0,
                ok_count: 0,
                fallback_count: 0,
                error: Some("Invalid translation paragraph ID".into()),
            };
        };
        if std::mem::replace(&mut seen[index], true) {
            return InterpretResult {
                items: vec![],
                fallback_indices: (0..inputs.len()).collect(),
                fallback_errors: vec![],
                processed: 0,
                ok_count: 0,
                fallback_count: 0,
                error: Some("Duplicate translation paragraph ID".into()),
            };
        }
        let output = fields.into_iter().rfind(|(key, _)| key == "output").map(|(_, v)| v);
        results.push((index, output));
    }
    if results.len() != inputs.len() {
        return InterpretResult {
            items: vec![],
            fallback_indices: (0..inputs.len()).collect(),
            fallback_errors: vec![],
            processed: 0,
            ok_count: 0,
            fallback_count: 0,
            error: Some(format!(
                "Translation results length mismatch. Expected: {}, Got: {}",
                inputs.len(),
                results.len()
            )),
        };
    }
    let mut items = Vec::new();
    let mut fallback_errors = Vec::new();
    let mut fallback_indices = Vec::new();
    let mut processed = 0;
    let mut ok_count = 0;
    let mut fallback_count = 0;
    for (index, output) in results {
        processed += 1;
        let Some(V::String(translated)) = output else {
            fallback_count += 1;
            fallback_indices.push(index);
            continue;
        };
        let translated = collapse_punctuation(&translated);
        let source = collapse_punctuation(&inputs[index]);
        let in_tokens = count_tokens(&source);
        let out_tokens = count_tokens(&translated);
        let same_as_input = !disable_same_text_fallback && source.trim() == translated.trim();
        let reference = inputs[index].starts_with("<ref-part-0>");
        let too_long_or_short = translated.trim().is_empty() || !reference
            && (in_tokens == 0
                || !(0.3 < out_tokens as f64 / in_tokens as f64
                    && (out_tokens as f64 / in_tokens as f64) < 3.0));
        let edit_distance = if !reference
            && !disable_same_text_fallback
            && !same_as_input
            && !too_long_or_short
            && in_tokens > 20
        {
            levenshtein_distance_at_most(&inputs[index], &translated, 4)
        } else {
            None
        };
        let too_similar = edit_distance.is_some();
        let valid = !same_as_input && !too_long_or_short && !too_similar;
        if valid {
            ok_count += 1;
            items.push(InterpretedItem {
                id: index,
                output: translated,
                input_index: index,
            });
        } else if same_as_input {
            fallback_count += 1;
            fallback_indices.push(index);
            fallback_errors.push((
                index,
                "Translation result is the same as input, fallback.".into(),
                true,
            ));
        } else if too_long_or_short {
            fallback_count += 1;
            fallback_indices.push(index);
            fallback_errors.push((index, format!("Translation result is too long or too short. Input: {in_tokens}, Output: {out_tokens}"), true));
        } else if let Some(distance) = edit_distance {
            fallback_count += 1;
            fallback_indices.push(index);
            fallback_errors.push((index, format!("Translation result edit distance is too small. distance: {distance}, input: {}, output: {translated}", inputs[index]), true));
        }
    }
    InterpretResult {
        items,
        fallback_indices,
        fallback_errors,
        processed,
        ok_count,
        fallback_count,
        error: None,
    }
}

fn python_json_error(response: &str, parser_error: &str) -> String {
    if parser_error.starts_with("invalid literal at byte") {
        let column = response
            .chars()
            .take_while(|character| character.is_whitespace())
            .count()
            + 1;
        let offset = column - 1;
        return format!("Expecting value: line 1 column {column} (char {offset})");
    }
    parser_error.to_owned()
}

fn truthy(value: &V) -> bool {
    match value {
        V::Null => false,
        V::Bool(v) => *v,
        V::Integer(v) => v != "0",
        V::Float(v) => *v != 0.0,
        V::String(v) => !v.is_empty(),
        V::Array(v) => !v.is_empty(),
        V::Object(v) => !v.is_empty(),
    }
}

fn collapse_punctuation(value: &str) -> String {
    let chars = value.chars().collect::<Vec<_>>();
    let mut out = String::new();
    let mut index = 0;
    while index < chars.len() {
        if matches!(chars[index], '.' | ' ' | '。' | '…' | '，') {
            let start = index;
            while index < chars.len() && matches!(chars[index], '.' | ' ' | '。' | '…' | '，') {
                index += 1;
            }
            if index - start >= 20 {
                out.push('.');
            } else {
                out.extend(&chars[start..index]);
            }
        } else {
            out.push(chars[index]);
            index += 1;
        }
    }
    out
}

#[cfg(test)]
mod cross_column_tests {
    use super::*;

    fn paragraph(index: usize, label: &str, text: &str, x: f64, y2: f64) -> ParagraphFacts {
        ParagraphFacts {
            debug_id: Some(format!("{index:05}")),
            unicode: Some(text.to_owned()),
            layout_label: Some(label.to_owned()),
            box_x: Some(x),
            box_y2: Some(y2),
            ..Default::default()
        }
    }

    #[test]
    fn plans_one_batch_for_the_marked_left_to_right_continuation() {
        let pages = vec![vec![
            paragraph(1, "cross_column_body:0:start", "unfinished phrase at a certain", 37., 155.),
            paragraph(2, "footnote", "corresponding authors", 40., 70.),
            paragraph(3, "cross_column_body:0:continuation", "wavelength and the continued body text", 306., 408.),
        ]];

        let batches = plan_batches(&pages, 8);

        let cross_column = batches
            .iter()
            .find(|batch| batch.kind == GroupKind::CrossColumn)
            .expect("the marked continuation should share one translation request");
        assert_eq!(cross_column.paragraphs, [
            ParagraphId { page: 0, index: 0 },
            ParagraphId { page: 0, index: 2 },
        ]);
    }

    #[test]
    fn does_not_infer_a_cross_column_batch_from_vertical_gap_alone() {
        let pages = vec![vec![
            paragraph(1, "plain text", "a paragraph that ends normally.", 37., 155.),
            paragraph(2, "plain text", "another paragraph in a different region.", 306., 408.),
        ]];

        let batches = plan_batches(&pages, 8);

        assert!(batches.iter().all(|batch| batch.kind != GroupKind::CrossColumn));
    }
}

