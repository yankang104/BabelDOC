//! Native planning and Python-compatible response interpretation for the
//! legacy LLM-only translation stage.

use babeldoc_ir::{
    FormulaPool, ParagraphLayoutRole, ParagraphOrigin, StylePool, StylesAndFormulasIrDocument,
    StylesAndFormulasParagraph, StylesAndFormulasParagraphContent,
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

const PROMPT_TEMPLATE: &str = r#"$role_block
Translate all prose into fluent, professional $lang_out. Keep each paragraph independent. Preserve meaning, data, units, signs, citations, placeholder spelling and tag order. Keep markers with their clauses. Translate text within tags except code. Never invent tags.
$special_rules
$glossary_usage_rules_block$contextual_hints_block
$glossary_tables_block
Return only a JSON array with exactly one {"id": integer, "output": "translation"} per input. Copy each id unchanged. No explanation or Markdown.
## Here is the input:

$json_input_str"#;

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
    let mut rules = String::new();
    if json_input.contains("cross_column_body:") {
        rules.push_str("Translate each cross-column start/continuation pair as one continuous sentence. Return both parts in order, keeping each part’s markers and id. Do not omit or duplicate text.\n");
    }
    if json_input.contains("<ref-part-") {
        rules.push_str("Translate bibliography titles and venues in context. Keep <ref-N/> fields and <ref-part-N> span boundaries exactly. Write nothing outside the spans.\n");
    }
    values.insert("special_rules", rules.as_str());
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
    pub font_size: Option<f64>,
    pub has_superscript: bool,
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

pub fn reference_layout(label: Option<&str>) -> bool {
    matches!(
        label,
        Some("reference_content" | "reference_hybrid" | "reference")
    ) || label.is_some_and(|value| value.starts_with("reference_entry:"))
}

pub fn preserve_source_layout(label: Option<&str>) -> bool {
    reference_layout(label)
        || matches!(
            label,
            Some(
                "abandon"
                    | "header"
                    | "page_header"
                    | "page_header_hybrid"
                    | "footer"
                    | "page_footer"
                    | "page_footer_hybrid"
                    | "affiliation"
            )
        )
}

/// Largest styled source run and whether a smaller run suggests a byline marker.
pub fn byline_typography(
    content: &[StylesAndFormulasParagraphContent],
    styles: &StylePool,
) -> (Option<f64>, bool) {
    let mut sizes = content.iter().filter_map(|part| match part {
        StylesAndFormulasParagraphContent::StyledSourceText { value } => {
            styles.get(*value.style()).font_size
        }
        StylesAndFormulasParagraphContent::Formula { .. } => None,
    });
    let largest = sizes.clone().max_by(f64::total_cmp);
    let has_superscript = largest.is_some_and(|size| sizes.any(|s| s < 0.85 * size));
    (largest, has_superscript)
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
        ..Default::default()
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
        && !p.pure_numeric
        && !p.placeholder_only
        && (!body || is_body(p.layout_label.as_deref()))
}

/// Produces submissions in source order. `multi_paragraph_id` is assigned at
/// submission time, before any worker can finish.
pub fn plan_batches(pages: &[Vec<ParagraphFacts>], min_text_length: usize) -> Vec<BatchPlan> {
    let authors = pages
        .first()
        .and_then(|page| super::author_names::detect(page, |_| None));
    let mut filtered = pages.to_vec();
    for p in filtered.iter_mut().flatten() {
        if preserve_source_layout(p.layout_label.as_deref())
            || p.unicode
                .as_deref()
                .is_some_and(super::paragraph_helpers::preserve_source_text)
        {
            p.unicode = None;
        }
    }
    plan_body_batches(&filtered, min_text_length, authors.as_ref())
}

pub fn plan_body_batches(
    pages: &[Vec<ParagraphFacts>],
    min_text_length: usize,
    byline: Option<&super::author_names::Byline>,
) -> Vec<BatchPlan> {
    let mut translated = std::collections::HashSet::<ParagraphId>::new();
    let author =
        |page, index| page == 0 && byline.is_some_and(|b| b.rows.iter().any(|(i, _)| *i == index));
    let mut batches = Vec::new();
    let mut next_id = 1usize;
    for page in 0..pages.len().saturating_sub(1) {
        let left = pages[page]
            .iter()
            .enumerate()
            .filter(|(index, p)| eligible(p, min_text_length, true, author(page, *index)))
            .map(|(index, _)| ParagraphId { page, index })
            .filter(|id| !translated.contains(id))
            .last();
        let right = pages[page + 1]
            .iter()
            .enumerate()
            .find(|(index, p)| eligible(p, min_text_length, true, author(page + 1, *index)))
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
            .filter(|(index, p)| eligible(p, min_text_length, true, author(page, *index)))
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
            if author(page, index) {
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

/// Only unique in-range integer IDs can identify a translation. Never pair by position.
pub fn interpret_response(
    response: &str,
    inputs: &[String],
    disable_same_text_fallback: bool,
) -> InterpretResult {
    let parsed = match super::python_semantics::json_loads_pairs(clean_json_output(response).trim())
    {
        Ok(value) => value,
        Err(error) => {
            return InterpretResult {
                items: vec![],
                fallback_indices: (0..inputs.len()).collect(),
                fallback_errors: vec![],
                processed: 0,
                ok_count: 0,
                fallback_count: inputs.len(),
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
                fallback_count: inputs.len(),
                error: Some("'{}' object is not iterable".into()),
            };
        }
    };
    let mut results = Vec::with_capacity(inputs.len());
    let mut occurrences = vec![0usize; inputs.len()];
    for item in values {
        let V::Object(fields) = item else { continue };
        let mut index = None;
        let mut id_count = 0;
        for (_, value) in fields.iter().filter(|(key, _)| key == "id") {
            id_count += 1;
            if let V::Integer(raw) = value
                && let Ok(id) = raw.parse::<usize>()
                && id < inputs.len()
            {
                occurrences[id] += 1;
                index = Some(id);
            }
        }
        let Some(index) = index else { continue };
        if id_count != 1 || fields.iter().filter(|(k, _)| k == "output").count() != 1 {
            continue;
        }
        let output = fields
            .into_iter()
            .find(|(key, _)| key == "output")
            .map(|(_, v)| v);
        results.push((index, output));
    }
    let mut items = Vec::new();
    let mut fallback_errors = Vec::new();
    let mut fallback_indices = Vec::new();
    let mut processed = 0;
    let mut ok_count = 0;
    let mut fallback_count = 0;
    for (index, output) in results {
        if occurrences[index] != 1 {
            continue;
        }
        processed += 1;
        let Some(V::String(translated)) = output else {
            fallback_count += 1;
            fallback_indices.push(index);
            continue;
        };
        let translated = collapse_punctuation(&translated);
        let source = collapse_punctuation(&inputs[index]);
        if !super::ordinary::preserves_values(&source, &translated) {
            fallback_count += 1;
            fallback_indices.push(index);
            fallback_errors.push((
                index,
                "Numeric value, unit or citation changed.".into(),
                true,
            ));
            continue;
        }
        let in_tokens = count_tokens(&source);
        let out_tokens = count_tokens(&translated);
        let same_as_input = !disable_same_text_fallback && source.trim() == translated.trim();
        let reference = inputs[index].starts_with("<ref-part-0>");
        // One common English word can be a single token and several CJK tokens.
        // Allow a bounded margin for short headings, and require independent
        // character-length evidence before accepting unusually dense output.
        let dense_translation = out_tokens <= in_tokens.saturating_mul(4).saturating_add(6)
            && translated.chars().count() <= source.chars().count()
            && translated.chars().any(|c| matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}' | '\u{ac00}'..='\u{d7af}'));
        let too_long_or_short = translated.trim().is_empty()
            || !reference
                && (in_tokens == 0
                    || out_tokens * 10 <= in_tokens * 3
                    || out_tokens >= in_tokens * 3 && !dense_translation);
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
    let mut accounted = vec![false; inputs.len()];
    for index in items
        .iter()
        .map(|i| i.id)
        .chain(fallback_indices.iter().copied())
    {
        accounted[index] = true;
    }
    for (index, seen) in accounted.into_iter().enumerate() {
        if !seen {
            processed += 1;
            fallback_count += 1;
            fallback_indices.push(index);
            fallback_errors.push((
                index,
                "Missing or ambiguous paragraph ID or output.".into(),
                true,
            ));
        }
    }
    fallback_indices.sort_unstable();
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
    fn keeps_unique_results_when_one_id_is_missing_or_ambiguous() {
        let inputs = ["Left side".into(), "Middle".into(), "Right side".into()];
        for response in [
            r#"[{"id":2,"output":"右侧"},{"id":0,"output":"左侧"}]"#,
            r#"[{"id":2,"output":"右侧"},{"id":1,"output":"中间"},{"id":0,"output":"左侧"},{"id":1,"output":"中央"},{"id":99,"output":"多余"}]"#,
        ] {
            let result = interpret_response(response, &inputs, false);
            assert_eq!(result.fallback_indices, [1]);
            assert_eq!(
                result
                    .items
                    .iter()
                    .map(|item| (item.id, item.output.as_str()))
                    .collect::<Vec<_>>(),
                [(2, "右侧"), (0, "左侧")]
            );
        }
    }

    #[test]
    fn formula_or_style_wrappers_cannot_hide_corrupted_values() {
        let inputs = ["The readout fidelity is 99<b3002>.</b3002>63%, compared with 87%.".into()];
        let result = interpret_response(
            r#"[{"id":0,"output":"读出保真度为89<b3002>.</b3002>63%，而对照值为87%。"}]"#,
            &inputs,
            false,
        );
        assert_eq!(result.fallback_indices, [0]);
    }

    #[test]
    fn plans_one_batch_for_the_marked_left_to_right_continuation() {
        let pages = vec![vec![
            paragraph(
                1,
                "cross_column_body:0:start",
                "unfinished phrase at a certain",
                37.,
                155.,
            ),
            paragraph(2, "footnote", "corresponding authors", 40., 70.),
            paragraph(
                3,
                "cross_column_body:0:continuation",
                "wavelength and the continued body text",
                306.,
                408.,
            ),
        ]];

        let batches = plan_batches(&pages, 8);

        let cross_column = batches
            .iter()
            .find(|batch| batch.kind == GroupKind::CrossColumn)
            .expect("the marked continuation should share one translation request");
        assert_eq!(
            cross_column.paragraphs,
            [
                ParagraphId { page: 0, index: 0 },
                ParagraphId { page: 0, index: 2 },
            ]
        );
    }

    #[test]
    fn does_not_infer_a_cross_column_batch_from_vertical_gap_alone() {
        let pages = vec![vec![
            paragraph(
                1,
                "plain text",
                "a paragraph that ends normally.",
                37.,
                155.,
            ),
            paragraph(
                2,
                "plain text",
                "another paragraph in a different region.",
                306.,
                408.,
            ),
        ]];

        let batches = plan_batches(&pages, 8);

        assert!(
            batches
                .iter()
                .all(|batch| batch.kind != GroupKind::CrossColumn)
        );
    }
}
