//! Native planning and Python-compatible response interpretation for the
//! legacy LLM-only translation stage.

use babeldoc_ir::{
    FormulaPool, ParagraphLayoutRole, ParagraphOrigin, StylePool, StylesAndFormulasIrDocument,
    StylesAndFormulasParagraph, StylesAndFormulasParagraphContent,
};

use crate::shared::layout_helper::is_list_item;
use super::ordinary::{PageTracking, ParagraphTracking};
use super::paragraph_helpers::{
    is_cid_paragraph, is_placeholder_only_paragraph, is_pure_numeric_paragraph,
};
use super::python_semantics::{
    PythonJsonValue as V, clean_json_output, json_dumps, json_loads_pairs,
};
use super::token_count::count_tokens;

pub const STAGE_NAME: &str = "Translate Paragraphs";
pub const PAGE_BREAK: &str = "<page-break/>";
pub const COLUMN_BREAK: &str = "<column-break/>";

pub fn is_caption(label: Option<&str>) -> bool {
    matches!(label, Some("figure_caption" | "table_caption" | "caption" | "caption_hybrid" | "chart_title"))
}

// A publisher may insert a whole sheet of figures or tables mid-sentence.
// Require a caption and no intervening prose, section, bibliography or
// unidentified region. Short axis labels and numeric cells are harmless.
fn illustration_sheet(rows: &[ParagraphFacts]) -> bool {
    let mut caption = false;
    for row in rows {
        if row.title { return false; }
        match row.layout_label.as_deref() {
            label if is_caption(label) => caption = true,
            Some("abandon" | "header" | "page_header" | "page_header_hybrid" | "footer" | "page_footer" | "page_footer_hybrid") => (),
            Some("fallback_line") if row.unicode.as_deref().is_none_or(|t| t.chars().count() <= 32 && t.split_whitespace().count() <= 4) => (),
            _ => return false,
        }
    }
    caption
}

/// A cross-page batch is only a scheduling decision. Join the prose only when
/// the next page continues an unfinished sentence, with no section in between.
pub fn continues_across_pages(pages: &[Vec<ParagraphFacts>], a: ParagraphId, b: ParagraphId) -> bool {
    let left = &pages[a.page][a.index];
    let right = &pages[b.page][b.index];
    let adjacent = a.page + 1 == b.page
        || (a.page + 2 == b.page && illustration_sheet(&pages[a.page + 1]));
    if !adjacent || pages[a.page][a.index + 1..].iter()
        .chain(&pages[b.page][..b.index]).any(|p| p.title || (p.unicode.is_some() && is_body(p.layout_label.as_deref()))
            || is_list_item(p.layout_label.as_deref())
            || matches!(p.layout_label.as_deref(), Some("title" | "doc_title" | "paragraph_title" | "title_hybrid")))
        || [left, right].iter().any(|p| p.title || !is_body(p.layout_label.as_deref()))
    {
        return false;
    }
    super::paragraph_helpers::sentence_continues(
        left.unicode.as_deref().unwrap_or_default(), right.unicode.as_deref().unwrap_or_default(),
    )
}

/// Require every break exactly once and in order, before interpreting local
/// placeholders. Reject a restart instead of editing the model's prose.
pub fn split_passage_output<'a>(mut output: &'a str, markers: &[String]) -> Option<Vec<&'a str>> {
    let mut parts = Vec::with_capacity(markers.len() + 1);
    for marker in markers {
        let (left, right) = output.split_once(marker.as_str())?;
        parts.push(left.trim());
        output = right;
    }
    parts.push(output.trim());
    if parts.iter().any(|s| s.is_empty() || s.contains("<page-break") || s.contains("<column-break")) {
        return None;
    }
    let stops = ['.', '?', '!', '。', '！', '？'];
    for pair in parts.windows(2) {
        let left = pair[0].trim_end_matches("</style>").trim_end();
        let tail = left.rsplit(stops).next()?.trim();
        if left.ends_with(stops) || (tail.chars().count() >= 6 && pair[1].starts_with(tail)) {
            return None;
        }
    }
    Some(parts)
}

const PROMPT_TEMPLATE: &str = r#"$role_block
Translate all prose into fluent, professional $lang_out. $paragraph_rule Preserve meaning, data, units, signs, citations and tag order. Translate text within tags except code. Never invent tags.
$marker_rule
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
    has_list_items: bool,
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
    let paragraph_rule = if json_input.contains("\"layout_label\": \"cross_boundary_body\"") {
        "This is one continuous passage. Translate each sentence once. Copy each numbered page or column break exactly once, in source order, inside the sentence. Keep text on both sides and all tags, measurements and placeholders in their original part. Never restart a sentence after a break."
    } else if json_input.contains("\"layout_label\": \"cross_page_body\"") {
        "This is one continuous passage. Translate the sentence spanning the page break exactly once. Copy <page-break/> exactly once inside that sentence, keeping each side's tags and placeholders on its original page. The two parts must read smoothly when concatenated. Never restart the sentence on the next page."
    } else if json_input.contains("\"layout_label\": \"cross_column_body\"") {
        "This is one continuous passage. Translate the sentence spanning the column break exactly once. Copy <column-break/> exactly once inside that sentence, keeping each side's tags and placeholders in its original column. The two parts must read smoothly when concatenated. Never restart the sentence in the next column."
    } else if json_input.contains("cross_column_body:") && json_input.contains(":start\"") && json_input.contains(":continuation\"") {
        "Translate each cross-column start/continuation pair as one continuous sentence. Return both parts in order, keeping each part’s markers and id. Do not omit or duplicate text."
    } else {
        "Keep each paragraph independent."
    };
    values.insert("paragraph_rule", paragraph_rule);
    let mut rules = String::new();
    if has_list_items {
        rules.push_str("Keep each list item separate. Preserve its leading marker in first position. Translate the full text after it.\n");
    }
    if json_input.contains("- <page-break") || json_input.contains("- <column-break") {
        rules.push_str("Read a word split by hyphenation at a break as one word. Keep the break between nearby translated words.\n");
    }
    if json_input.contains("<ref-part-") {
        rules.push_str("Translate bibliography titles and venues in context. Keep <ref-N/> fields and <ref-part-N> span boundaries exactly. Write nothing outside the spans.\n");
    }
    let translation_rules = super::ordinary::translation_rules(batch_text_for_glossary);
    values.insert("marker_rule", translation_rules.as_ref());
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

impl BatchPlan {
    pub fn markers(&self) -> Vec<String> {
        self.paragraphs.windows(2).enumerate().map(|(i, pair)| {
            let tag = if pair[0].page == pair[1].page { COLUMN_BREAK } else { PAGE_BREAK };
            if self.paragraphs.len() == 2 {
                tag.to_owned()
            } else {
                format!("{}-{}/>", tag.trim_end_matches("/>"), i + 1)
            }
        }).collect()
    }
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
                    | "algorithm_code"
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
    // Build continuations in reading order before batching unrelated page
    // neighbours. A column can be the end of one sentence and start of another.
    let mut passages: Vec<Vec<ParagraphId>> = Vec::new();
    let mut independent = Vec::new();
    let mut previous: Option<ParagraphId> = None;
    let mut connect = |a, b| {
        if let Some(chain) = passages.last_mut().filter(|chain| chain.last() == Some(&a)) {
            chain.push(b);
        } else {
            passages.push(vec![a, b]);
        }
    };
    for (page, values) in pages.iter().enumerate() {
        let body = values.iter().enumerate()
            .filter(|(index, p)| eligible(p, min_text_length, true, author(page, *index)))
            .map(|(index, _)| ParagraphId { page, index }).collect::<Vec<_>>();
        if let (Some(a), Some(&b)) = (previous, body.first()) {
            if continues_across_pages(pages, a, b) {
                connect(a, b);
            } else if b.page == a.page + 1 {
                independent.push(vec![a, b]);
            }
        }
        if !body.is_empty() || !illustration_sheet(values) || previous.is_some_and(|p| p.page + 1 != page) {
            previous = body.last().copied();
        }
        for pair in body.windows(2) {
            let (a, b) = (&values[pair[0].index], &values[pair[1].index]);
            if matches!((cross_column_part(a.layout_label.as_deref()), cross_column_part(b.layout_label.as_deref())),
                (Some((i, "start")), Some((j, "continuation"))) if i == j)
                && !values[pair[0].index + 1..pair[1].index].iter()
                    .any(|row| is_list_item(row.layout_label.as_deref()))
                && matches!((a.box_x, b.box_x), (Some(left), Some(right)) if right - left > 40.0)
                && super::paragraph_helpers::sentence_continues(
                    a.unicode.as_deref().unwrap_or_default(), b.unicode.as_deref().unwrap_or_default())
            {
                connect(pair[0], pair[1]);
            }
        }
    }
    // Bound the size of a request even if every column contains one large
    // paragraph. Reserve each source paragraph only once, including at a cut.
    let mut groups = Vec::new();
    for passage in passages {
        for chunk in passage.chunks(6) {
            if chunk.len() > 1 {
                translated.extend(chunk);
                groups.push(chunk.to_vec());
            }
        }
    }
    for pair in independent {
        if pair.iter().all(|id| !translated.contains(id)) {
            translated.extend(&pair);
            groups.push(pair);
        }
    }
    groups.sort_by_key(|ids| (ids[0].page == ids.last().unwrap().page, ids[0].page, ids[0].index));
    for paragraphs in groups {
        let kind = if paragraphs[0].page == paragraphs.last().unwrap().page {
            GroupKind::CrossColumn
        } else {
            GroupKind::CrossPage
        };
        let token_count = paragraphs.iter().map(|id| {
            count_tokens(pages[id.page][id.index].unicode.as_deref().unwrap_or_default())
        }).sum();
        batches.push(BatchPlan { kind, id: next_id, paragraphs, token_count });
        next_id += 1;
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

pub fn batch_json(values: &[(String, Option<String>, Option<String>)]) -> String {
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
            if let Some(hint) = hint {
                fields.push(("formula_placeholders_hint".into(), V::String(hint.clone())));
            }
            V::Object(fields)
        })
        .collect();
    json_dumps(&V::Array(items))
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

/// Assign each returned string to its input slot. Conflicting IDs leave that slot empty.
pub fn interpret_response(response: &str, input_count: usize) -> Vec<Option<String>> {
    let mut outputs = vec![None; input_count];
    let items = match json_loads_pairs(&clean_json_output(response)) {
        Ok(V::Array(items)) => items,
        Ok(item @ V::Object(_)) => vec![item],
        _ => return outputs,
    };
    let mut seen = vec![false; input_count];
    for item in items {
        let V::Object(fields) = item else { continue };
        let mut index = None;
        let mut id_count = 0;
        for (_, value) in fields.iter().filter(|(key, _)| key == "id") {
            id_count += 1;
            if let V::Integer(raw) = value
                && let Ok(id) = raw.parse::<usize>()
                && id < input_count
            {
                if seen[id] {
                    outputs[id] = None;
                } else {
                    seen[id] = true;
                    index = Some(id);
                }
            }
        }
        let Some(id) = index else { continue };
        let mut values = fields.into_iter().filter(|(key, _)| key == "output");
        if id_count == 1
            && let (Some((_, V::String(text))), None) = (values.next(), values.next())
        {
            outputs[id] = Some(text);
        }
    }
    outputs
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
    fn intervening_lists_interrupt_page_and_column_continuations() {
        for label in ["list_item", "list_item_hybrid"] {
            let left = paragraph(0, "cross_column_body:0:start", "We measured the output of", 20., 80.);
            let item = paragraph(1, label, "(v) Record the reading", 20., 50.);
            let right = paragraph(2, "cross_column_body:0:continuation", "another system.", 280., 500.);
            let columns = vec![vec![left.clone(), item.clone(), right.clone()]];
            assert!(!plan_batches(&columns, 1).iter().any(|plan| plan.kind == GroupKind::CrossColumn));
            let pages = vec![vec![left, item], vec![right]];
            assert!(!continues_across_pages(&pages, ParagraphId {page:0,index:0}, ParagraphId {page:1,index:0}));
        }
    }

    #[test]
    fn only_an_uninterrupted_unfinished_sentence_crosses_the_page() {
        let a = ParagraphId { page: 0, index: 0 };
        let b = ParagraphId { page: 1, index: 1 };
        for (end, label, start, join) in [
            ("forward and", "figure_caption", "inverse design", true),
            ("predict the response through", "footer", "FEM with a mesh", true),
            ("the model with", "page_header", "AE layers performed well.", true),
            ("the range from", "page_header", "400 nm to 800 nm", true),
            ("the response.", "footer", "FEM analysis", false),
            ("measurement results", "footer", "NEW SECTION", false),
            ("the image", "page_header", "(input) to the response", true),
            ("as follows:", "page_header", "where x is a variable", false),
            ("last sentence.)", "footer", "more prose", false),
            ("unfinished", "title_hybrid", "another section", false),
            ("unfinished", "plain text", "after an intervening paragraph", false),
            ("unfinished", "page_header", "New paragraph.", false),
        ] {
            let pages = vec![vec![paragraph(1, "text", end, 0., 30.)], vec![
                paragraph(2, label, " intervening ", 0., 800.), paragraph(3, "plain text", start, 0., 700.)]];
            assert_eq!(continues_across_pages(&pages, a, b), join, "{end} / {label} / {start}");
        }
    }

    #[test]
    fn speculative_page_pair_cannot_claim_one_half_of_a_column_continuation() {
        let pages = vec![
            vec![paragraph(0, "text", "The first page ends.", 20., 45.)],
            vec![paragraph(1, "cross_column_body:0:start", "We measure the output of", 20., 35.),
                 paragraph(2, "cross_column_body:0:continuation", "another system.", 280., 500.)],
            vec![paragraph(3, "text", "The final page.", 20., 500.)],
        ];
        let plans = plan_batches(&pages, 1);
        let column = plans.iter().find(|p| p.kind == GroupKind::CrossColumn).unwrap();
        assert_eq!(column.paragraphs, [ParagraphId { page: 1, index: 0 }, ParagraphId { page: 1, index: 1 }]);
        let ids: Vec<_> = plans.iter().flat_map(|p| &p.paragraphs).collect();
        assert_eq!(ids.len(), 4);
        assert_eq!(ids.into_iter().collect::<std::collections::HashSet<_>>().len(), 4);
    }

    #[test]
    fn a_middle_fragment_can_continue_both_a_page_and_a_column() {
        let pages = vec![
            vec![paragraph(0, "text", "The best model is", 300., 60.)],
            vec![paragraph(1, "cross_column_body:0:start", "selected. Cross validation", 20., 500.),
                 paragraph(2, "cross_column_body:0:continuation", "is performed on", 300., 500.)],
            vec![paragraph(3, "text", "the training set.", 20., 500.)],
        ];
        let plans = plan_batches(&pages, 1);
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].paragraphs.len(), 4);
        assert_eq!(plans[0].kind, GroupKind::CrossPage);
        let markers = plans[0].markers();
        assert_eq!(markers, ["<page-break-1/>", "<column-break-2/>", "<page-break-3/>"]);
        let good = "最佳模型<page-break-1/>已选出。交叉验证<column-break-2/>使用<page-break-3/>训练集。";
        assert_eq!(split_passage_output(good, &markers).unwrap().len(), 4);
        assert!(split_passage_output(&good.replace("<column-break-2/>", ""), &markers).is_none());
        assert!(split_passage_output(&good.replace("-1/>", "-3/>"), &markers).is_none());
        assert!(split_passage_output(&good.replace("使用", ""), &markers).is_none());
    }

    #[test]
    fn a_figure_sheet_can_interrupt_a_sentence_but_a_section_or_blank_page_cannot() {
        let figure = paragraph(1, "figure_caption", "Figure 2. Model performance.", 30., 200.);
        for (middle, joined) in [
            (vec![figure.clone(), paragraph(2, "fallback_line", "42.8", 53., 210.)], true),
            (vec![figure.clone(), paragraph(2, "title", "Results", 30., 700.)], false),
            (vec![figure.clone(), paragraph(2, "fallback_line", "An unrelated line of running prose.", 20., 110.)], false),
            (vec![], false),
        ] {
            let pages = vec![vec![paragraph(0, "text", "As shown in", 30., 70.)], middle,
                vec![paragraph(3, "text", "Fig. 3, the error decreases.", 30., 720.)]];
            let batches = plan_batches(&pages, 1);
            assert_eq!(batches.iter().any(|b| b.kind == GroupKind::CrossPage), joined);
        }
    }

    #[test]
    fn independent_page_does_not_steal_a_later_continuation() {
        let pages: Vec<_> = ["The summary ends.", "The result depends on", "the measured power."]
            .into_iter().enumerate().map(|(i,s)| vec![paragraph(i, "text", s, 10., 100.)]).collect();
        let plans = plan_batches(&pages, 1);
        assert!(plans.iter().any(|p| p.kind == GroupKind::CrossPage && p.paragraphs[0].page == 1));
        assert_eq!(plans.iter().map(|p| p.paragraphs.len()).sum::<usize>(), 3);
    }

    #[test]
    fn require_one_boundary_inside_the_sentence_without_a_restart() {
        assert_eq!(split_passage_output("正向和 <page-break/> 逆向设计。", &[PAGE_BREAK.into()]), Some(vec!["正向和", "逆向设计。"]));
        assert_eq!(split_passage_output("传播到<column-break/>输出端。", &[COLUMN_BREAK.into()]), Some(vec!["传播到", "输出端。"]));
        assert_eq!(split_passage_output("传播到<page-break/>输出端。", &[COLUMN_BREAK.into()]), None);
        for output in ["没有分页符", "<page-break/>只有后半句", "只有前半句<page-break/>",
            "重复<page-break/>分页<page-break/>符", "已结束。</style><page-break/>再次翻译。",
            "此前一句。网络用于正向与<page-break/>网络用于正向与逆向设计。"] {
            assert_eq!(split_passage_output(output, &[PAGE_BREAK.into()]), None, "{output}");
        }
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
