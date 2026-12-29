//! Native planning and Python-compatible response interpretation for the
//! legacy LLM-only translation stage.

use babeldoc_ir::{
    FormulaPool, ParagraphLayoutRole, ParagraphOrigin, StylePool, StylesAndFormulasIrDocument,
    StylesAndFormulasIrPage, StylesAndFormulasParagraph, StylesAndFormulasParagraphContent,
};

use crate::shared::layout_helper::is_list_item;
use super::ordinary::{PageTracking, ParagraphTracking};
use super::paragraph_helpers::{
    caption_heading, is_cid_paragraph, is_placeholder_only_paragraph, is_pure_numeric_paragraph,
    publication_notice_fragments,
};
use super::python_semantics::{
    PythonJsonValue as V, clean_json_output, json_loads_pairs,
};
use super::token_count::count_tokens;

pub const STAGE_NAME: &str = "Translate Paragraphs";
pub fn is_caption(label: Option<&str>) -> bool {
    matches!(label, Some("figure_caption" | "table_caption" | "caption" | "caption_hybrid" | "chart_title" | "caption_prose"))
}

// A publisher may insert a whole sheet of figures or tables mid-sentence.
// Require a caption and no intervening prose, section, bibliography or
// unidentified region. Short axis labels and numeric cells are harmless.
fn illustration_sheet(rows: &[ParagraphFacts]) -> bool {
    let mut caption = false;
    for row in rows {
        if row.title { return false; }
        match row.layout_label.as_deref() {
            label if is_caption(label) || row.unicode.as_deref().is_some_and(caption_heading) => caption = true,
            Some("abandon" | "header" | "page_header" | "page_header_hybrid" | "footer" | "page_footer" | "page_footer_hybrid") => (),
            Some("fallback_line") if row.unicode.as_deref().is_none_or(|t| t.chars().count() <= 32 && t.split_whitespace().count() <= 4) => (),
            _ => return false,
        }
    }
    caption
}

fn interrupts_passage(row: &ParagraphFacts) -> bool {
    let label = row.layout_label.as_deref();
    row.title || row.algorithm_row || is_list_item(label)
        || matches!(label, Some("isolate_formula" | "formula_caption"))
        || matches!(label, Some("title" | "doc_title" | "paragraph_title" | "title_hybrid"))
        || (is_body(label) && !row.invisible_metadata && !row.non_prose
            && row.unicode.as_deref().is_none_or(|text| !caption_heading(text)))
}

/// A cross-page batch is only a scheduling decision. Join the prose only when
/// the next page continues an unfinished sentence, with no section in between.
pub fn continues_across_pages(pages: &[Vec<ParagraphFacts>], a: ParagraphId, b: ParagraphId) -> bool {
    let left = &pages[a.page][a.index];
    let right = &pages[b.page][b.index];
    let adjacent = a.page + 1 == b.page
        || (a.page + 2 == b.page && illustration_sheet(&pages[a.page + 1]));
    if let (Some(first), Some(last)) = (left.source_page, right.source_page)
        && first + (b.page - a.page) != last
    {
        return false;
    }
    if !adjacent || pages[a.page][a.index + 1..].iter()
        .chain(&pages[b.page][..b.index]).any(interrupts_passage)
        || [left, right].iter().any(|p| p.title || p.algorithm_row || !is_body(p.layout_label.as_deref()))
    {
        return false;
    }
    continues_body(left, right)
}

fn continues_body(left: &ParagraphFacts, right: &ParagraphFacts) -> bool {
    // Display glyphs stay on the source page. Prose may reorder within
    // either side, but never across the equation itself.
    if left.display_below.is_some() || right.display_above.is_some() {
        return false;
    }
    super::paragraph_helpers::sentence_continues(
        left.unicode.as_deref().unwrap_or_default(), right.unicode.as_deref().unwrap_or_default(),
    )
}

const PROMPT_TEMPLATE: &str = r#"$role_block
Translate all prose into fluent, professional $lang_out. $paragraph_rule Preserve meaning, data, units, numeric signs and citations. Translate styled prose but leave code and protected values unchanged. Never invent tags.
$marker_rule
Keep each protected occurrence in the same item. Never exchange IDs, even for identical values. Keep each style pair once around the corresponding translation, with its original <style id='id'> and </style> tags. Do not split, nest or repeat style spans.
$special_rules
$glossary_usage_rules_block$contextual_hints_block
$glossary_tables_block
Return only a JSON array with exactly one {"id": integer, "output": "translation"} per input. Copy each id unchanged. No explanation or Markdown.
## Here is the input:

$json_input_str"#;

pub fn render_subset_prompt(original: &str, correction: &str, rows: &str) -> String {
    let (instructions, _) = original.rsplit_once("\n## Here is the input:\n").expect("batch prompt");
    format!("{instructions}{correction}\n## Here is the input:\n\n{rows}")
}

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
        "## Glossary\n- Use the exact target term for unprotected text.\n- Protected markers take priority over glossary terms. Copy each marker unchanged and translate only the remaining words. Do not repeat the marker's meaning in words.\n- Translate unlisted terms naturally.\n\n".into()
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
    let paragraph_rule = if ["cross_page_sentence", "cross_column_sentence", "passage_context"]
        .iter().any(|label| json_input.contains(&format!("\"layout_label\": \"{label}\""))) {
        "Read related items in order for context. Translate each item exactly once under its own id. Keep every tag and placeholder with its item. Do not add page or column breaks or repeat neighboring text."
    } else {
        "Keep each paragraph independent."
    };
    values.insert("paragraph_rule", paragraph_rule);
    let mut rules = String::new();
    if has_list_items {
        rules.push_str("Keep each list item separate. Preserve its leading marker in first position. For ordinary lists, translate the prose after the marker.\n");
    }
    if json_input.contains("\"fixed_suffix\": \"math_panels\"") {
        rules.push_str("For a caption with fixed_suffix math_panels, the parameter panels immediately following it are fixed in the PDF. Translate only the lead-in so it introduces those panels. Do not add ellipses, placeholders, repeated parameters or a final stop.\n");
    }
    let mut rows = Vec::new();
    if json_input.contains("<ref-part-") {
        rows = serde_json::from_str::<Vec<serde_json::Value>>(json_input).expect("serialized batch rows");
        rules.push_str(concat!(
            "Translate standalone bibliography headings. For each item with <ref-part-N>…</ref-part-N> spans, ",
            "read the spans together as one entry and translate only the title of the cited work. ",
            "Keep authors, journal or conference names, years, volumes, issues, pages and DOIs unchanged. ",
            "Copy each span boundary and each <ref-N/> field exactly once in its original order. ",
            "Keep each field in its original span without expanding it. For that item, write nothing outside the spans.\n",
        ));
    }
    let translation_rules = super::ordinary::translation_rules(
        batch_text_for_glossary, json_input, json_input.contains("\"math_context\""),
        rows.iter().map(|row| row["input"].as_str().expect("batch row text")),
    );
    values.insert("marker_rule", translation_rules.as_str());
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
    pub algorithm_row: bool,
    pub cid: bool,
    pub pure_numeric: bool,
    pub placeholder_only: bool,
    /// Excluded captions, metadata and display math can sit between sentence fragments.
    /// Masking an unreadable paragraph alone does not make it safe to skip.
    pub non_prose: bool,
    pub invisible_metadata: bool,
    pub box_x: Option<f64>,
    pub box_y2: Option<f64>,
    pub title: bool,
    pub font_size: Option<f64>,
    pub has_superscript: bool,
    pub math_tokens: usize,
    pub source_page: Option<usize>,
    pub display_above: Option<usize>,
    pub display_below: Option<usize>,
    pub unselected_page_before: bool,
    pub unselected_page_after: bool,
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
    pub joined: bool,
    pub kind: GroupKind,
    pub id: usize,
    pub paragraphs: Vec<ParagraphId>,
    pub token_count: usize,
}

/// A complete control row can be shorter than the prose cutoff (e.g. "else").
/// Formula-only, numeric and invisible rows still go through the normal filters.
pub fn meets_min_length(text: &str, minimum: usize, algorithm_row: bool) -> bool {
    (algorithm_row && !text.trim().is_empty()) || text.chars().count() >= minimum
}

pub fn is_body(label: Option<&str>) -> bool {
    matches!(label, Some("text" | "plain text" | "paragraph_hybrid"))
        || label.is_some_and(|label| label.starts_with("cross_column_body:"))
}

/// Classify the original source before masking it for translation or terminology.
pub fn non_prose_source(paragraph: &StylesAndFormulasParagraph, display_part: bool) -> bool {
    display_part || paragraph.unicode().as_deref().is_none_or(super::paragraph_helpers::preserve_source_text)
        || super::paragraph_helpers::preserve_symbol_paragraph(paragraph)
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
                    | "isolate_formula"
                    | "formula_caption"
                    | "source_note"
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
        algorithm_row: crate::shared::layout_helper::is_algorithm_row(paragraph.origin()),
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

pub fn page_paragraph_facts(page: &StylesAndFormulasIrPage) -> Vec<ParagraphFacts> {
    page.paragraphs().iter().zip(publication_notice_fragments(page)).map(|(p, notice)| {
        let mut facts = paragraph_facts_from_ir(p, page.formulas());
        if notice {
            facts.unicode = None;
            facts.non_prose = true;
            facts.title = false;
        }
        facts
    }).collect()
}

pub fn extract_paragraph_facts(doc: &StylesAndFormulasIrDocument) -> Vec<Vec<ParagraphFacts>> {
    doc.pages().iter().map(page_paragraph_facts).collect()
}

pub fn stage_total(pages: &[Vec<ParagraphFacts>]) -> usize {
    pages
        .iter()
        .flatten()
        .filter(|p| p.debug_id.is_some() && p.unicode.is_some())
        .count()
}

fn body_candidate(p: &ParagraphFacts, author: bool) -> bool {
    !p.invisible_metadata
        && !p.algorithm_row
        && p.debug_id.is_some()
        && p.unicode
            .as_ref()
            .is_some_and(|text| !text.is_empty() && !caption_heading(text))
        && !p.cid
        && !author
        && !p.pure_numeric
        && !p.placeholder_only
        && is_body(p.layout_label.as_deref())
}

// The selected range may start at a short, distinctly styled run-in heading.
// Its first sentence and the ensuing introduction belong to this page.
fn starts_with_heading(paragraph: &StylesAndFormulasParagraph) -> bool {
    use StylesAndFormulasParagraphContent::StyledSourceText;
    let [StyledSourceText { value: heading }, StyledSourceText { value: body }, ..] =
        paragraph.content().as_slice() else { return false; };
    if heading.style() == body.style() || heading.characters().len() > 80 {
        return false;
    }
    use crate::shared::layout_helper::CharacterLike;
    let Some(head) = heading.characters().iter().map(CharacterLike::char_unicode_cow)
        .collect::<Option<String>>() else { return false; };
    let Some(title) = head.trim().strip_suffix('.') else { return false; };
    title.starts_with(char::is_uppercase) && !title.contains(['.', ';', ','])
        && (2..=8).contains(&title.split_whitespace().count())
        && body.characters().iter().filter_map(CharacterLike::char_unicode_cow)
            .find(|value| !value.trim().is_empty())
            .is_some_and(|value| value.trim_start().starts_with(char::is_uppercase))
}

// Keyed by 1-based original page number, even when the PDF is split. Left
// text is local boundary evidence only and never enters a planned request.
pub type SelectionEdges = std::collections::HashMap<usize, (Option<String>, bool)>;

pub fn mark_source_selection_edges(
    source: &StylesAndFormulasIrPage, page: &mut [ParagraphFacts], number: usize, edges: &SelectionEdges,
) {
    let Some((previous, after)) = edges.get(&number) else { return; };
    mark_selection_edges(page, previous.as_deref(), *after);
    if let Some((index, row)) = page.iter_mut().enumerate().find(|(_, row)| row.unselected_page_before)
        && starts_with_heading(&source.paragraphs()[index])
    {
        row.unselected_page_before = false;
    }
}

fn mark_selection_edges(page: &mut [ParagraphFacts], before: Option<&str>, after: bool) {
    let boundary = |row: &ParagraphFacts| {
        let label = row.layout_label.as_deref();
        row.title || row.algorithm_row || is_list_item(label) || reference_layout(label)
            || matches!(label, Some("title" | "doc_title" | "paragraph_title" | "title_hybrid"))
    };
    if let Some(left) = before
        && let Some(first) = page.iter_mut().take_while(|row| !boundary(row))
        .find(|row| body_candidate(row, false))
    {
        // There is no IR for an omitted page. Its last extraction block can
        // be a display with a separate equation number, rather than prose.
        let numbered_display = left.trim_end().rsplit_once('\n').is_some_and(|(body, label)| {
            super::cross_references::is_equation_label(label)
                && body.contains(['=', '≈', '≡', '∑', '∫', '≤', '≥'])
        });
        first.unselected_page_before = first.display_above.is_none() && !numbered_display
            && super::paragraph_helpers::sentence_continues(left, first.unicode.as_deref().unwrap_or_default());
    }
    if after && let Some(last) = page.iter_mut().rev().take_while(|row| !boundary(row))
        .find(|row| body_candidate(row, false))
    {
        last.unselected_page_after = last.display_below.is_none();
    }
}

/// Produces submissions in source order. `multi_paragraph_id` is assigned at
/// submission time, before any worker can finish.
pub fn plan_batches(pages: &[Vec<ParagraphFacts>], min_text_length: usize) -> Vec<BatchPlan> {
    let authors = pages
        .first()
        .and_then(|page| super::author_names::reading_byline(page, |_| None));
    let mut filtered = pages.to_vec();
    for p in filtered.iter_mut().flatten() {
        if preserve_source_layout(p.layout_label.as_deref())
            || p.unicode
                .as_deref()
                .is_some_and(super::paragraph_helpers::preserve_source_text)
        {
            p.non_prose = true;
            p.unicode = None;
        }
    }
    plan_body_batches(&filtered, min_text_length, authors.as_ref())
}

pub(super) fn body_passages(
    pages: &[Vec<ParagraphFacts>],
    author: impl Fn(usize, usize) -> bool,
) -> (Vec<Vec<ParagraphId>>, Vec<Vec<ParagraphId>>) {
    // Build continuations in reading order before batching unrelated page
    // neighbours. A column can be the end of one sentence and start of another.
    let mut passages: Vec<Vec<ParagraphId>> = Vec::new();
    let mut independent = Vec::new();
    let mut previous: Option<ParagraphId> = None;
    let mut connect = |left, right| {
        if let Some(chain) = passages.last_mut().filter(|chain| chain.last() == Some(&left)) {
            chain.push(right);
        } else {
            passages.push(vec![left, right]);
        }
    };
    for (page, values) in pages.iter().enumerate() {
        let body = values.iter().enumerate()
            .filter(|(index, p)| body_candidate(p, author(page, *index)))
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
            let left = &values[pair[0].index];
            let right = &values[pair[1].index];
            let between = &values[pair[0].index + 1..pair[1].index];
            if between.iter().any(interrupts_passage) {
                continue;
            }
            let columns = matches!((cross_column_part(left.layout_label.as_deref()), cross_column_part(right.layout_label.as_deref())),
                (Some((start, "start")), Some((end, "continuation"))) if start == end)
                && matches!((left.box_x, right.box_x), (Some(first), Some(next)) if next - first > 40.0);
            let same_column = between.is_empty() && matches!((left.box_x, right.box_x),
                (Some(first), Some(next)) if (next - first).abs() <= 40.0);
            if (columns || same_column) && continues_body(left, right) {
                connect(pair[0], pair[1]);
            }
        }
    }
    (passages, independent)
}

pub fn plan_body_batches(
    pages: &[Vec<ParagraphFacts>],
    min_text_length: usize,
    byline: Option<&super::author_names::Byline>,
) -> Vec<BatchPlan> {
    plan_body_requests(pages, min_text_length, byline, |_| false)
}

pub fn plan_body_requests(
    pages: &[Vec<ParagraphFacts>],
    min_text_length: usize,
    byline: Option<&super::author_names::Byline>,
    independent_request: impl Fn(ParagraphId) -> bool,
) -> Vec<BatchPlan> {
    const TOKEN_BUDGET: usize = 200;
    let paragraph_tokens = |id: &ParagraphId| {
        let paragraph = &pages[id.page][id.index];
        count_tokens(paragraph.unicode.as_deref().unwrap_or_default()) + paragraph.math_tokens
    };
    let mut translated = std::collections::HashSet::<ParagraphId>::new();
    let author =
        |page, index| page == 0 && byline.is_some_and(|b| b.rows.iter().any(|(i, _)| *i == index));
    let mut batches = Vec::new();
    let mut next_id = 1usize;
    let (passages, independent) = body_passages(pages, author);
    translated.extend(passages.iter().flatten().copied());
    let mut groups = passages.into_iter().map(|chain| (chain, true)).collect::<Vec<_>>();
    for pair in independent {
        if pair.iter().copied().any(&independent_request) {
            continue;
        }
        if pair.iter().any(|id| pages[id.page][id.index].unicode.as_ref().unwrap().chars().count() < min_text_length) {
            continue;
        }
        if pair.iter().any(|id| pages[id.page][id.index].math_tokens > 0)
            && pair.iter().map(paragraph_tokens).sum::<usize>() > TOKEN_BUDGET
        {
            continue;
        }
        if pair.iter().all(|id| !translated.contains(id)) {
            translated.extend(&pair);
            groups.push((pair, false));
        }
    }
    groups.sort_by_key(|(ids, _)| (ids[0].page == ids.last().unwrap().page, ids[0].page, ids[0].index));
    for (paragraphs, joined) in groups {
        let kind = if paragraphs[0].page == paragraphs.last().unwrap().page {
            GroupKind::CrossColumn
        } else {
            GroupKind::CrossPage
        };
        let token_count = paragraphs.iter().map(paragraph_tokens).sum();
        batches.push(BatchPlan { joined, kind, id: next_id, paragraphs, token_count });
        next_id += 1;
    }
    for (page, values) in pages.iter().enumerate() {
        let mut group = Vec::new();
        let mut tokens = 0usize;
        let mut has_math = false;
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
            if !meets_min_length(text, min_text_length, paragraph.algorithm_row)
                || paragraph.pure_numeric
                || paragraph.placeholder_only
            {
                continue;
            }
            let next_tokens = paragraph_tokens(&id);
            if !group.is_empty() && (independent_request(id) || independent_request(group[0])
                || tokens > TOKEN_BUDGET || group.len() > 5
                || (has_math || paragraph.math_tokens > 0) && tokens + next_tokens > TOKEN_BUDGET)
            {
                batches.push(BatchPlan {
                    joined: false, kind: GroupKind::Page,
                    id: next_id,
                    paragraphs: std::mem::take(&mut group),
                    token_count: tokens,
                });
                next_id += 1;
                tokens = 0;
                has_math = false;
            }
            tokens += next_tokens;
            has_math |= paragraph.math_tokens > 0;
            group.push(id);
        }
        if !group.is_empty() {
            batches.push(BatchPlan {
                joined: false, kind: GroupKind::Page,
                id: next_id,
                paragraphs: group,
                token_count: tokens,
            });
            next_id += 1;
        }
    }
    batches
}

pub struct RequestRow {
    pub input: String,
    pub layout_label: Option<String>,
    pub math_context: Option<serde_json::Value>,
}

pub fn batch_json(values: &[RequestRow]) -> String {
    let items = values
        .iter()
        .enumerate()
        .map(|(id, row)| {
            let mut fields = serde_json::json!({
                "id": id, "input": row.input, "layout_label": row.layout_label,
            });
            if row.layout_label.as_deref() == Some("caption_prose:fixed_math_panels") {
                fields["layout_label"] = "caption_prose".into();
                fields["fixed_suffix"] = "math_panels".into();
            }
            if let Some(context) = super::math_request::model_context(row.math_context.as_ref()) {
                fields["math_context"] = context;
            }
            fields
        })
        .collect::<Vec<_>>();
    serde_json::to_string_pretty(&items).unwrap()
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
        Ok(V::Array(items)) if input_count == 1 && items.len() != 1 => return outputs,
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
        if fields.iter().any(|(key, _)| key == "math_context") {
            continue;
        }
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
    fn algorithm_rows_keep_separate_plain_text_requests_even_at_page_edges() {
        let mut rows = vec![
            paragraph(0, "plain text", "while training continues do", 20., 90.),
            paragraph(1, "plain text", "estimate the error", 30., 70.),
            paragraph(2, "plain text", "else", 20., 50.),
            paragraph(3, "plain text", "end while", 20., 30.),
        ];
        for row in &mut rows { row.algorithm_row = true; }
        mark_selection_edges(&mut rows, Some("We iterate"), true);
        assert!(rows.iter().all(|p| !p.unselected_page_before && !p.unselected_page_after));
        let plans = plan_batches(&[rows], 5);
        assert!(plans.iter().all(|plan| !plan.joined));
        assert_eq!(plans.iter().flat_map(|p| &p.paragraphs).map(|id| id.index).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert!(!meets_min_length("else", 5, false));
    }

    #[test]
    fn only_an_unfinished_previous_page_can_exclude_an_opening() {
        for text in ["5 trials were completed.", "z scores were computed.", "iPads were used.", "Trials ended."] {
            let mut page = [paragraph(0, "text", text, 20., 150.)];
            mark_selection_edges(&mut page, Some("The experiment ended."), false);
            assert!(!page[0].unselected_page_before, "{text}");
            mark_selection_edges(&mut page, None, false);
            assert!(!page[0].unselected_page_before, "{text}");
        }
        let mut page = [paragraph(0, "text", "of a new fibre.", 20., 150.)];
        mark_selection_edges(&mut page, Some("We measured the diameter"), false);
        assert!(page[0].unselected_page_before);
        mark_selection_edges(&mut page, Some("The measurements ended."), false);
        assert!(!page[0].unselected_page_before);
    }

    #[test]
    fn a_numbered_display_at_the_end_of_an_omitted_page_is_a_prose_boundary() {
        let mut page = [paragraph(0, "text", "where H denotes the signal power", 20., 150.)];
        mark_selection_edges(&mut page, Some("H = Z + B,\n(3b)"), false);
        assert!(!page[0].unselected_page_before);
        // A parenthesized reference in running text is not a display.
        mark_selection_edges(&mut page, Some("This follows from Eq.\n(3b)"), false);
        assert!(page[0].unselected_page_before);
        mark_selection_edges(&mut page, Some("The value = 9 and we explain"), false);
        assert!(page[0].unselected_page_before);
    }

    #[test]
    fn selected_page_keeps_complete_interior_paragraphs_and_references() {
        let mut page = vec![
            paragraph(0, "figure_caption", "A diagram", 20., 170.),
            paragraph(1, "text", "from the preceding page.", 20., 150.),
            paragraph(2, "text", "We measured the output.", 20., 100.),
            paragraph(3, "text", "This continues on", 20., 70.),
            paragraph(4, "page_footer", "Footer", 20., 20.),
        ];
        mark_selection_edges(&mut page, Some("This continues"), true);
        let flags = |row: &ParagraphFacts| (row.unselected_page_before, row.unselected_page_after);
        assert_eq!(page.iter().map(flags).collect::<Vec<_>>(),
            [(false, false), (true, false), (false, false), (false, true), (false, false)]);
        let mut section = vec![
            paragraph(0, "title", "Introduction", 20., 170.),
            paragraph(1, "text", "A complete sentence.", 20., 120.),
            paragraph(2, "reference_entry:1:0", "A book title", 20., 80.),
        ];
        mark_selection_edges(&mut section, Some("This continues"), true);
        assert!(section.iter().all(|row| flags(row) == (false, false)));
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
            ("The method of Lee et al.", "footer", "uses a single sample.", true),
            ("See Fig.", "footer", "3 for results.", true),
            ("predict the response through", "footer", "FEM with a mesh", true),
            ("the model with", "page_header", "AE layers performed well.", true),
            ("the range from", "page_header", "400 nm to 800 nm", true),
            ("the orthogonality of", "footer", "Chebyshev polynomials.", true),
            ("The anchor function", "footer", "RMSE is low.", true),
            ("For each task", "plain text", "and dataset, we tune the model.", false),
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
    fn protected_body_cannot_be_skipped_to_reach_a_later_page_fragment() {
        let left = paragraph(18, "plain text", "To find out the re-", 300., 40.);
        let mut hidden = paragraph(5, "plain text", "flectance at the interface.", 20., 610.);
        hidden.unicode = None;
        hidden.placeholder_only = true;
        let caption = paragraph(8, "figure_caption", "Fig. 3. Multimode fiber.", 20., 580.);
        for label in ["plain text", "cross_column_body:0:continuation"] {
            let right = paragraph(10, label, "neglect the small amount of radiation", 300., 560.);
            for pages in [
                vec![vec![left.clone()], vec![hidden.clone(), caption.clone(), right.clone()]],
                vec![vec![left.clone(), hidden.clone()], vec![caption.clone(), right]],
            ] {
                let plans = plan_body_batches(&pages, 1, None);
                assert!(plans.iter().all(|plan| !plan.joined), "{plans:?}");
                assert_eq!(plans.iter().map(|plan| plan.paragraphs.len()).sum::<usize>(), 3);
            }
        }
        let continuation = paragraph(5, "plain text", "flectance at the interface.", 20., 610.);
        let plans = plan_body_batches(&[vec![left], vec![caption, continuation]], 1, None);
        assert!(plans.iter().any(|plan| plan.joined && plan.kind == GroupKind::CrossPage));
    }

    #[test]
    fn protected_body_and_equations_interrupt_columns_but_a_figure_caption_does_not() {
        let mut left = paragraph(7, "cross_column_body:0:start", "We measure the power and", 20., 40.);
        let mut right = paragraph(10, "cross_column_body:0:continuation", "neglect radiation.", 300., 560.);
        let mut middle = paragraph(8, "figure_caption", "Fig. 3. Multimode fiber.", 20., 580.);
        let joined = |a: &ParagraphFacts, b: &ParagraphFacts, c: &ParagraphFacts| {
            plan_body_batches(&[vec![a.clone(), b.clone(), c.clone()]], 1, None)
                .iter().any(|plan| plan.joined)
        };
        assert!(joined(&left, &middle, &right));
        middle.layout_label = Some("plain text".into());
        middle.unicode = None;
        middle.placeholder_only = true;
        assert!(!joined(&left, &middle, &right));
        left.layout_label = Some("plain text".into());
        left.display_below = Some(2);
        right.layout_label = Some("plain text".into());
        right.display_above = Some(2);
        right.unicode = Some("where the power is measured.".into());
        assert!(!joined(&left, &middle, &right));
        // A numerator or denominator can retain the detector's plain-text label.
        middle.non_prose = true;
        assert!(!joined(&left, &middle, &right));
        let pages = vec![vec![left.clone()], vec![middle.clone(), right.clone()]];
        assert!(plan_body_batches(&pages, 1, None).iter().all(|plan| !plan.joined));
        for label in ["isolate_formula", "formula_caption"] {
            middle.layout_label = Some(label.into());
            assert!(preserve_source_layout(Some(label)));
            assert!(interrupts_passage(&middle));
        }
    }

    #[test]
    fn only_a_display_between_fragments_blocks_a_continuation() {
        let mut left = paragraph(1, "plain text", "We calculate the loss and", 20., 40.);
        let mut right = paragraph(2, "plain text", "obtain the result.", 20., 610.);
        left.display_above = Some(1);
        right.display_below = Some(3);
        assert!(continues_body(&left, &right));
        right.display_above = Some(2);
        assert!(!continues_body(&left, &right));
        right.display_above = None;
        right.display_below = None;
        left.display_below = Some(2);
        assert!(!continues_body(&left, &right));
    }

    #[test]
    fn prose_after_a_display_that_introduces_another_display_stays_separate() {
        let mut before = paragraph(
            6,
            "plain text",
            "For the first coefficient, we have",
            40.,
            580.,
        );
        before.display_below = Some(7);
        let mut after = paragraph(
            8,
            "plain text",
            "and for the second coefficient,",
            40.,
            540.,
        );
        after.display_above = Some(7);
        after.display_below = Some(9);

        let batches = plan_body_batches(&[vec![before, after]], 1, None);
        assert!(batches.iter().all(|batch| !batch.joined));
        assert_eq!(
            batches.iter().map(|batch| batch.paragraphs.len()).sum::<usize>(),
            2
        );
    }

    #[test]
    fn cross_page_prose_between_two_displays_stays_separate() {
        let mut before = paragraph(
            6,
            "plain text",
            "For the first coefficient, we have",
            40.,
            580.,
        );
        before.display_below = Some(7);
        let mut after = paragraph(
            8,
            "plain text",
            "and for the second coefficient,",
            40.,
            540.,
        );
        after.display_above = Some(7);
        after.display_below = Some(9);

        let pages = vec![vec![before], vec![after]];
        assert!(!continues_across_pages(
            &pages,
            ParagraphId { page: 0, index: 0 },
            ParagraphId { page: 1, index: 0 },
        ));
        let batches = plan_body_batches(&pages, 1, None);
        assert!(batches.iter().all(|batch| !batch.joined));
        assert_eq!(
            batches.iter().map(|batch| batch.paragraphs.len()).sum::<usize>(),
            2
        );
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
        assert_eq!(plans[0].paragraphs.iter().map(|part| part.page).collect::<Vec<_>>(), [0, 1, 1, 2]);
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
    fn a_long_sentence_keeps_every_fragment_including_its_short_tail() {
        let pages = ["Our measurements", "are collected", "using identical", "samples under",
            "a constant", "pressure in", "dry air at", "sea."].into_iter().enumerate()
            .map(|(index, text)| vec![paragraph(index, "text", text, 20., 500.)])
            .collect::<Vec<_>>();
        let plans = plan_batches(&pages, 5);
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].paragraphs.len(), pages.len());
    }

    #[test]
    fn table_caption_cannot_take_the_place_of_a_page_continuation() {
        let mut pages = vec![vec![paragraph(0, "plain text", "For each task", 20., 30.)], vec![
            paragraph(1, "plain text", "Table 1: Experimental results.", 20., 420.),
            paragraph(2, "plain text", "and dataset, we tune the model.", 20., 350.),
        ]];
        let plans = plan_batches(&pages, 5);
        assert!(plans[0].joined);
        assert_eq!(plans[0].paragraphs[1], ParagraphId { page: 1, index: 1 });
        assert_eq!(plans[1].paragraphs.len(), 1);
        pages[0][0].source_page = Some(2);
        pages[1][1].source_page = Some(5);
        assert!(plan_batches(&pages, 5).iter().all(|plan| !plan.joined));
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
    fn asks_for_independent_items_without_physical_breaks() {
        let rows = batch_json(&[RequestRow {
            input: "One sentence.".into(), layout_label: Some("cross_column_sentence".into()),
            math_context: None,
        }]);
        let prompt = render_batch_prompt("", "zh", &rows, "", None, None, &[], false);
        assert!(prompt.contains("each item exactly once"));
        assert!(!prompt.contains("<column-break"));
        assert!(!prompt.contains("<page-break"));
    }

    #[test]
    fn fixed_panel_caption_keeps_parameters_out_of_the_request() {
        let row = RequestRow {
            input: "Measured response at".into(),
            layout_label: Some("caption_prose:fixed_math_panels".into()),
            math_context: None,
        };
        let rows = batch_json(std::slice::from_ref(&row));
        let data: serde_json::Value = serde_json::from_str(&rows).unwrap();
        assert_eq!(data[0]["fixed_suffix"], "math_panels");
        assert_eq!(data[0]["layout_label"], "caption_prose");
        assert_eq!(data[0]["input"], "Measured response at");
        let prompt = render_batch_prompt("", "zh", &rows, "", None, None, &[], false);
        assert!(prompt.contains("fixed in the PDF"));
        assert!(!rows.contains("<f id="));
        let other = RequestRow { layout_label: Some("caption_prose".into()), ..row };
        let ordinary = batch_json(&[other]);
        assert_eq!(ordinary, "[\n  {\n    \"id\": 0,\n    \"input\": \"Measured response at\",\n    \"layout_label\": \"caption_prose\"\n  }\n]");
        let prompt = render_batch_prompt("", "zh", &ordinary, "", None, None, &[], false);
        assert!(!prompt.contains("fixed_suffix"));
    }

    #[test]
    fn prompt_keeps_numbered_markers_bound_to_their_source_objects() {
        let source = r#"A <f id="41">RI₂</f> and B <f id="87">RI₂</f> <style id='42'>same</style><style id='43'>same</style>"#;
        let rows = batch_json(&[RequestRow {
            input: source.into(),
            layout_label: Some("text".into()),
            math_context: None,
        }]);
        let prompt = render_batch_prompt("", "zh", &rows, "", None, None, &[], false);
        let (rules, input) = prompt.rsplit_once("\n## Here is the input:\n").unwrap();
        assert!(rules.contains("inline <f> block") && !rules.contains("<f id="));
        assert!(rules.contains("Never exchange IDs, even for identical values"));
        assert!(rules.contains("same item"));
        assert!(rules.contains("Keep each style pair once"));
        assert!(!rules.contains("{id:"));
        assert!(!rules.contains("Keep all markers in their original order"));
        assert_eq!(serde_json::from_str::<serde_json::Value>(input).unwrap()[0]["input"], source);
        assert_eq!(prompt.matches("RI₂").count(), 2);
    }

    #[test]
    fn protected_title_objects_move_consistently_on_batch_single_and_repair_requests() {
        let title = r#"<ref-part-0><ref-6/>Signal <f id="4">A7</f> <style id='8'>from</style> <f id="2">B9</f> sensors<ref-7/></ref-part-0>"#;
        let items = [
            RequestRow { input: title.into(), layout_label: Some("reference_entry:32:0".into()), math_context: None },
            RequestRow { input: r#"<f id="33">47.</f> Compare the results."#.into(), layout_label: Some("list_item".into()), math_context: None },
            RequestRow { input: "Signal strength at".into(), layout_label: Some("caption_prose:fixed_math_panels".into()), math_context: None },
        ];
        let rows = batch_json(&items);
        let prompt = render_batch_prompt("", "zh", &rows, "", None, None, &[], true);
        let rules = prompt.strip_suffix(&rows).unwrap();
        let single = crate::translation::ordinary::render_prompt("", "zh", "", "", title);
        let retry = render_subset_prompt(&prompt, "", &batch_json(&items[..1]));
        assert_eq!(rules.matches("move complete protected objects and styled phrases with their translated clauses").count(), 1);
        assert!(rules.contains("Never transfer text or markers between entries"));
        assert!(single.contains("move complete protected objects and styled phrases with their translated clauses"));
        assert!(retry.contains("move complete protected objects and styled phrases with their translated clauses"));
        assert!(rules.contains("Move complete formula blocks and styled phrases with their translated clauses"));
        assert!(rules.contains("Preserve its leading marker in first position"));
        assert!(rules.contains("fixed in the PDF"));
        assert_eq!(prompt.matches("A7").count(), 1);
    }

    #[test]
    fn protected_title_objects_move_inside_their_item_in_mixed_batches() {
        let items = [
            RequestRow { input: r#"<ref-part-0><ref-0/>Seeing <f id="1">R</f><ref-1/></ref-part-0>"#.into(), layout_label: Some("reference_entry:17:0".into()), math_context: None },
            RequestRow { input: "<ref-part-0><ref-2/>A <style id='6'>field</style> guide<ref-3/></ref-part-0>".into(), layout_label: Some("reference_entry:18:0".into()), math_context: None },
            RequestRow { input: r#"Move <f id="12">x</f> past <f id="4">y</f>."#.into(), layout_label: Some("text".into()), math_context: None },
        ];
        let rows = batch_json(&items);
        let prompt = render_batch_prompt("", "zh", &rows, "", None, None, &[], false);
        assert!(prompt.contains("Move complete formula blocks and styled phrases with their translated clauses within the same input item."));
        assert!(prompt.contains("move complete protected objects and styled phrases with their translated clauses"));
        assert!(prompt.contains("Never transfer text or markers between entries or fragments"));
        assert!(prompt.ends_with(&rows));
    }

    #[test]
    fn bibliography_rules_translate_only_titles_and_keep_metadata_local_on_retry() {
        let reference = r#"<ref-part-0><ref-0/>Optical <f id="41">RI₂</f></ref-part-0><ref-part-1> sensors<ref-1/></ref-part-1>"#;
        let items = [
            RequestRow { input: "References".into(), layout_label: Some("title".into()), math_context: None },
            RequestRow { input: reference.into(), layout_label: Some("reference_entry:1:0".into()), math_context: None },
            RequestRow { input: "1. Repeat the measurement.".into(), layout_label: Some("list_item".into()), math_context: None },
        ];
        let prompt = render_batch_prompt("", "zh", &batch_json(&items), "", None, None, &[], true);
        let retry = render_subset_prompt(&prompt, "", &batch_json(&items[1..2]));
        for (request, index) in [(&prompt, 1usize), (&retry, 0usize)] {
            let (rules, input) = request.rsplit_once("\n## Here is the input:\n").unwrap();
            assert!(rules.contains("Translate standalone bibliography headings"));
            assert!(rules.contains("translate only the title of the cited work"));
            assert!(rules.contains("authors, journal or conference names, years, volumes, issues, pages and DOIs unchanged"));
            assert!(rules.contains("<ref-N/>") && rules.contains("<ref-part-N>") && rules.contains("</ref-part-N>"));
            assert!(rules.contains("in its original span without expanding it"));
            assert!(rules.contains("For that item, write nothing outside the spans"));
            assert!(!rules.contains("titles and venues"));
            assert!(rules.contains("inline <f> block"));
            let rows: serde_json::Value = serde_json::from_str(input).unwrap();
            assert_eq!(rows[index]["input"], reference);
            assert_eq!(request.matches("RI₂").count(), 1);
        }
        let list = render_batch_prompt("", "zh", &batch_json(&items[2..]), "", None, None, &[], true);
        assert!(list.contains("Keep each list item separate."));
        assert!(!list.contains("<ref-part-N>"));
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
