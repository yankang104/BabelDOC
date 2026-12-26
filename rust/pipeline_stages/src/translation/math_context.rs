use super::{
    cross_references::{
        continues_equation_reference, equation_mentions, is_body, is_equation_label,
        parenthesized_labels, reference_boundary,
    },
    formula_text::{math_rules, read_display_lines},
    ordinary::{ParagraphPart, paragraph_parts},
};
use crate::shared::formula_helper::FUNCTION_SUFFIX;
use crate::shared::layout_helper::{
    CharacterLike, MAX_MATH_RULE_HEIGHT, UnicodePart, flat_curve_overlaps_box,
    get_char_unicode_string, is_stencil_image,
};
use babeldoc_ir::{
    BoundingBox, ParagraphLayoutRole, ParagraphOrigin, RenderScope, SourceRenderMode,
    StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload, StylesAndFormulasIrDocument,
    StylesAndFormulasIrPage, StylesAndFormulasParagraph, StylesAndFormulasParagraphContent,
};
use regex::Regex;
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::LazyLock,
};

type Location = (usize, usize);

/// Absolute source page, paragraph ordinal on that page and half-open composition range.
pub type InlineFormulaKey = (usize, usize, usize, usize);

pub fn inline_formula_keys(
    document: &StylesAndFormulasIrDocument,
    page_offset: usize,
) -> Vec<InlineFormulaKey> {
    use StylesAndFormulasParagraphContent::{Formula, StyledSourceText};

    let mut keys = Vec::new();
    for page in document.pages() {
        let absolute_page = page_offset + page.page_number().0 as usize;
        for (ordinal, paragraph) in page.paragraphs().iter().enumerate() {
            if paragraph.unicode().is_none()
                || !paragraph.content().iter().any(|part| match part {
                    Formula { .. } => true,
                    StyledSourceText { value } => *value.literal_reference(),
                })
            {
                continue;
            }
            // Use exactly the grouping used by both request builders, including
            // continuations spanning multiple source compositions.
            for part in paragraph_parts(paragraph, page.formulas(), absolute_page).0 {
                if let ParagraphPart::Protected(marker) = part {
                    let range = marker.composition_range;
                    keys.push((absolute_page, ordinal, range.start, range.end));
                }
            }
        }
    }
    keys
}

#[derive(Clone, Debug, Default)]
pub struct MathIndex {
    inline_ids: HashMap<InlineFormulaKey, i64>,
    assigned_inline_ids: HashSet<i64>,
    literal_inline_ids: BTreeSet<i64>,
    section: usize,
    final_body_paragraphs: HashSet<Location>,
    body_tail: Option<(Location, String)>,
    pending_introduction: Option<Location>,
    equations: Vec<Equation>,
    display_parts: HashSet<Location>,
    publication_notices: HashSet<Location>,
    paragraphs: HashMap<Location, ParagraphMath>,
    destinations: HashMap<i64, (Option<i64>, usize)>,
    definitions: HashMap<String, Vec<Definition>>,
}

#[derive(Clone, Debug)]
struct Equation {
    page: usize,
    section: usize,
    bounds: BoundingBox,
    label: String,
    anchors: Vec<i64>,
    parts: Vec<usize>,
    lines: Option<Vec<String>>,
}

#[derive(Clone, Debug, Default)]
struct ParagraphMath {
    section: usize,
    mentions: Vec<Mention>,
    above: Vec<usize>,
    below: Vec<usize>,
    symbols: Vec<String>,
}

#[derive(Clone, Debug)]
struct Mention {
    label: String,
    anchor: Option<i64>,
    requires_anchor: bool,
}

#[derive(Clone, Debug)]
struct Definition {
    section: usize,
    location: Location,
    meaning: String,
}

pub fn introduces_equation(text: &str) -> bool {
    static INTRODUCTION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:[:：,，]|\b(?:as follows|is|are|solving|so|we have that|where|(?:given|expressed|described|defined|obtained) by(?: the equation)?|(?:written|defined|expressed) as|yields?|we (?:get|obtain|have))|如下|可得)\s*$").unwrap()
    });
    INTRODUCTION.is_match(text)
}

pub fn explains_equation(text: &str) -> bool {
    static EXPLANATION: LazyLock<Regex> =
        LazyLock::new(|| {
            Regex::new(r"(?i)^\s*[\p{M}\p{S}\p{P}\p{Lm}]*\s*(?:(?:where|in which|here|and|or)\b|其中|式中)")
                .unwrap()
        });
    EXPLANATION.is_match(text)
}

// An unfinished clause can introduce a nearby display without one of the
// conventional lead-ins. This alone never predicts a display on another page.
fn unfinished_clause(text: &str) -> bool {
    let end = text.trim_end().trim_end_matches(['\'', '"', '’', '”', ')', '）', ']', '}', '»', '」', '』']).trim_end();
    !end.ends_with(['.', '!', '?', ';', '。', '！', '？', '；', '…'])
        && end.chars().any(char::is_alphabetic)
}

impl MathIndex {
    pub fn inline_id(&self, page: usize, paragraph: usize, start: usize, end: usize) -> Option<i64> {
        self.inline_ids.get(&(page, paragraph, start, end)).copied()
    }

    pub fn reserved_inline_ids(&self) -> Vec<i64> {
        self.literal_inline_ids.iter().copied().collect()
    }

    fn reserve_literal_inline_ids(&mut self, text: &str) {
        if !text.contains("<f id=\"") {
            return;
        }
        static OPENING: LazyLock<Regex> =
            LazyLock::new(|| Regex::new(r#"<f id="([1-9][0-9]*)">"#).unwrap());
        self.literal_inline_ids.extend(
            OPENING.captures_iter(text).filter_map(|cap| cap[1].parse::<i64>().ok()),
        );
    }

    pub(crate) fn register_inline_formulas(
        &mut self,
        keys: &[InlineFormulaKey],
        ids: &[i64],
    ) -> Result<(), String> {
        if ids.len() != keys.len() {
            return Err(format!(
                "register_inline_formulas returned {} IDs for {} sources",
                ids.len(), keys.len()
            ));
        }
        // Validate the entire reply before exposing any of it to later stages.
        let mut sources = HashMap::with_capacity(keys.len());
        let mut assigned = HashSet::with_capacity(ids.len());
        for (&key, &id) in keys.iter().zip(ids) {
            if id <= 0 || self.literal_inline_ids.contains(&id) {
                return Err(format!("register_inline_formulas returned invalid or reserved ID {id}"));
            }
            let previous = self.inline_ids.get(&key).copied();
            if previous.is_some_and(|old| old != id) || sources.insert(key, id).is_some() {
                return Err(format!("register_inline_formulas returned conflicting IDs for {key:?}"));
            }
            if !assigned.insert(id) || (previous.is_none() && self.assigned_inline_ids.contains(&id)) {
                return Err(format!("register_inline_formulas returned duplicate ID {id}"));
            }
        }
        self.inline_ids.extend(sources);
        self.assigned_inline_ids.extend(assigned);
        Ok(())
    }

    pub fn previous_page_body(&self, next_page: usize) -> Option<&str> {
        self.body_tail
            .as_ref()
            .filter(|((previous, _), _)| *previous + 1 == next_page)
            .map(|(_, text)| text.as_str())
    }

    pub fn is_display_part(&self, page_index: usize, paragraph_index: usize) -> bool {
        self.display_parts.contains(&(page_index, paragraph_index))
    }

    pub fn is_publication_notice(&self, page_index: usize, paragraph_index: usize) -> bool {
        self.publication_notices.contains(&(page_index, paragraph_index))
    }

    pub fn set_destinations(&mut self, destinations: HashMap<i64, (Option<i64>, usize)>) {
        self.destinations = destinations;
    }

    pub fn add_document(&mut self, document: &StylesAndFormulasIrDocument, page_offset: usize) {
        for page in document.pages() {
            let page_index = page_offset + page.page_number().0 as usize;
            let page_start = self.equations.len();
            let mut equations = collect_equations(page, page_index, document.fonts());
            if let Some(location) = self.pending_introduction.take()
                && location.0 + 1 == page_index
                && let Some(first) = opening_equation(page, &equations)
            {
                self.paragraphs.get_mut(&location).unwrap().below.extend(
                    equation_group(page, &equations, first, false)
                        .into_iter()
                        .map(|index| page_start + index),
                );
            }
            let mut prior_page = self.previous_page_body(page_index).map(str::to_owned);
            let mut last_body = None;
            let mut headings = Vec::new();
            let initial_section = self.section;
            let notices = super::paragraph_helpers::publication_notice_fragments(page);
            for (index, paragraph) in page.paragraphs().iter().enumerate() {
                // All split parts are indexed before any is translated. Reserve
                // literal source tags even on later pages or in plain prose.
                if let Some(text) = paragraph.unicode().as_deref() {
                    self.reserve_literal_inline_ids(text);
                }
                if notices[index] {
                    self.publication_notices.insert((page_index, index));
                    continue;
                }
                if paragraph.source_artwork().is_some() {
                    last_body = None;
                    prior_page = None;
                    continue;
                }
                let Some(bounds) = *paragraph.bounding_box() else {
                    continue;
                };
                let Some(text) = paragraph.unicode().as_deref() else {
                    continue;
                };
                let mut continuation = None;
                if reference_boundary(paragraph.origin()) {
                    if matches!(
                        paragraph.origin(),
                        ParagraphOrigin::DocumentText {
                            layout_role: ParagraphLayoutRole::Title,
                            ..
                        }
                    ) {
                        self.section += 1;
                        headings.push((bounds, self.section));
                    }
                    prior_page = None;
                    last_body = None;
                } else if is_body(paragraph.origin()) {
                    continuation = prior_page
                        .as_deref()
                        .or(last_body.map(|(_, text)| text))
                        .filter(|left| continues_equation_reference(left, text));
                    last_body = Some((index, text));
                }
                let location = (page_index, index);
                let mut item = read_paragraph(page, paragraph, text, continuation);
                let follows_page_end = prior_page.is_some() && last_body.is_some();
                if last_body.is_some() {
                    prior_page = None;
                }
                item.section = self.section;
                let definitions = extract_definitions(page, paragraph);
                let explains = explains_equation(text) || !definitions.is_empty();
                for (symbol, meaning) in definitions {
                    self.definitions
                        .entry(symbol)
                        .or_default()
                        .push(Definition {
                            section: self.section,
                            location,
                            meaning,
                        });
                }
                let body = is_body(paragraph.origin());
                let introduces = body && introduces_equation(text);
                let check_below = introduces || (body && unfinished_clause(text));
                // A real display can open the page even when the text below it
                // does not begin with a conventional explanation such as "where".
                for (applies, above) in [(body || explains, true), (check_below, false)] {
                    if applies
                        && let Some(equation) = adjacent_equation(page, &equations, bounds, above)
                    {
                        // An empty detector box must not break a real continuation.
                        // A display painted as image masks still separates the clauses,
                        // even though it cannot provide a textual math context.
                        if equations[equation].lines.is_none()
                            && region_glyphs(page, equations[equation].bounds).is_empty()
                            && !region_has_stencil(page, equations[equation].bounds)
                        {
                            continue;
                        }
                        let group = if above { &mut item.above } else { &mut item.below };
                        group.extend(
                            equation_group(page, &equations, equation, above)
                                .into_iter()
                                .map(|index| page_start + index),
                        );
                    }
                }
                // The last equation may be on the preceding page. Link its
                // explanation locally so the two paragraphs remain independent.
                if follows_page_end && explains && item.above.is_empty()
                    && let Some((previous, _)) = &self.body_tail
                    && let Some(lead) = self.paragraphs.get(previous)
                    && !lead.below.is_empty()
                    && !equations.iter().any(|eq| eq.bounds.y >= bounds.y2 && same_column(eq.bounds, bounds))
                {
                    item.above.clone_from(&lead.below);
                }
                if introduces
                    || !item.mentions.is_empty()
                    || !item.above.is_empty()
                    || !item.below.is_empty()
                    || !item.symbols.is_empty()
                {
                    self.paragraphs.insert(location, item);
                }
            }
            self.body_tail = last_body.map(|(index, text)| {
                self.final_body_paragraphs.insert((page_index, index));
                if introduces_equation(text) {
                    let bounds = page.paragraphs()[index].bounding_box().unwrap();
                    if !equations.iter().any(|equation| {
                        same_column(equation.bounds, bounds) && equation.bounds.y2 <= bounds.y + 3.0
                    }) {
                        self.pending_introduction = Some((page_index, index));
                    }
                }
                ((page_index, index), text.to_owned())
            });
            for equation in &mut equations {
                self.display_parts
                    .extend(equation.parts.drain(..).map(|index| (page_index, index)));
                equation.section = headings
                    .iter()
                    .rev()
                    .find(|(heading, _)| {
                        heading.y >= equation.bounds.y2 && same_column(*heading, equation.bounds)
                    })
                    .map_or(initial_section, |(_, section)| *section);
                if equation.lines.is_none() {
                    log::warn!(target: "babeldoc.translation", "Missing math context on page {} at {:?}: could not read display equation {}", page_index + 1, equation.bounds, equation.label);
                }
            }
            self.equations.extend(equations);
        }
    }

    fn resolve(&self, mention: &Mention, section: usize, location: Location) -> Option<usize> {
        let mut candidates = self
            .equations
            .iter()
            .enumerate()
            .filter(|(_, equation)| equation.label == mention.label);
        let destination = mention.anchor.and_then(|link| self.destinations.get(&link));
        if let Some(&(anchor, page)) = destination {
            let mut linked = candidates.clone().filter(|(_, equation)| {
                equation.page == page && anchor.is_some_and(|id| equation.anchors.contains(&id))
            });
            if let Some((index, _)) = linked.next() {
                return linked.next().is_none().then_some(index);
            }
            if mention.requires_anchor {
                return None;
            }
            let mut targets = candidates
                .clone()
                .filter(|(_, equation)| equation.page == page);
            if let Some((index, _)) = targets.next() {
                return targets.next().is_none().then_some(index);
            }
            if anchor.is_some()
                || page != location.0
                || !self.final_body_paragraphs.contains(&location)
            {
                return None;
            }
            let (index, target) = candidates.next()?;
            if target.page != page + 1 || target.section != section || candidates.next().is_some() {
                return None;
            }
            let first = self
                .equations
                .iter()
                .enumerate()
                .filter(|(_, equation)| equation.page == target.page && !equation.label.is_empty())
                .max_by(|(_, left), (_, right)| left.bounds.y2.total_cmp(&right.bounds.y2))?;
            return (first.0 == index).then_some(index);
        }
        if mention.requires_anchor {
            return None;
        }
        let mut local = candidates
            .clone()
            .filter(|(_, equation)| equation.section == section);
        if let Some((index, _)) = local.next() {
            return local.next().is_none().then_some(index);
        }
        let (index, _) = candidates.next()?;
        candidates.next().is_none().then_some(index)
    }

    pub fn adjacent_displays(&self, page: usize, paragraph: usize) -> (Option<usize>, Option<usize>) {
        let Some(item) = self.paragraphs.get(&(page, paragraph)) else {
            return (None, None);
        };
        (item.above.first().copied(), item.below.first().copied())
    }

    pub fn for_paragraph(&self, page_index: usize, paragraph_index: usize) -> Option<Value> {
        let location = (page_index, paragraph_index);
        let item = self.paragraphs.get(&location)?;
        let mut context = Map::new();
        let mut matches = Vec::new();
        for mention in &item.mentions {
            if let Some(index) = self.resolve(mention, item.section, location) {
                matches.push(index);
            } else if !mention.requires_anchor {
                log::warn!(target: "babeldoc.translation", "Missing math context on page {}, paragraph {}: equation {} is absent or ambiguous", page_index + 1, paragraph_index + 1, mention.label);
            }
        }
        let mut equations = Vec::new();
        let mut included = Vec::new();
        for &index in matches.iter().chain(&item.above).chain(&item.below) {
            let equation = &self.equations[index];
            if included.contains(&index) {
                continue;
            }
            let Some(lines) = &equation.lines else {
                continue;
            };
            included.push(index);
            equations.push(json!({"label":equation.label, "lines":lines}));
        }
        if !equations.is_empty() {
            context.insert("equations".into(), Value::Array(equations));
        }
        let mut variables = Map::new();
        for symbol in &item.symbols {
            let Some(definitions) = self.definitions.get(symbol) else {
                continue;
            };
            if let Some(definition) = definitions.iter().rev().find(|definition| {
                definition.section == item.section && definition.location < location
            }) {
                variables.insert(symbol.clone(), Value::String(definition.meaning.clone()));
            }
        }
        if !variables.is_empty() {
            context.insert("variables".into(), Value::Object(variables));
        }
        (!context.is_empty()).then_some(Value::Object(context))
    }
}

pub(super) fn normalize_label(text: &str) -> String {
    text.replace([' ', '\u{a0}'], "")
        .replace('（', "(")
        .replace('）', ")")
}

pub(super) fn collect_symbols(expression: &str, symbols: &mut Vec<String>) {
    static TERMS: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"([A-Za-z]{3,}|\bln\b)|(?:[∆Δ∂d])?\p{L}[\p{M}′″]*(?:_\((?:[^()]|\([^()]*\))*\))?",
        )
        .unwrap()
    });
    let value = expression
        .trim()
        .trim_start_matches(['~', '≈', '±'])
        .trim_start();
    if super::ordinary::quantity_pattern()
        .find(value)
        .is_some_and(|quantity| quantity.as_str() == value)
    {
        return;
    }
    for token in TERMS.captures_iter(expression) {
        if let Some(word) = token.get(1) {
            if let Some(name) = FUNCTION_SUFFIX.find(word.as_str())
                && (1..=2).contains(&name.start())
            {
                collect_symbols(&word.as_str()[..name.start()], symbols);
            }
            continue;
        }
        let symbol = &token[0];
        if !symbols.iter().any(|existing| existing == symbol) {
            symbols.push(symbol.into());
        }
    }
}

fn read_paragraph(
    page: &StylesAndFormulasIrPage,
    paragraph: &StylesAndFormulasParagraph,
    text: &str,
    preceding: Option<&str>,
) -> ParagraphMath {
    let mut item = ParagraphMath::default();
    let mut links = Vec::new();
    for part in paragraph.content() {
        let StylesAndFormulasParagraphContent::Formula { id } = part else {
            continue;
        };
        let formula = page.formulas().get(*id);
        let Some(expression) = &formula.expression else {
            continue;
        };
        collect_symbols(expression, &mut item.symbols);
        if let Some(link) = formula
            .characters
            .iter()
            .filter_map(|glyph| *glyph.link_anchor_id())
            .find(|id| *id > 0)
        {
            links.push((normalize_label(expression), link));
        }
    }
    item.mentions = paragraph_mentions(text, preceding, links);
    item
}

pub(super) fn numbered_references(text: &str) -> impl Iterator<Item = (usize, String)> + '_ {
    static NUMBERED_REFERENCE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\beq(?:n|uation)?s?\.?\s+([0-9]{1,3}(?:\.[0-9]{1,3})*[a-z]?)\b").unwrap()
    });
    NUMBERED_REFERENCE.captures_iter(text).filter_map(|reference| {
        let number = reference.get(1).unwrap();
        if text[number.end()..].trim_start().starts_with(['+', '−', '=', '/', '×', '^', '<', '>']) {
            return None;
        }
        Some((number.start(), format!("({})", number.as_str())))
    })
}

fn paragraph_mentions(
    text: &str,
    preceding: Option<&str>,
    mut links: Vec<(String, i64)>,
) -> Vec<Mention> {
    let explicit = equation_mentions(text, preceding);
    let mut mentions = Vec::new();
    let mut labels = parenthesized_labels(text).map(|range| {
        let requires_anchor = !explicit.contains(&range);
        (range.start, normalize_label(&text[range]), requires_anchor)
    }).collect::<Vec<_>>();
    labels.extend(numbered_references(text).map(|(offset, label)| (offset, label, false)));
    labels.sort_by_key(|(offset, ..)| *offset);
    for (_, label, requires_anchor) in labels {
        if requires_anchor && links.is_empty() {
            continue;
        }
        let anchor = links
            .iter()
            .position(|(source, _)| *source == label || source == label.trim_matches(['(', ')']))
            .map(|index| links.remove(index).1);
        if !requires_anchor || anchor.is_some() {
            mentions.push(Mention {
                label,
                anchor,
                requires_anchor,
            });
        }
    }
    mentions
}

fn styled_text(characters: &[StylesAndFormulasCharacter]) -> String {
    let parts = characters
        .iter()
        .map(UnicodePart::Character)
        .collect::<Vec<_>>();
    get_char_unicode_string(&parts).unwrap()
}

fn extract_definitions(
    page: &StylesAndFormulasIrPage,
    paragraph: &StylesAndFormulasParagraph,
) -> Vec<(String, String)> {
    let mut prose = String::new();
    let mut occurrences = Vec::new();
    for part in paragraph.content() {
        match part {
            StylesAndFormulasParagraphContent::Formula { id } => {
                let formula = page.formulas().get(*id);
                let Some(expression) = &formula.expression else {
                    prose.push(';');
                    continue;
                };
                prose.push(' ');
                prose.push_str(expression);
                occurrences.push((expression.as_str(), prose.len()));
                prose.push(' ');
            }
            StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                prose.push_str(&styled_text(value.characters()));
                prose.push(' ');
            }
        }
    }
    read_definitions(&prose, &occurrences)
}

fn read_definitions(prose: &str, occurrences: &[(&str, usize)]) -> Vec<(String, String)> {
    static SYMBOL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^((?:[∆Δ∂])?\p{L}{1,2}[\p{M}′″]*(?:_\([^()]*\))?)(?:\s*\([^)]*=.*\))?$")
            .unwrap()
    });
    static NUMBER_OF: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\bno[.:]\s*of\b").unwrap());
    static SINGLE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s*(?:(?:denotes?|represents?|stands for|refers to|is defined as|is (?:the|a|an))\s+|(?:表示|代表|为)\s*)([^,.;:，。；：]+)").unwrap()
    });
    static PAIR: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)^\s*(?:denote|represent|are)\s+([^,.;:]+?)\s+and\s+([^,.;:]+?),?\s+respectively\b",
        )
        .unwrap()
    });
    static CLAUSE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\s+(?:where|that|which|but|while|and|when|if|with entries)\b").unwrap()
    });
    let phrase = |meaning: &str| meaning.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut definitions = Vec::new();
    let mut occurrences = occurrences.iter().peekable();
    while let Some(&(expression, end)) = occurrences.next() {
        let Some(symbol) = SYMBOL.captures(expression) else {
            continue;
        };
        if let Some(&(other, other_end)) = occurrences.peek()
            && prose[end..other_end - other.len()].trim() == "and"
            && let Some(other_symbol) = SYMBOL.captures(other)
        {
            if let Some(pair) = PAIR.captures(&prose[*other_end..]) {
                let first = phrase(&pair[1]);
                let second = phrase(&pair[2]);
                if first.starts_with("the ")
                    && !second.starts_with("the ")
                    && first.split_whitespace().count() == 2
                    && second.contains(' ')
                {
                    occurrences.next();
                    continue;
                }
                definitions.push((symbol[1].into(), first));
                definitions.push((other_symbol[1].into(), second));
            }
            occurrences.next();
            continue;
        }
        let following = NUMBER_OF.replace_all(&prose[end..], "number of");
        if let Some(meaning) = SINGLE.captures(&following) {
            let meaning = CLAUSE.split(&meaning[1]).next().unwrap();
            if meaning.chars().any(char::is_alphabetic) {
                definitions.push((symbol[1].into(), phrase(meaning)));
            }
        }
    }
    definitions
}

fn same_column(first: BoundingBox, second: BoundingBox) -> bool {
    first.x < second.x2 && second.x < first.x2
}

fn same_body_column(
    page: &StylesAndFormulasIrPage,
    paragraph: BoundingBox,
    equation: BoundingBox,
) -> bool {
    if same_column(paragraph, equation) {
        return true;
    }
    let mut left = paragraph.x;
    let mut right = paragraph.x2;
    for item in page.paragraphs().iter().filter(|item| is_body(item.origin())) {
        if let Some(bounds) = item.bounding_box()
            && (bounds.x - paragraph.x).abs() <= 40.0
        {
            left = left.min(bounds.x);
            right = right.max(bounds.x2);
        }
    }
    equation.x <= right + 24.0 && equation.x2 >= left - 24.0
}

fn opening_equation(page: &StylesAndFormulasIrPage, equations: &[Equation]) -> Option<usize> {
    let (index, first) = equations
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.bounds.y2.total_cmp(&right.bounds.y2))?;
    let preceding = page.paragraphs().iter().any(|paragraph| {
        (is_body(paragraph.origin()) || reference_boundary(paragraph.origin()))
            && paragraph
                .bounding_box()
                .is_some_and(|bounds| bounds.y2 > first.bounds.y2)
    });
    (!preceding).then_some(index)
}

fn equation_group(
    page: &StylesAndFormulasIrPage,
    equations: &[Equation],
    first: usize,
    above: bool,
) -> Vec<usize> {
    let mut group = vec![first];
    let mut current = &equations[first];
    while !current.label.is_empty()
        && let Some(next) = adjacent_equation(page, equations, current.bounds, above)
    {
        let following = &equations[next];
        if following.label.is_empty()
            || following.label == current.label
            || (above && following.bounds.y < current.bounds.y2)
            || (!above && following.bounds.y2 > current.bounds.y)
        {
            break;
        }
        group.push(next);
        current = following;
    }
    if above {
        group.reverse();
    }
    group
}

fn adjacent_equation(
    page: &StylesAndFormulasIrPage,
    equations: &[Equation],
    paragraph: BoundingBox,
    above: bool,
) -> Option<usize> {
    let distance = |bounds: BoundingBox| {
        if above {
            bounds.y - paragraph.y2
        } else {
            paragraph.y - bounds.y2
        }
    };
    let (index, gap) = equations
        .iter()
        .enumerate()
        .filter_map(|(index, equation)| {
            let gap = distance(equation.bounds);
            (same_body_column(page, paragraph, equation.bounds) && (-3.0..=36.0).contains(&gap))
                .then_some((index, gap))
        })
        .min_by(|(_, first), (_, second)| first.total_cmp(second))?;
    let obscured = page
        .paragraphs()
        .iter()
        .filter_map(|item| *item.bounding_box())
        .any(|bounds| {
            let separation = distance(bounds);
            same_body_column(page, paragraph, bounds)
                && same_body_column(page, equations[index].bounds, bounds)
                && separation >= 0.0
                && separation + (bounds.y2 - bounds.y) * 0.5 < gap
        });
    (!obscured).then_some(index)
}

struct Caption {
    bounds: BoundingBox,
    label: String,
    anchors: Vec<i64>,
}

fn region_has_stencil(page: &StylesAndFormulasIrPage, bounds: BoundingBox) -> bool {
    // Only unassigned page drawings can belong to a display. Inline masks
    // have already moved into the corresponding Formula in the page pool.
    page.forms().iter().any(|form| {
        let b = form.bounding_box();
        is_stencil_image(form.payload()) && form.clip().is_none() && form.text_clip().is_none()
            && b.x2 > b.x && b.y2 > b.y
            && (bounds.x..=bounds.x2).contains(&((b.x + b.x2) * 0.5))
            && (bounds.y..=bounds.y2).contains(&((b.y + b.y2) * 0.5))
    })
}

fn region_glyphs(
    page: &StylesAndFormulasIrPage,
    bounds: BoundingBox,
) -> Vec<StylesAndFormulasCharacter> {
    let mut glyphs = page
        .ungrouped_characters()
        .iter()
        .filter(|glyph| {
            let StylesAndFormulasCharacterPayload::SourceGlyph {
                visual_bbox,
                render_mode,
                visibility,
                ..
            } = glyph.payload()
            else {
                return false;
            };
            !matches!(
                render_mode,
                SourceRenderMode::Invisible | SourceRenderMode::ClipOnly
            ) && !visibility.ca_zero
                && !visibility.occluded_by_bg
                && !visibility.clipped
                && (bounds.x..=bounds.x2).contains(&((visual_bbox.x + visual_bbox.x2) * 0.5))
                && (bounds.y..=bounds.y2).contains(&((visual_bbox.y + visual_bbox.y2) * 0.5))
        })
        .cloned()
        .collect::<Vec<_>>();
    let main = |glyph: &StylesAndFormulasCharacter| {
        matches!(
            glyph.payload(),
            StylesAndFormulasCharacterPayload::SourceGlyph {
                scope: RenderScope::PageMainStream,
                ..
            }
        )
    };
    if glyphs.iter().any(main) {
        glyphs.retain(main);
    }
    glyphs
}

fn separate_label(glyphs: &mut Vec<StylesAndFormulasCharacter>) -> Option<String> {
    let mut ordered = glyphs
        .iter()
        .filter(|glyph| {
            glyph
                .char_unicode_cow()
                .is_some_and(|text| !text.trim().is_empty())
        })
        .collect::<Vec<_>>();
    ordered.sort_by(|left, right| left.bounding_box().x.total_cmp(&right.bounding_box().x));
    let split = ordered.windows(2).rposition(|pair| {
        let left = pair[0].bounding_box();
        let right = pair[1].bounding_box();
        right.x - left.x2 > right.y2 - right.y
    })? + 1;
    let label = normalize_label(
        &ordered[split..]
            .iter()
            .filter_map(|glyph| glyph.char_unicode_cow())
            .collect::<String>(),
    );
    if !is_equation_label(&label) {
        return None;
    }
    let boundary = ordered[split].bounding_box().x;
    glyphs.retain(|glyph| glyph.bounding_box().x < boundary);
    Some(label)
}

fn paragraph_fraction(
    page: &StylesAndFormulasIrPage,
    bounds: BoundingBox,
    expression: &str,
) -> Option<(String, [usize; 2])> {
    let height = bounds.y2 - bounds.y;
    let bar = math_rules(page.curves(), page.forms()).find(|rule| {
        rule.x >= bounds.x2
            && rule.x - bounds.x2 < height
            && (bounds.y..bounds.y2).contains(&rule.y)
            && (0.0..=MAX_MATH_RULE_HEIGHT).contains(&(rule.y2 - rule.y))
    })?;
    let width = bar.x2 - bar.x;
    let mut numerator = None;
    let mut denominator = None;
    for (index, paragraph) in page.paragraphs().iter().enumerate() {
        let Some(area) = paragraph.bounding_box() else {
            continue;
        };
        if area.x < bar.x - 0.25 * height
            || area.x2 > bar.x2 + 0.25 * height
            || ((area.x + area.x2) - (bar.x + bar.x2)).abs() > 0.75 * height
        {
            continue;
        }
        let row = if area.y >= bar.y && area.y - bar.y < height {
            &mut numerator
        } else if area.y2 <= bar.y2 + height * 0.25 && bar.y - area.y2 < height {
            &mut denominator
        } else {
            continue;
        };
        if row.is_some() {
            return None;
        }
        let mut text = String::new();
        for part in paragraph.content() {
            match part {
                StylesAndFormulasParagraphContent::Formula { id } => {
                    text.push_str(page.formulas().get(*id).expression.as_deref()?)
                }
                StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                    text.push_str(&styled_text(value.characters()));
                }
            }
            text.push(' ');
        }
        *row = Some((area.x2 - area.x, text, index));
    }
    let (top_width, top, top_index) = numerator?;
    let (bottom_width, bottom, bottom_index) = denominator?;
    (width - top_width.max(bottom_width) < height).then(|| {
        (
            format!("{} ({})/({})", expression.trim(), top.trim(), bottom.trim()),
            [top_index, bottom_index],
        )
    })
}

// A short relation can be identified as prose by layout detection when its
// left-hand side is printed in the body font. Require independent evidence
// from the equation number and the nearby text column before preserving it.
fn numbered_short_relation(
    page: &StylesAndFormulasIrPage,
    bounds: BoundingBox,
    caption: BoundingBox,
) -> bool {
    let em = caption.y2 - caption.y;
    let gap = caption.x - bounds.x2;
    em > 0.
        && bounds.x2 - bounds.x <= 9. * em
        && bounds.y2 - bounds.y <= 2. * em
        && gap >= em * 0.5
        && ((caption.y + caption.y2) - (bounds.y + bounds.y2)).abs() <= em
        && page.paragraphs().iter().any(|p| {
            is_body(p.origin()) && p.bounding_box().is_some_and(|column| {
                column.x <= bounds.x + em * 0.35
                    && column.x2 >= caption.x2 - em * 0.5
                    && (column.y - bounds.y2).max(bounds.y - column.y2) <= 6. * em
            })
        })
}

fn short_relation_text(
    paragraph: &StylesAndFormulasParagraph,
    page: &StylesAndFormulasIrPage,
) -> Option<String> {
    static LHS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*[\p{L}\p{N}]+\s*$").unwrap());
    let text = paragraph.unicode().as_deref()?;
    let (left, right) = text.split_once(['=', '≈', '≃', '≠', '≤', '≥', '≡', '∝'])?;
    if !LHS.is_match(left) || !right.chars().any(char::is_alphanumeric)
        || text.split_whitespace().count() > 6
        || !paragraph.content().iter().any(|p| matches!(p,
            StylesAndFormulasParagraphContent::Formula { id }
            if page.formulas().get(*id).expression.as_deref().is_some_and(|s| s.contains(['=', '≈', '≃', '≠', '≤', '≥', '≡', '∝']))))
        || paragraph.content().iter().filter(|part| matches!(part,
            StylesAndFormulasParagraphContent::StyledSourceText { value }
            if value.characters().iter().any(|glyph| glyph.char_unicode_cow().is_some_and(|s| s.chars().any(char::is_alphabetic))))).count() != 1
    {
        return None;
    }
    let mut parts = Vec::new();
    for part in paragraph.content() {
        match part {
            StylesAndFormulasParagraphContent::Formula { id } => parts.push(page.formulas().get(*id).expression.clone()?),
            StylesAndFormulasParagraphContent::StyledSourceText { value } => parts.push(styled_text(value.characters())),
        }
    }
    Some(parts.join(" ").trim().to_string())
}

fn collect_equations(
    page: &StylesAndFormulasIrPage,
    page_index: usize,
    fonts: &babeldoc_ir::FontPool,
) -> Vec<Equation> {
    let extensions = page
        .fonts()
        .iter()
        .map(|id| fonts.get(*id))
        .filter(|font| font.name.contains("MathExtension") || font.name.contains("CMEX"))
        .map(|font| font.source_key.as_str())
        .collect::<Vec<_>>();
    let mut captions = Vec::new();
    let mut bodies = Vec::new();
    for layout in page.layouts() {
        let class = layout.class_name().as_str();
        if !matches!(class, "isolate_formula" | "formula_caption") {
            continue;
        }
        let bounds = *layout.bounding_box();
        let mut glyphs = region_glyphs(page, bounds);
        let anchors = glyphs
            .iter()
            .filter_map(|glyph| *glyph.link_anchor_id())
            .filter(|id| *id < 0)
            .collect();
        if class == "formula_caption" {
            glyphs.sort_by(|left, right| left.bounding_box().x.total_cmp(&right.bounding_box().x));
            let text = glyphs
                .iter()
                .filter_map(CharacterLike::char_unicode_cow)
                .collect::<String>();
            let label = normalize_label(&text);
            if is_equation_label(&label)
                && !captions.iter().any(|caption: &Caption| {
                    caption.label == label
                        && same_column(caption.bounds, bounds)
                        && caption.bounds.y < bounds.y2
                        && caption.bounds.y2 > bounds.y
                })
            {
                captions.push(Caption {
                    bounds,
                    label,
                    anchors,
                });
            }
            continue;
        }
        if bodies.iter().any(|body: &Equation| {
            let other = body.bounds;
            (bounds.x - other.x)
                .abs()
                .max((bounds.x2 - other.x2).abs())
                .max((bounds.y - other.y).abs())
                .max((bounds.y2 - other.y2).abs())
                <= 1.0
        }) {
            continue;
        }
        let label = separate_label(&mut glyphs).unwrap_or_default();
        let bars = math_rules(page.curves(), page.forms())
            .filter(|bar| {
                flat_curve_overlaps_box(bar, &bounds)
                    || (bar.x >= bounds.x
                        && bar.x2 <= bounds.x2
                        && bar.y >= bounds.y
                        && bar.y2 <= bounds.y2
                        && bar.x2 - bar.x <= MAX_MATH_RULE_HEIGHT)
            })
            .collect::<Vec<_>>();
        let lines = read_display_lines(glyphs, &bars, page.styles(), &extensions);
        bodies.push(Equation {
            page: page_index,
            section: 0,
            bounds,
            label,
            anchors,
            parts: Vec::new(),
            lines,
        });
    }
    for (index, paragraph) in page.paragraphs().iter().enumerate() {
        if !is_body(paragraph.origin()) || paragraph.source_artwork().is_some() { continue; }
        let Some(bounds) = *paragraph.bounding_box() else { continue; };
        let mut aligned = captions.iter().filter(|caption| numbered_short_relation(page, bounds, caption.bounds));
        let Some(caption) = aligned.next() else { continue; };
        if aligned.next().is_some() || !bodies.iter().all(|body| {
            ((body.bounds.y + body.bounds.y2) - (caption.bounds.y + caption.bounds.y2)).abs()
                > caption.bounds.y2 - caption.bounds.y
                || body.bounds.x >= caption.bounds.x
                || same_column(body.bounds, bounds)
        }) { continue; }
        let Some(expression) = short_relation_text(paragraph, page) else { continue; };
        let matches_at_number = |other: &StylesAndFormulasParagraph| {
            is_body(other.origin()) && other.bounding_box().is_some_and(|b| numbered_short_relation(page, b, caption.bounds))
                && short_relation_text(other, page).is_some()
        };
        if page.paragraphs().iter().filter(|p| matches_at_number(p)).take(2).count() != 1 { continue; }
        if let Some(body) = bodies.iter_mut().find(|body| same_column(body.bounds, bounds)
            && body.bounds.y < bounds.y2 && body.bounds.y2 > bounds.y)
        {
            body.parts.push(index);
            if body.lines.is_none() { body.lines = Some(vec![expression]); }
        } else {
            bodies.push(Equation {
                page: page_index, section: 0, bounds, label: String::new(),
                anchors: paragraph.link_destination_ids().clone(), parts: vec![index],
                lines: Some(vec![expression]),
            });
        }
    }
    for paragraph in page.paragraphs() {
        let [StylesAndFormulasParagraphContent::Formula { id }] = paragraph.content().as_slice()
        else {
            continue;
        };
        let formula = page.formulas().get(*id);
        let Some(expression) = &formula.expression else {
            continue;
        };
        let relations = ['=', '≈', '≠', '≤', '≥', '≡', '→', '∝'];
        if !expression.contains(relations) {
            continue;
        }
        let mut parts = Vec::new();
        let lines = if expression.trim_end().ends_with(relations) {
            paragraph_fraction(page, formula.bounding_box, expression).map(|(text, indices)| {
                parts.extend(indices);
                vec![text]
            })
        } else {
            Some(vec![expression.clone()])
        };
        let mut anchors = paragraph.link_destination_ids().clone();
        anchors.extend(
            formula
                .characters
                .iter()
                .filter_map(|glyph| *glyph.link_anchor_id())
                .filter(|id| *id < 0),
        );
        bodies.push(Equation {
            page: page_index,
            section: 0,
            bounds: formula.bounding_box,
            label: String::new(),
            anchors,
            parts,
            lines,
        });
    }
    associate_captions(bodies, captions)
}

fn associate_captions(mut bodies: Vec<Equation>, captions: Vec<Caption>) -> Vec<Equation> {
    bodies.sort_by(|upper, lower| lower.bounds.y2.total_cmp(&upper.bounds.y2));
    let mut equations = Vec::new();
    for caption in captions {
        let overlaps = |body: &Equation| {
            body.bounds.y < caption.bounds.y2 && body.bounds.y2 > caption.bounds.y
        };
        let gap = |body: &Equation| {
            (body.bounds.x - caption.bounds.x2).max(caption.bounds.x - body.bounds.x2)
        };
        let Some(nearest) = bodies
            .iter()
            .filter(|body| overlaps(body))
            .min_by(|first, second| gap(first).total_cmp(&gap(second)))
        else {
            continue;
        };
        let aligned = nearest.bounds;
        let mut rows = Vec::new();
        let mut remaining = Vec::new();
        for body in bodies {
            if overlaps(&body) && same_column(aligned, body.bounds) {
                rows.push(body);
            } else {
                remaining.push(body);
            }
        }
        bodies = remaining;
        let mut rows = rows.into_iter();
        let mut equation = rows.next().unwrap();
        equation.label = caption.label;
        equation.anchors.extend(caption.anchors);
        for row in rows {
            equation.bounds.x = equation.bounds.x.min(row.bounds.x);
            equation.bounds.x2 = equation.bounds.x2.max(row.bounds.x2);
            equation.bounds.y = equation.bounds.y.min(row.bounds.y);
            equation.anchors.extend(row.anchors);
            equation.parts.extend(row.parts);
            equation.lines = equation.lines.zip(row.lines).map(|(mut upper, lower)| {
                upper.extend(lower);
                upper
            });
        }
        equations.push(equation);
    }
    equations.extend(bodies);
    equations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stencil_display_separates_prose_without_inventing_equation_text() {
        use babeldoc_ir::{
            DebugId, FormPayload, GraphicStateId, LayoutId, PageNumber, PageObjectId,
            PageOcrSignals, ParagraphId, ParagraphOcrState, PdfMatrix, RenderOrder,
            StylesAndFormulasFormInstance, StylesAndFormulasLayoutRegion,
        };
        let bounds = BoundingBox { x: 10., y: 40., x2: 140., y2: 60. };
        let body = |id, y, text: &str| StylesAndFormulasParagraph::new(
            vec![], ParagraphId(id), ParagraphOrigin::DocumentText {
                debug_id: DebugId(id.to_string()), layout_id: LayoutId(id),
                layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "plain text".into(),
            }, Some(BoundingBox { y, y2: y + 10., ..bounds }), None, vec![],
            RenderScope::PageMainStream, Some(text.to_owned()), false, false, None,
            ParagraphOcrState::VisibleVector, None, None,
        );
        let mask = |x, payload| StylesAndFormulasFormInstance::new(
            BoundingBox { x, y: 44., x2: x + 8., y2: 55. }, GraphicStateId(0), None, None,
            PdfMatrix { a: 8., b: 0., c: 0., d: 11., e: x, f: 44. }, payload,
            RenderScope::PageMainStream, RenderOrder::Original { order: 0, sub: 0 },
        );
        let stencil = || FormPayload::StencilRef { name: "Im1".into() };
        for (forms, display) in [
            (vec![], None),
            (vec![mask(200., stencil())], None),
            (vec![mask(35., FormPayload::XobjRef { name: "Photo".into(), target_xobj_id: None })], None),
            (vec![mask(35., stencil())], Some(0)),
        ] {
            let page = StylesAndFormulasIrPage::new(
                PageNumber(0), PageObjectId(1), BoundingBox { x: 0., y: 0., x2: 300., y2: 100. },
                PageOcrSignals::default(), vec![], vec![], Default::default(), Default::default(),
                vec![StylesAndFormulasLayoutRegion::new(LayoutId(0), bounds, "isolate_formula".into())],
                vec![], vec![], vec![body(1, 66., "The transmission can be calculated by"),
                    body(2, 25., "With (6) and (7), the phase follows.")], vec![], vec![], forms,
            );
            let document = StylesAndFormulasIrDocument::new(
                vec![page], vec![PageObjectId(1)], Default::default(), Default::default(),
                Default::default(), Default::default(), Default::default(),
            );
            let mut index = MathIndex::default();
            index.add_document(&document, 0);
            assert_eq!(index.adjacent_displays(0, 0), (None, display));
            assert_eq!(index.adjacent_displays(0, 1), (display, None));
            assert!(index.for_paragraph(0, 0).is_none());
            assert!(index.for_paragraph(0, 1).is_none());
        }
    }

    #[test]
    fn inline_registration_rejects_bad_replies_without_committing_a_prefix() {
        let mut index = MathIndex::default();
        index.reserve_literal_inline_ids(r#"<f id="7">literal</f> <f id="7"> <f id="13">"#);
        assert_eq!(index.reserved_inline_ids(), [7, 13]);
        let keys = [(2, 0, 1, 2), (2, 0, 2, 3)];
        for ids in [vec![8], vec![8, 9, 10], vec![8, 0], vec![8, -1], vec![8, 8], vec![8, 7]] {
            assert!(index.register_inline_formulas(&keys, &ids).is_err(), "{ids:?}");
            assert_eq!(index.inline_id(2, 0, 1, 2), None);
        }
        index.register_inline_formulas(&keys, &[8, 9]).unwrap();
        index.register_inline_formulas(&keys, &[8, 9]).unwrap();
        assert!(index.register_inline_formulas(&keys, &[10, 9]).is_err());
        assert!(index.register_inline_formulas(&[(3, 0, 1, 2)], &[8]).is_err());
        assert_eq!(index.inline_id(2, 0, 1, 2), Some(8));
        assert_eq!(index.inline_id(2, 0, 2, 3), Some(9));
        assert_eq!(index.inline_id(3, 0, 1, 2), None);
    }

    #[test]
    fn split_parts_share_absolute_inline_sources_and_grouped_composition_ranges() {
        use crate::runtime::shared_context::SharedContextRoot;
        use babeldoc_ir::{
            DebugId, Formula, FormulaPool, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
            ParagraphId, ParagraphOcrState, StyleId, StylesAndFormulasStyledSourceText,
        };

        let bounds = BoundingBox { x: 0., y: 0., x2: 100., y2: 100. };
        let mut formulas = FormulaPool::new();
        let mut formula = |continues_previous| StylesAndFormulasParagraphContent::Formula {
            id: formulas.push(Formula {
                expression: Some("x".into()), continues_previous, bounding_box: bounds,
                characters: vec![], curves: vec![], forms: vec![], x_offset: 0., y_offset: 0.,
                x_advance: 0., protection_reasons: vec![],
            }),
        };
        let paragraph = |id, text: Option<&str>, content| StylesAndFormulasParagraph::new(
            vec![], ParagraphId(id), ParagraphOrigin::DocumentText {
                debug_id: DebugId(id.to_string()), layout_id: LayoutId(0),
                layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "plain text".into(),
            },
            None, None, content, RenderScope::PageMainStream, text.map(str::to_owned),
            false, false, None, ParagraphOcrState::VisibleVector, None, None,
        );
        let prose = StylesAndFormulasParagraphContent::StyledSourceText {
            value: StylesAndFormulasStyledSourceText::new(false, bounds, StyleId(0), vec![]),
        };
        let paragraphs = vec![
            paragraph(31, None, vec![formula(false)]),
            paragraph(32, Some(r#"Example <f id="2">word</f>"#), vec![prose.clone()]),
            paragraph(77, Some("Use x and x"), vec![prose, formula(false), formula(true), formula(false)]),
        ];
        let page = StylesAndFormulasIrPage::new(
            PageNumber(3), PageObjectId(1), bounds, PageOcrSignals::default(), vec![], vec![],
            Default::default(), formulas, vec![], vec![], vec![], paragraphs, vec![], vec![], vec![],
        );
        let document = StylesAndFormulasIrDocument::new(
            vec![page], vec![PageObjectId(1)], Default::default(), Default::default(),
            Default::default(), Default::default(), Default::default(),
        );
        let root = SharedContextRoot::default();
        root.start_math_index(HashMap::new());
        root.index_part(&document, 20);
        root.index_part(&document, 30);
        let first = inline_formula_keys(&document, 20);
        assert_eq!(first, [(23, 2, 1, 3), (23, 2, 3, 4)]);
        assert_eq!(root.math_index(&document).reserved_inline_ids(), [2]);
        root.register_inline_formulas(&first, &[1, 3]).unwrap();
        let terms = root.math_index(&document);
        assert_eq!(terms.inline_id(23, 2, 1, 3), Some(1));
        let second = inline_formula_keys(&document, 30);
        root.register_inline_formulas(&second, &[4, 5]).unwrap();
        let body = root.math_index(&document);
        assert_eq!(body.inline_id(23, 2, 1, 3), Some(1));
        assert_eq!(body.inline_id(23, 2, 3, 4), Some(3));
        assert_eq!(body.inline_id(33, 2, 1, 3), Some(4));
        assert_eq!(body.inline_id(33, 2, 3, 4), Some(5));
        assert_eq!(body.inline_id(23, 2, 1, 2), None);
        root.start_math_index(HashMap::new());
        assert_eq!(root.math_index(&document).inline_id(23, 2, 1, 3), None);
    }

    fn equation(label: &str, line: &str, baseline: f64) -> Equation {
        Equation {
            page: 0,
            section: 1,
            bounds: BoundingBox {
                x: 30.,
                y: baseline,
                x2: 65.,
                y2: baseline + 8.,
            },
            label: label.into(),
            anchors: Vec::new(),
            parts: Vec::new(),
            lines: Some(vec![line.into()]),
        }
    }

    #[test]
    fn shared_caption_unites_aligned_rows_and_skips_the_other_column() {
        let caption = Caption {
            bounds: BoundingBox {
                x: 105.,
                y: 15.,
                x2: 115.,
                y2: 25.,
            },
            label: "(3.4a)".into(),
            anchors: vec![-4],
        };
        let mut other = equation("", "p=q", 14.);
        other.bounds.x = 210.;
        other.bounds.x2 = 235.;
        let rows = vec![equation("", "s=v", 10.), other, equation("", "q=u", 22.)];
        let equations = associate_captions(rows, vec![caption]);
        assert_eq!(equations.len(), 2);
        assert_eq!(equations[0].label, "(3.4a)");
        assert_eq!(equations[0].lines.as_ref().unwrap(), &["q=u", "s=v"]);
        assert_eq!(equations[0].anchors, [-4]);
        assert!(equations[1].label.is_empty());
    }

    #[test]
    fn mentions_precede_adjacent_equations_and_do_not_repeat_them() {
        let mut index = MathIndex::default();
        index.equations.push(equation("(2)", "u=v", 8.));
        index.equations.push(equation("(1)", "m=n", 40.));
        index.equations.push(equation("(3)", "p=q", 4.));
        let mentions = ["(1)", "(2)", "(1)"].map(|label| Mention {
            label: label.into(),
            anchor: None,
            requires_anchor: false,
        });
        index.paragraphs.insert(
            (0, 4),
            ParagraphMath {
                mentions: mentions.to_vec(),
                below: vec![2],
                ..ParagraphMath::default()
            },
        );
        let context = index.for_paragraph(0, 4).unwrap();
        assert_eq!(
            context,
            json!({"equations":[{"label":"(1)","lines":["m=n"]},{"label":"(2)","lines":["u=v"]},{"label":"(3)","lines":["p=q"]}]})
        );
        assert!(index.for_paragraph(0, 5).is_none());
    }

    #[test]
    fn document_links_take_priority_over_duplicate_local_labels() {
        let mut index = MathIndex::default();
        let first = equation("(6)", "r=s", 40.);
        let mut second = equation("(6)", "w=x", 10.);
        second.section = 2;
        second.page = 5;
        second.anchors.push(-8);
        index.equations.extend([first, second]);
        index.set_destinations(HashMap::from([
            (11, (Some(-8), 5)),
            (12, (Some(-11), 9)),
            (13, (None, 5)),
        ]));
        let mut mention = Mention {
            label: "(6)".into(),
            anchor: None,
            requires_anchor: false,
        };
        assert_eq!(index.resolve(&mention, 1, (0, 0)), Some(0));
        assert_eq!(index.resolve(&mention, 3, (0, 0)), None);
        mention.anchor = Some(11);
        assert_eq!(index.resolve(&mention, 1, (0, 0)), Some(1));
        mention.anchor = Some(12);
        assert_eq!(index.resolve(&mention, 1, (0, 0)), None);
        mention.anchor = Some(13);
        assert_eq!(index.resolve(&mention, 1, (0, 0)), Some(1));
    }

    #[test]
    fn a_page_end_reference_can_reach_the_first_equation_in_the_same_section() {
        let mut index = MathIndex::default();
        let mut target = equation("(4)", "u=v", 70.);
        target.page = 3;
        index.equations.push(target);
        index.final_body_paragraphs.insert((2, 7));
        index.set_destinations(HashMap::from([(10, (None, 2))]));
        let mention = Mention {
            label: "(4)".into(),
            anchor: Some(10),
            requires_anchor: false,
        };
        assert_eq!(index.resolve(&mention, 1, (2, 7)), Some(0));
        assert_eq!(index.resolve(&mention, 2, (2, 7)), None);
        assert_eq!(index.resolve(&mention, 1, (2, 6)), None);
        let mut earlier = equation("(3)", "m=n", 90.);
        earlier.page = 3;
        index.equations.push(earlier);
        assert_eq!(index.resolve(&mention, 1, (2, 7)), None);
        index.equations.pop();
        index.equations.push(equation("(4)", "x=y", 40.));
        assert_eq!(index.resolve(&mention, 1, (2, 7)), None);
    }

    #[test]
    fn an_unrelated_link_does_not_resolve_a_unique_equation_on_another_page() {
        let mut index = MathIndex::default();
        let mut target = equation("(4)", "u=v", 70.);
        target.page = 3;
        index.equations.push(target);
        index.final_body_paragraphs.extend([(1, 4), (2, 7), (4, 9)]);
        let mention = Mention {
            label: "(4)".into(),
            anchor: Some(10),
            requires_anchor: false,
        };
        index.set_destinations(HashMap::from([(10, (Some(-2), 2))]));
        assert_eq!(index.resolve(&mention, 1, (2, 7)), None);
        index.set_destinations(HashMap::from([(10, (None, 1))]));
        assert_eq!(index.resolve(&mention, 1, (2, 7)), None);
        assert_eq!(index.resolve(&mention, 1, (1, 4)), None);
        index.set_destinations(HashMap::from([(10, (None, 4))]));
        assert_eq!(index.resolve(&mention, 1, (4, 9)), None);
    }

    #[test]
    fn a_linked_parenthetical_without_a_cue_requires_the_equation_anchor() {
        let mut index = MathIndex::default();
        let mut target = equation("(7)", "u=v", 32.);
        target.anchors.push(-3);
        index.equations.push(target);
        index.set_destinations(HashMap::from([
            (8, (Some(-3), 0)),
            (9, (Some(-4), 0)),
            (10, (None, 0)),
            (11, (Some(-3), 1)),
        ]));
        let phrase = "The expression (7) is linear.";
        for printed in ["7", "(7)"] {
            let mentions = paragraph_mentions(phrase, None, vec![(printed.into(), 8)]);
            assert_eq!(index.resolve(&mentions[0], 2, (1, 0)), Some(0));
        }
        for anchor in [9, 10, 11, 12] {
            let mentions = paragraph_mentions(phrase, None, vec![("7".into(), anchor)]);
            assert_eq!(index.resolve(&mentions[0], 2, (1, 0)), None);
        }
        assert!(paragraph_mentions(phrase, None, vec![]).is_empty());
        assert!(paragraph_mentions(phrase, None, vec![("8".into(), 8)]).is_empty());
        let mentions = paragraph_mentions(
            "By Eq. (7), the fit (3) and (7) differ.",
            None,
            vec![("(3)".into(), 9)],
        );
        assert_eq!(mentions.len(), 2);
        assert!(!mentions[0].requires_anchor);
        assert!(mentions[1].requires_anchor);
    }

    #[test]
    fn prior_body_must_belong_to_the_immediately_preceding_page() {
        let index = MathIndex {
            body_tail: Some(((13, 2), "Applying Eq.".into())),
            ..MathIndex::default()
        };
        assert_eq!(index.previous_page_body(14), Some("Applying Eq."));
        assert_eq!(index.previous_page_body(15), None);
        assert_eq!(index.previous_page_body(13), None);
    }

    #[test]
    fn variables_exclude_measurements_functions_and_long_identifiers() {
        let mut symbols = Vec::new();
        for expression in [
            "1550 nm",
            "± 12 nm",
            "≈−2 nm",
            "α=νrsin(θ)+sqrt(β)",
            "logsig(v̂_(j))",
            "MSE=max(p,q)",
            "ds−dl",
            "x_(L_(j))",
            "abcos(ϕ)",
            "n_(eff)=1",
        ] {
            collect_symbols(expression, &mut symbols);
        }
        assert_eq!(
            symbols,
            [
                "α",
                "ν",
                "r",
                "θ",
                "β",
                "v̂_(j)",
                "p",
                "q",
                "ds",
                "dl",
                "x_(L_(j))",
                "a",
                "b",
                "ϕ",
                "n_(eff)"
            ]
        );
    }

    #[test]
    fn explicit_unparenthesized_numbers_match_printed_equation_labels_only() {
        let text = "Compare Eqn. 13 and Eq. 9b with Fig. 7 and 3 trials. See Equation 11.";
        let mentions = paragraph_mentions(text, None, vec![("9b".into(), 8)]);
        let labels = mentions.iter().map(|mention| (mention.label.as_str(), mention.anchor)).collect::<Vec<_>>();
        assert_eq!(labels, [("(13)", None), ("(9b)", Some(8)), ("(11)", None)]);
        assert!(paragraph_mentions("The equation 3x + 2 = 5 has a root.", None, vec![]).is_empty());
    }

    #[test]
    fn definitions_do_not_take_the_next_clause_or_another_pair() {
        let matrix = "G is the kernel matrix with entries G_(ij) = h(p,q).";
        assert_eq!(read_definitions(matrix, &[("G", 1)]), [("G".into(), "kernel matrix".into())]);
        let separate = "v denotes speed and h denotes height.";
        assert_eq!(
            read_definitions(
                separate,
                &[("v", 1), ("h", separate.find("h denotes").unwrap() + 1)]
            ),
            [("v".into(), "speed".into()), ("h".into(), "height".into())]
        );
        let unrelated =
            "p and q represent two modes. The coefficients are small and large, respectively.";
        assert!(read_definitions(unrelated, &[("p", 1), ("q", 7)]).is_empty());
    }

    #[test]
    fn quantity_abbreviations_preserve_the_measured_object() {
        for phrase in [
            "N is the total no. of items.",
            "N is the total no: of items and M is a count.",
        ] {
            assert_eq!(
                read_definitions(phrase, &[("N", 1)]),
                [("N".into(), "total number of items".into())]
            );
        }
    }

    #[test]
    fn a_shared_noun_does_not_define_one_symbol_by_an_adjective() {
        let phrase = "E and H are the electric and magnetic fields respectively.";
        assert!(read_definitions(phrase, &[("E", 1), ("H", 7)]).is_empty());
    }

    #[test]
    fn a_shared_article_does_not_hide_the_second_noun() {
        let phrase = "ε and μ are the permittivity and permeability, respectively.";
        let occurrences = [("ε", "ε".len()), ("μ", "ε and μ".len())];
        assert_eq!(
            read_definitions(phrase, &occurrences),
            [
                ("ε".into(), "the permittivity".into()),
                ("μ".into(), "permeability".into())
            ]
        );
    }

    #[test]
    fn two_complete_noun_phrases_define_the_pair_in_order() {
        let phrase =
            "u and v represent the fiber strain change and temperature change, respectively.";
        assert_eq!(
            read_definitions(phrase, &[("u", 1), ("v", 7)]),
            [
                ("u".into(), "the fiber strain change".into()),
                ("v".into(), "temperature change".into())
            ]
        );
    }

    #[test]
    fn explicit_definitions_are_scoped_to_a_section_and_ordered_by_proximity() {
        let phrase = "where λ denotes wavelength; θ is the incident angle.";
        let occurrences = [
            ("λ", phrase.find(" denotes").unwrap()),
            ("θ", phrase.find(" is").unwrap()),
        ];
        assert_eq!(
            read_definitions(phrase, &occurrences),
            [
                ("λ".into(), "wavelength".into()),
                ("θ".into(), "incident angle".into())
            ]
        );
        let pair = "p and q represent pressure and volume, respectively.";
        assert_eq!(
            read_definitions(pair, &[("p", 1), ("q", 7)]),
            [
                ("p".into(), "pressure".into()),
                ("q".into(), "volume".into())
            ]
        );
        assert!(read_definitions("u is almost constant.", &[("u", 1)]).is_empty());
        let mut index = MathIndex::default();
        index.definitions.insert(
            "p".into(),
            vec![
                Definition {
                    section: 0,
                    location: (0, 4),
                    meaning: "pressure".into(),
                },
                Definition {
                    section: 0,
                    location: (2, 3),
                    meaning: "power".into(),
                },
                Definition {
                    section: 1,
                    location: (3, 1),
                    meaning: "position".into(),
                },
            ],
        );
        let item = ParagraphMath {
            symbols: vec!["p".into(), "q".into()],
            ..ParagraphMath::default()
        };
        index.paragraphs.insert((2, 1), item.clone());
        index.paragraphs.insert((2, 8), item);
        index.paragraphs.insert(
            (3, 3),
            ParagraphMath {
                section: 1,
                symbols: vec!["p".into()],
                ..ParagraphMath::default()
            },
        );
        assert_eq!(
            index.for_paragraph(2, 1),
            Some(json!({"variables":{"p":"pressure"}}))
        );
        assert_eq!(
            index.for_paragraph(2, 8),
            Some(json!({"variables":{"p":"power"}}))
        );
        assert_eq!(
            index.for_paragraph(3, 3),
            Some(json!({"variables":{"p":"position"}}))
        );
    }

    #[test]
    fn introduction_and_explanation_only_apply_at_sentence_boundaries() {
        assert!(introduces_equation("The response is given by"));
        assert!(introduces_equation("Combining Eqs. (8) and (7):"));
        assert!(!introduces_equation(
            "The control is given by the operator."
        ));
        assert!(explains_equation("in which v is the velocity."));
        assert!(explains_equation("Where the parameter denotes speed."));
        assert!(explains_equation("ˆ where the parameter denotes speed."));
        assert!(!explains_equation("The point where the force is applied."));
    }
}
