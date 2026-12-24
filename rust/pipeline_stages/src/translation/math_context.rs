use super::{
    cross_references::{
        continues_equation_reference, equation_mentions, is_body, is_equation_label,
        parenthesized_labels, reference_boundary,
    },
    formula_text::{math_rules, read_display_lines},
};
use crate::shared::formula_helper::FUNCTION_SUFFIX;
use crate::shared::layout_helper::{
    CharacterLike, MAX_MATH_RULE_HEIGHT, UnicodePart, flat_curve_overlaps_box,
    get_char_unicode_string,
};
use babeldoc_ir::{
    BoundingBox, ParagraphLayoutRole, ParagraphOrigin, RenderScope, SourceRenderMode,
    StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload, StylesAndFormulasIrDocument,
    StylesAndFormulasIrPage, StylesAndFormulasParagraph, StylesAndFormulasParagraphContent,
};
use regex::Regex;
use serde_json::{Map, Value, json};
use std::{
    collections::{HashMap, HashSet},
    sync::LazyLock,
};

type Location = (usize, usize);

#[derive(Clone, Debug, Default)]
pub struct MathIndex {
    section: usize,
    final_body_paragraphs: HashSet<Location>,
    body_tail: Option<(usize, String)>,
    pending_introduction: Option<Location>,
    equations: Vec<Equation>,
    display_parts: HashSet<Location>,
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

impl MathIndex {
    pub fn previous_page_body(&self, next_page: usize) -> Option<&str> {
        self.body_tail
            .as_ref()
            .filter(|(previous, _)| *previous + 1 == next_page)
            .map(|(_, text)| text.as_str())
    }

    pub fn is_display_part(&self, page_index: usize, paragraph_index: usize) -> bool {
        self.display_parts.contains(&(page_index, paragraph_index))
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
            for (index, paragraph) in page.paragraphs().iter().enumerate() {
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
                let introduces = is_body(paragraph.origin()) && introduces_equation(text);
                for (applies, above) in [(explains, true), (introduces, false)] {
                    if applies
                        && let Some(equation) = adjacent_equation(page, &equations, bounds, above)
                    {
                        let group = if above { &mut item.above } else { &mut item.below };
                        group.extend(
                            equation_group(page, &equations, equation, above)
                                .into_iter()
                                .map(|index| page_start + index),
                        );
                    }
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
                (page_index, text.to_owned())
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
            body_tail: Some((13, "Applying Eq.".into())),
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
