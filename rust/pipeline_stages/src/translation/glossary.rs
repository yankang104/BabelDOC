use std::collections::HashMap;
use std::sync::LazyLock;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};

use crate::shared::layout_helper::unicode::is_python_strip_whitespace;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GlossaryEntry {
    pub source: String,
    pub target: String,
    pub target_language: Option<String>,
}

impl GlossaryEntry {
    pub fn new(source: impl Into<String>, target: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            target_language: None,
        }
    }

    fn definition(&self) -> Option<(&str, &str, &str)> {
        let (name, abbreviation) = split_definition(&self.source)?;
        let (translation, original) = split_definition(&self.target)?;
        (abbreviation == original && name != translation).then_some((name, translation, abbreviation))
    }

    pub(crate) fn apply_manual_name(&mut self, manual: &[Glossary]) {
        let Some((name, translation, abbreviation)) = self.definition() else { return };
        let source = normalize_source(name);
        for glossary in manual {
            let exact = glossary.matches(&source).find(|term| term.range() == (0..source.len()));
            let Some(found) = exact else { continue };
            let target = &glossary.entries[found.pattern().as_usize()].target;
            let (manual_name, existing) = split_definition(target).unwrap_or((target, ""));
            if existing == abbreviation {
                self.target.clone_from(target);
            } else {
                self.target.replace_range(..translation.len(), manual_name);
            }
            return;
        }
    }
}

pub(crate) struct Abbreviation<'text> {
    pub parentheses: regex::Match<'text>,
    pub word: regex::Match<'text>,
}

pub(crate) fn abbreviations(text: &str) -> impl Iterator<Item = Abbreviation<'_>> {
    static PATTERN: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"[（(]\s*([A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\s*[)）]").unwrap()
    });
    PATTERN.captures_iter(text).filter_map(|found| {
        let word = found.get(1)?;
        word.as_str().bytes().filter(u8::is_ascii_uppercase).nth(1)?;
        Some(Abbreviation { parentheses: found.get(0)?, word })
    })
}

fn split_definition(term: &str) -> Option<(&str, &str)> {
    let opening = term.rfind(['(', '（'])?;
    let name = term[..opening].trim_end();
    let suffix = &term[opening..];
    let found = abbreviations(suffix).next()?;
    (!name.is_empty() && found.parentheses.end() == suffix.len()).then_some((name, found.word.as_str()))
}

fn missing_definition<'terms>(
    mut required: Vec<(String, &str, &'terms GlossaryEntry)>,
    text: &str,
) -> Option<&'terms GlossaryEntry> {
    if required.is_empty() {
        return None;
    }
    let mut start = 0;
    for found in abbreviations(text) {
        let prefix: String = text[start..found.parentheses.start()].split_whitespace().collect();
        start = found.parentheses.end();
        let longest = required.iter().enumerate()
            .filter(|(_, (name, word, _))| *word == found.word.as_str() && prefix.ends_with(name))
            .max_by_key(|(_, (name, ..))| name.len());
        if let Some((index, _)) = longest {
            required.remove(index);
        }
    }
    required.first().map(|&(_, _, entry)| entry)
}

#[derive(Clone, Debug)]
pub struct Glossary {
    pub name: String,
    pub entries: Vec<GlossaryEntry>,
    normalized_sources: Vec<String>,
    matcher: Option<AhoCorasick>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GlossaryError {
    EmptyPattern,
    Matcher(String),
}

impl std::fmt::Display for GlossaryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyPattern => f.write_str("empty glossary source is not supported"),
            Self::Matcher(message) => f.write_str(message),
        }
    }
}
impl std::error::Error for GlossaryError {}

#[test]
fn bibliography_glossary_ignores_formula_markup_and_protected_values() {
    let glossary = Glossary::new(
        "manual",
        ["id", "f", "1570", "code", "light field", "laser"]
            .into_iter()
            .map(|term| GlossaryEntry::new(term, "译词"))
            .collect(),
    ).unwrap();
    let text = r#"laser light <f id="1570">code &amp; λ</f> field"#;
    assert_eq!(glossary.active_entries_for_text(text), vec![("laser".to_owned(), "译词".to_owned())]);
    assert_eq!(glossary.active_entries_for_text("id code").len(), 2);
}

impl Glossary {
    pub fn new(
        name: impl Into<String>,
        entries: Vec<GlossaryEntry>,
    ) -> Result<Self, GlossaryError> {
        Self::new_with_source_spelling_votes(name, entries, false)
    }

    fn new_with_source_spelling_votes(
        name: impl Into<String>,
        entries: Vec<GlossaryEntry>,
        prefer_frequent_spelling: bool,
    ) -> Result<Self, GlossaryError> {
        let mut groups: Vec<(String, Vec<(GlossaryEntry, usize)>)> = Vec::new();
        let mut group_indices: HashMap<String, usize> = HashMap::new();
        for entry in entries {
            let normalized = normalize_source(&entry.source);
            if normalized.is_empty() {
                continue;
            }
            if let Some(index) = group_indices.get(&normalized).copied() {
                if !prefer_frequent_spelling {
                    continue;
                }
                let (_, group) = &mut groups[index];
                if let Some((_, count)) = group
                    .iter_mut()
                    .find(|(candidate, _)| candidate.source == entry.source)
                {
                    *count += 1;
                } else {
                    group.push((entry, 1));
                }
            } else {
                group_indices.insert(normalized.clone(), groups.len());
                groups.push((normalized, vec![(entry, 1)]));
            }
        }
        let mut unique = Vec::with_capacity(groups.len());
        let mut normalized_sources = Vec::with_capacity(groups.len());
        for (normalized, group) in groups {
            normalized_sources.push(normalized);
            if !prefer_frequent_spelling {
                unique.push(
                    group
                        .into_iter()
                        .next()
                        .expect("each normalized source group has an entry")
                        .0,
                );
                continue;
            }
            let mut selected = group[0].0.clone();
            let mut highest_count = group[0].1;
            for (entry, count) in group.into_iter().skip(1) {
                if count > highest_count
                    || (count == highest_count
                        && entry.source.chars().cmp(selected.source.chars()).is_lt())
                {
                    selected = entry;
                    highest_count = count;
                }
            }
            unique.push(selected);
        }
        let matcher = if unique.is_empty() {
            None
        } else {
            Some(
                AhoCorasickBuilder::new()
                    .match_kind(MatchKind::Standard)
                    .build(normalized_sources.iter().map(String::as_bytes))
                    .map_err(|error| GlossaryError::Matcher(error.to_string()))?,
            )
        };
        Ok(Self {
            name: name.into(),
            entries: unique,
            normalized_sources,
            matcher,
        })
    }

    fn matches<'source>(&'source self, normalized: &'source str) -> impl Iterator<Item = aho_corasick::Match> + 'source {
        self.matcher.iter()
            .flat_map(move |matcher| matcher.find_overlapping_iter(normalized.as_bytes()))
            .filter(move |mat| {
                let index = mat.pattern().as_usize();
                is_standalone_match(
                    normalized,
                    mat.start(),
                    mat.end(),
                    self.normalized_sources[index].as_str(),
                )
            })
    }

    pub fn active_entries_for_text(&self, text: &str) -> Vec<(String, String)> {
        // Combined bibliography entries can still contain complete protected spans.
        // Keep a boundary so the words on either side cannot form a spurious term.
        let prose = text.contains("<f id=\"").then(|| {
            super::paragraph_helpers::INLINE_FORMULA.replace_all(text, "\u{fffc}")
        });
        let normalized = normalize_source(prose.as_deref().unwrap_or(text));
        let mut seen = std::collections::HashSet::new();
        self.matches(&normalized)
            .filter_map(|mat| {
                let index = mat.pattern().as_usize();
                seen.insert(index).then(|| {
                    (
                        self.entries[index].source.clone(),
                        self.entries[index].target.clone(),
                    )
                })
            })
            .collect()
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from("source,target,tgt_lng\r\n");
        for entry in &self.entries {
            out.push_str(&csv_field(&entry.source));
            out.push(',');
            out.push_str(&csv_field(&entry.target));
            out.push(',');
            out.push_str(&csv_field(entry.target_language.as_deref().unwrap_or("")));
            out.push_str("\r\n");
        }
        out
    }
}

pub fn missing_term<'terms>(
    glossaries: &'terms [Glossary],
    auto_name: &str,
    source: &str,
    translated: &str,
    caption: Option<&str>,
) -> Option<&'terms GlossaryEntry> {
    let source = normalize_source(source);
    let caption = caption.map(normalize_source);
    let mut matches = Vec::new();
    for glossary in glossaries {
        let automatic = glossary.name == auto_name;
        for found in glossary.matches(&source) {
            let entry = &glossary.entries[found.pattern().as_usize()];
            let definition = entry.definition();
            if automatic && definition.is_none() && !caption.as_ref().is_some_and(|text| {
                let term = &source[found.start()..found.end()];
                term.contains(' ') && text.match_indices(term).any(|(start, _)| {
                    text[start + term.len()..].trim_start().strip_prefix(['(', '（'])
                        .is_some_and(|value| value.trim_start().starts_with(char::is_numeric))
                })
            }) {
                continue;
            }
            matches.push((found.start(), found.end(), definition, entry));
        }
    }
    matches.sort_by_key(|&(start, end, ..)| (start, std::cmp::Reverse(end)));
    let mut covered = 0;
    let mut target = None;
    let mut definitions = Vec::new();
    for (start, end, definition, entry) in matches {
        if start < covered {
            continue;
        }
        covered = end;
        if let Some((_, name, abbreviation)) = definition {
            definitions.push((name.split_whitespace().collect(), abbreviation, entry));
            continue;
        }
        let expected = normalize_source(&entry.target);
        if expected == source[start..end] {
            continue;
        }
        let normalized = target.get_or_insert_with(|| normalize_source(translated).replace(' ', ""));
        if !normalized.contains(&expected.replace(' ', "")) {
            return missing_definition(definitions, translated).or(Some(entry));
        }
    }
    missing_definition(definitions, translated)
}

pub fn normalize_source(source: &str) -> String {
    let mut normalized = String::new();
    let mut cursor = 0;
    for found in abbreviations(source) {
        normalized.push_str(&source[cursor..found.parentheses.start()]);
        normalized.push_str(" (");
        normalized.push_str(found.word.as_str());
        normalized.push(')');
        cursor = found.parentheses.end();
    }
    if cursor == 0 {
        return collapse_python_whitespace(&source.to_lowercase());
    }
    normalized.push_str(&source[cursor..]);
    collapse_python_whitespace(&normalized.to_lowercase())
}

/// Reports whether the matched span stands on its own instead of being glued to a
/// neighbouring ASCII alphanumeric word character.
fn is_standalone_match(text: &str, start: usize, end: usize, source: &str) -> bool {
    let Some(first) = source.chars().next() else {
        return true;
    };
    let Some(last) = source.chars().next_back() else {
        return true;
    };
    if first.is_ascii_alphanumeric()
        && let Some(previous) = text.get(..start).and_then(|left| left.chars().next_back())
        && previous.is_ascii_alphanumeric()
    {
        return false;
    }
    if last.is_ascii_alphanumeric()
        && let Some(next) = text.get(end..).and_then(|right| right.chars().next())
        && next.is_ascii_alphanumeric()
    {
        return false;
    }
    true
}

fn collapse_python_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_space = false;
    for ch in text.chars() {
        if is_python_strip_whitespace(ch) {
            if !out.is_empty() {
                pending_space = true;
            }
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(ch);
        }
    }
    out
}

fn csv_field(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        let mut out = String::with_capacity(field.len() + 2);
        out.push('"');
        for ch in field.chars() {
            if ch == '"' {
                out.push('"');
            }
            out.push(ch);
        }
        out.push('"');
        out
    } else {
        field.to_owned()
    }
}

/// Preserves insertion-ordered source groups and chooses the codepoint-smallest tied target.
pub fn finalize_terms(
    name: impl Into<String>,
    raw_terms: &[(String, String)],
) -> Result<Option<Glossary>, GlossaryError> {
    if raw_terms.is_empty() {
        return Ok(None);
    }
    let mut source_indices: HashMap<&str, usize> = HashMap::new();
    let mut groups: Vec<(&str, usize, Vec<(&str, usize)>)> = Vec::new();
    for (source, target) in raw_terms {
        let index = if let Some(index) = source_indices.get(source.as_str()) {
            *index
        } else {
            let index = groups.len();
            source_indices.insert(source, index);
            groups.push((source, 0, Vec::new()));
            index
        };
        let group = &mut groups[index];
        group.1 += 1;
        let targets = &mut group.2;
        if let Some((_, count)) = targets
            .iter_mut()
            .find(|(candidate, _)| *candidate == target)
        {
            *count += 1;
        } else {
            targets.push((target, 1));
        }
    }
    let mut entries = Vec::with_capacity(raw_terms.len());
    for (source, source_count, targets) in groups {
        let mut targets = targets.into_iter();
        let (mut target, mut best_count) = targets.next().expect("each source group has a target");
        for (candidate, count) in targets {
            if count > best_count
                || (count == best_count && candidate.chars().cmp(target.chars()).is_lt())
            {
                target = candidate;
                best_count = count;
            }
        }
        for _ in 0..source_count {
            entries.push(GlossaryEntry::new(source, target));
        }
    }
    Glossary::new_with_source_spelling_votes(name, entries, true).map(Some)
}

