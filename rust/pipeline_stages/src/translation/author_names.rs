//! Identify bylines before batching. Byte ranges point into the untouched, tagged
//! translation input, never the PDF text stream or an LLM-rewritten paragraph.
use super::llm_only::ParagraphFacts;
use super::ordinary::{InputPlaceholder, TranslateInput};
use regex::Regex;
use std::{collections::HashSet, ops::Range, sync::LazyLock};

pub fn chinese(language: &str) -> bool {
    let lang = language.trim().to_ascii_lowercase();
    matches!(lang.split(['-', '_']).next(), Some("zh" | "cmn"))
        || matches!(
            lang.as_str(),
            "chinese" | "simplified chinese" | "traditional chinese" | "中文"
        )
}

#[derive(Debug, Clone)]
pub struct Name {
    pub source: String,
    pub range: Range<usize>,
}

#[derive(Debug)]
pub struct Byline {
    pub title: String,
    pub rows: Vec<(usize, Vec<Name>)>,
    pub affiliation: String,
}

static AFFILIATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
    r"(?i)\b(?:university|department|faculty|institute|laborator(?:y|ies)|school|college|academy|centre|center|hospital|research|division|corporation|engineering|technology|science[s]?|campus|inc|ltd|foundation|national|street|road|avenue|postal|china|usa|corresponding|email|affiliations?)\b|@|://"
).unwrap()
});
static SECTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
    r"(?i)\b(?:abstract|keywords?|introduction|copyright|received|accepted|journal|references|bibliography|figure|table|results|conclusions?|methods?|discussion|supplementary|appendix|article|information)\b"
).unwrap()
});

// All non-name material must be accounted for. In particular, a superscript
// comma before a star is not an author delimiter followed by a new author.
static PERSON: LazyLock<Regex> = LazyLock::new(|| {
    let word = r"(?:\p{Lu}[\p{L}\p{M}’'\-‐‑]*\.?|(?:\p{Lu}\.){2,})(?:[-‐‑]\p{Lu}[\p{L}\p{M}]*\.?)*";
    Regex::new(&format!(r"^(?:and\s+)?(?P<name>{word}(?:\s+(?:(?:de|del|der|di|da|la|van|von|al|bin)\s+)*{word}){{1,5}})(?:\s+[a-z])?(?:\s*(?:\[\d+\]|[0-9⁰¹²³⁴⁵⁶⁷⁸⁹*∗⁎†‡§✉#]+))*$"))
        .unwrap()
});
static SEPARATOR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[,;，、；&]|\s+and\s+").unwrap());
static MARK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:[a-z]|[0-9⁰¹²³⁴⁵⁶⁷⁸⁹*∗⁎†‡§✉#]+|\[\d+\])$").unwrap());

fn masked(input: &TranslateInput) -> String {
    let mut view = input.text.clone();
    let mut seen = HashSet::new();
    for placeholder in &input.placeholders {
        let tokens = match placeholder {
            InputPlaceholder::Formula(f) => [Some(&f.token), None],
            InputPlaceholder::Rich(r) => [Some(&r.left), Some(&r.right)],
        };
        for token in tokens
            .into_iter()
            .flatten()
            .filter(|s| !s.is_empty() && seen.insert(s.as_str()))
        {
            for (offset, _) in input.text.match_indices(token) {
                let mut mask = " ".repeat(token.len());
                // A linked superscript can absorb the comma and following space.
                // Keep a delimiter in the parsing view only, never in the output.
                if let InputPlaceholder::Formula(f) = placeholder
                    && f.source_chars.trim_end().ends_with([',', ';', '，', '；'])
                {
                    mask.replace_range(..1, ",");
                }
                view.replace_range(offset..offset + token.len(), &mask);
            }
        }
    }
    view
}

fn parse_row(text: &str, view: &str) -> Option<Vec<Name>> {
    if view.len() > 16384 || AFFILIATION.is_match(view) || SECTION.is_match(view) {
        return None;
    }
    let mut names = Vec::new();
    let mut start = 0;
    for (end, next) in SEPARATOR
        .find_iter(view)
        .map(|m| (m.start(), m.end()))
        .chain(std::iter::once((view.len(), view.len())))
    {
        let segment = &view[start..end];
        let field = segment.trim();
        let offset = start + segment.len() - segment.trim_start().len();
        start = next;
        if field.is_empty() || (!names.is_empty() && MARK.is_match(field)) {
            continue;
        }
        let capture = PERSON.captures(field)?.name("name")?;
        let range = offset + capture.start()..offset + capture.end();
        // Never replace through the middle of a style/link boundary.
        if text.get(range.clone())? != capture.as_str() {
            return None;
        }
        let source = capture
            .as_str()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if source.len() > 160 || !source.chars().any(char::is_alphabetic) {
            return None;
        }
        names.push(Name { source, range });
    }
    (!names.is_empty()).then_some(names)
}

pub(crate) fn affiliation_boundary(previous: &str, next: &str) -> bool {
    (AFFILIATION.is_match(next) || parse_row(next, next).is_some())
        && parse_row(previous, previous).is_some()
}

pub(crate) fn candidate_label(label: &str) -> bool {
    matches!(
        label,
        "plain text"
            | "text"
            | "paragraph"
            | "paragraph_hybrid"
            | "author"
            | "authors"
            | "author_info_hybrid"
            | "fallback_line"
    )
}

/// Use the actual marker-bearing inputs when available. Plain facts are also
/// used by the read-only planning API, which has no translator placeholders.
pub fn detect<'a>(
    page: &[ParagraphFacts],
    input: impl Fn(usize) -> Option<&'a TranslateInput>,
) -> Option<Byline> {
    let (title_index, title) = page.iter().enumerate().find(|(_, p)| {
        (p.title
            || matches!(
                p.layout_label.as_deref(),
                Some("doc_title" | "title_hybrid")
            ))
            && !p.invisible_metadata
            && p.unicode.as_deref().is_some_and(|s| {
                s.split_whitespace().count() >= 2
                    && s.chars().any(char::is_alphabetic)
                    && !s.trim_start().starts_with(|c: char| c.is_ascii_digit())
            })
    })?;
    let mut rows = Vec::new();
    let mut affiliation = String::new();
    let mut has_marker = false;
    for (index, p) in page.iter().enumerate().skip(title_index + 1) {
        let Some(raw) = p.unicode.as_deref() else {
            break;
        };
        if p.invisible_metadata
            || p.cid
            || p.debug_id.is_none()
            || p.pure_numeric
            || p.placeholder_only
        {
            break;
        }
        let label = p.layout_label.as_deref().unwrap_or_default();
        if !candidate_label(label)
            && !matches!(label, "affiliation" | "footnote" | "footnote_hybrid")
        {
            break;
        }
        if SECTION.is_match(raw) {
            break;
        }
        if AFFILIATION.is_match(raw) || label == "affiliation" {
            if !rows.is_empty() {
                for p in &page[index..] {
                    let Some(raw) = p.unicode.as_deref() else {
                        break;
                    };
                    if SECTION.is_match(raw)
                        || (!AFFILIATION.is_match(raw)
                            && p.layout_label.as_deref() != Some("affiliation"))
                    {
                        break;
                    }
                    let line = raw
                        .split_whitespace()
                        .take_while(|part| !part.contains('@'))
                        .collect::<Vec<_>>()
                        .join(" ");
                    if !line.is_empty() && !line.contains("://") {
                        if !affiliation.is_empty() {
                            affiliation.push('\n');
                        }
                        affiliation.extend(line.chars().take(600 - affiliation.chars().count()));
                    }
                    if affiliation.chars().count() >= 600 {
                        break;
                    }
                }
            }
            break;
        }
        if label.starts_with("footnote") {
            break;
        }
        let prepared = input(index);
        let text = prepared.map_or(raw, |v| v.text.as_str());
        if text.len() > 16384 {
            break;
        }
        let view = prepared.map(masked);
        let Some(names) = parse_row(text, view.as_deref().unwrap_or(text)) else {
            // A name that straddles style or link boundaries cannot be safely
            // replaced. Keep that row out of all prose requests as well.
            if let Some(visible) = view.as_deref()
                && parse_row(visible, visible).is_some()
            {
                rows.push((index, Vec::new()));
                continue;
            }
            break;
        };
        if let (Some(first), Some(size)) = (
            rows.first()
                .and_then(|(i, _): &(usize, Vec<Name>)| page[*i].font_size),
            p.font_size,
        ) && (size < first * 0.83 || size > first * 1.2)
        {
            break;
        }
        has_marker |= matches!(label, "author" | "authors" | "author_info_hybrid")
            || p.has_superscript
            || prepared.is_some_and(|v| !v.placeholders.is_empty())
            || raw.contains(['*', '∗', '†', '‡', '¹', '²']);
        rows.push((index, names));
    }
    if rows.is_empty()
        || (rows.len() == 1 && rows[0].1.len() == 1 && !has_marker && affiliation.is_empty())
    {
        return None;
    }
    Some(Byline {
        title: title.unicode.clone()?,
        rows,
        affiliation,
    })
}

#[derive(Debug, PartialEq)]
pub struct ReconstructedRow {
    pub text: String,
    pub unresolved: bool,
}

pub fn reconstruct(
    text: &str,
    names: &[Name],
    replacements: &[String],
    keep_original: &HashSet<String>,
) -> Option<ReconstructedRow> {
    if names.len() != replacements.len() {
        return None;
    }
    let mut out = String::new();
    let mut unresolved = false;
    let mut pos = 0;
    for (name, target) in names.iter().zip(replacements) {
        out.push_str(text.get(pos..name.range.start)?);
        if target == &name.source
            || target.trim().is_empty()
            || target.contains(['<', '>', '{', '}', '\n', '\r'])
        {
            out.push_str(text.get(name.range.clone())?);
            unresolved |= !keep_original.contains(&name.source);
        } else {
            out.push_str(target);
        }
        pos = name.range.end;
    }
    out.push_str(text.get(pos..)?);
    Some(ReconstructedRow { text: out, unresolved })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_exact_source_spans_and_distinguish_manual_retention_from_failed_names() {
        let source = "Nora Bell*, Alex  Finch [2]";
        let names = parse_row(source, source).unwrap();
        let targets = ["诺拉".to_owned(), "Alex Finch".to_owned()];
        let row = reconstruct(source, &names, &targets, &HashSet::new()).unwrap();
        assert_eq!(row.text, "诺拉*, Alex  Finch [2]");
        assert!(row.unresolved);
        let kept = HashSet::from(["Alex Finch".to_owned()]);
        let manual = reconstruct(source, &names, &targets, &kept).unwrap();
        assert_eq!(manual.text, row.text);
        assert!(!manual.unresolved);
        assert!(reconstruct(source, &names, &targets[..1], &kept).is_none());
        assert!(reconstruct("Nora Bell", &names, &targets, &kept).is_none());
    }
}
