//! Metadata, fragment markers, and link normalization for bibliography entries.

use regex::Regex;
use std::{ops::Range, sync::LazyLock};

/// The optional label can be localized, while the identifier keeps its source glyphs.
pub struct InlineReference {
    pub label: Option<Range<usize>>,
    pub identifier: Range<usize>,
}

pub fn inline_references(text: &str) -> impl Iterator<Item = InlineReference> + '_ {
    static REFERENCE: LazyLock<Regex> = LazyLock::new(|| {
        let number = r"\d+(?:\.\d+)*";
        let panel = r"(?:\s*\(\s*[a-z]\s*\)|[a-z])?";
        let figure = format!(r"[a-z]?{number}{panel}(?:\s*[-–—]\s*(?:\([a-z]\)|[a-z]?{number}{panel}))*");
        Regex::new(&format!(
            r"(?ix)\b(?:fig(?:ure)?s?|tables?|eq(?:uation)?s?|ref(?:erence)?s?)\.?\s*(?P<figure>{figure})|\btables?\.?\s*(?P<roman>(?-i:[IVXLCDM]+)\b)|(?P<citation>\[\s*\d+(?:\s*[,;–—-]\s*\d+)*\s*\])|(?P<url>(?:https?://|www\.|\b10\.\d{{4,9}}/)[^\s<>\[\]]+)"
        )).expect("inline reference grammar")
    });
    REFERENCE.captures_iter(text).filter_map(|captures| {
        if let Some(value) = captures.name("figure").or_else(|| captures.name("roman")) {
            let start = captures.get(0)?.start();
            let label_end = start + text[start..value.start()].trim_end().len();
            let mut identifier = value.range();
            // At the head of a caption, the trailing full stop is part of
            // the printed number and usually shares its weight.
            if text[..start].trim().is_empty() && text[identifier.end..].starts_with('.') {
                identifier.end += 1;
            }
            return Some(InlineReference { label: Some(start..label_end), identifier });
        }
        if let Some(value) = captures.name("citation") {
            return Some(InlineReference { label: None, identifier: value.range() });
        }
        let url = captures.name("url")?;
        let mut literal = url.as_str().trim_end_matches(['.', ',', ';', ':', '!', '?']);
        while literal.ends_with(')') && literal.matches(')').count() > literal.matches('(').count() {
            literal = &literal[..literal.len() - 1];
        }
        Some(InlineReference { label: None, identifier: url.start()..url.start() + literal.len() })
    })
}
/// Source ranges to carry through a bibliography translation verbatim.
pub fn reference_metadata_ranges(text: &str) -> Vec<Range<usize>> {
    static NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^\s*(?:\[\s*\d+\s*\]|\(\s*\d+\s*\)|\d+[.)])\s*").unwrap());
    static AUTHOR_FIRST: LazyLock<Regex> = LazyLock::new(|| {
        let surname = r"\p{L}[\p{L}’'–-]*(?:[- ]+\p{L}[\p{L}’'–-]*){0,4}";
        let initials = r"(?:\p{Lu}\.\s*){1,5}";
        let author = format!(r"{surname}\s*,\s*{initials}");
        Regex::new(&format!(
            r"^\s*(?:{author})(?:(?:,\s*|\s*(?:&|and)\s*){author})*(?:\s*et\s+al\.)?"
        ))
        .unwrap()
    });
    static QUOTED_TITLE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"[,.]\s*[“"]"#).unwrap());
    static INITIALS_FIRST: LazyLock<Regex> = LazyLock::new(|| {
        let initials = r"(?:\p{Lu}\.(?:-\p{Lu}\.)?\s*){1,5}";
        let surname = r"(?:\p{Ll}+\s+){0,3}\p{Lu}[\p{L}\p{M}’'–-]+";
        let author = format!(r"{initials}{surname}");
        Regex::new(&format!(
            r"^\s*{author}(?:(?:,\s*(?:and\s+)?|\s+(?:and|&)\s+){author})*(?:\s+et\s+al)?\."
        )).unwrap()
    });
    static METADATA: LazyLock<Regex> = LazyLock::new(|| {
        let unit = super::ordinary::measurement_unit_pattern();
        let quantity = format!(r"\b\d+(?:[.,]\d+)?(?:\s*[-–—±]\s*\d+(?:[.,]\d+)?)?\s*-?{unit}");
        let link = r"(?i:(?:\bdoi:\s*)?(?:(?:https?://|www\.)[^\s<>]+|\b10\.\d{4,9}/[^\s<>]+))";
        let label = r"(?i:\b(?:art\.?\s+no|vol|no|pp?|article)(?:\.\s*|\s+))";
        let month = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)";
        let day = r"(?:0?[1-9]|[12][0-9]|3[01])";
        let days = format!(r"{day}(?:\s*[–—-]\s*{day})?");
        let date = format!(r"(?i:\b(?:{days}\s+{month}\.?\s+|{month}\.?\s+{days},?\s+|{month}(?:\.\s*|\s+))\d{{4}}[a-z]?\b)");
        let code = r"(?:[A-Z]\d+[-–—][A-Z]|[A-Za-z]\d{4,}|\d{4,}[A-Za-z])";
        let field = format!(
            r"(?:{label}(?:{code}|[A-Za-z]?\d+[A-Za-z]?)|\b{code})(?:\s*[–—-]\s*(?:{code}|\d+))*\b"
        );
        Regex::new(&format!(
            r"{link}|{quantity}|{date}|{field}|(?:\.\d+)+\b|\b\d+(?:\s*[.,–—-]\s*\d+)*\b",
        ))
        .unwrap()
    });
    let start = NUMBER.find(text).map_or(0, |m| m.end());
    let after_number = &text[start..];
    let authors_end = if let Some(authors) = AUTHOR_FIRST.find(after_number)
        .or_else(|| INITIALS_FIRST.find(after_number))
    {
        start + authors.as_str().trim_end().len()
    } else if let Some(title) = QUOTED_TITLE.find(after_number) {
        start + title.start()
    } else {
        start
    };
    let mut ranges = Vec::new();
    if authors_end > 0 {
        ranges.push(0..authors_end);
    }
    ranges.extend(
        METADATA
            .find_iter(&text[authors_end..])
            .map(|m| (authors_end + m.start())..(authors_end + m.end())),
    );
    ranges
}

pub fn reference_parts(text: &str) -> Option<Vec<&str>> {
    let mut parts = Vec::new();
    let mut text = text.trim();
    while !text.is_empty() {
        let ordinal = parts.len();
        let start = format!("<ref-part-{ordinal}>");
        let end = format!("</ref-part-{ordinal}>");
        let (piece, rest) = text.strip_prefix(&start)?.split_once(&end)?;
        parts.push(piece);
        text = rest.trim_start();
    }
    Some(parts)
}

pub fn join_spaced_reference_links(text: &str) -> String {
    rewrite_spaced_reference_links(text).unwrap_or_else(|| text.to_owned())
}

/// Repair character-spaced links, retaining the input buffer when no link changes.
pub fn join_spaced_reference_links_owned(text: String) -> String {
    rewrite_spaced_reference_links(&text).unwrap_or(text)
}

fn rewrite_spaced_reference_links(text: &str) -> Option<String> {
    static SCHEME: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?i)\bh[\s\u{200b}]+t[\s\u{200b}]+t[\s\u{200b}]+p(?:[\s\u{200b}]+s)?[\s\u{200b}]+:[\s\u{200b}]+/[\s\u{200b}]+/",
        )
        .unwrap()
    });
    let gap = |ch: char| ch.is_whitespace() || ch == '\u{200b}';
    let mut output = None;
    let mut copied = 0;
    for scheme in SCHEME.find_iter(text) {
        if scheme.start() < copied {
            continue;
        }
        let mut end = scheme.end();
        let mut link: String = scheme.as_str().chars().filter(|ch| !gap(*ch)).collect();
        while end < text.len() {
            let rest = &text[end..];
            let token = rest.trim_start_matches(gap);
            if token.len() == rest.len() {
                break;
            }
            let token_end = token.find(gap).unwrap_or(token.len());
            let piece = &token[..token_end];
            if piece.is_empty() {
                break;
            }
            // Some typefaces keep short letter groups, such as `.Th.`,
            // inside the otherwise character-spaced identifier.
            let between_delimiters = link.ends_with(['.', '/', '-', '_'])
                && token[token_end..]
                    .trim_start_matches(gap)
                    .starts_with(['.', '/', '-', '_']);
            if !piece
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ".:/?&=%+#_~-".contains(ch))
                || (piece.len() != 1 && !between_delimiters)
            {
                break;
            }
            link.push_str(piece);
            end += rest.len() - token.len() + piece.len();
        }
        if end == scheme.end()
            || !link
                .split_once("://")
                .is_some_and(|(_, tail)| tail.contains('.'))
        {
            continue;
        }
        let buffer = output.get_or_insert_with(|| String::with_capacity(text.len()));
        buffer.push_str(&text[copied..scheme.start()]);
        buffer.push_str(&link);
        copied = end;
    }
    output.map(|mut buffer| {
        buffer.push_str(&text[copied..]);
        buffer
    })
}
