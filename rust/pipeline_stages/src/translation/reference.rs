//! Metadata, fragment markers, and link normalization for bibliography entries.

use regex::Regex;
use std::{borrow::Cow, ops::Range, sync::LazyLock};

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

static REFERENCE_NUMBER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:\[\s*\d+\s*\]|\(\s*\d+\s*\)|\d+[.)])\s*").unwrap());

fn author_prefix(entry: &str) -> Option<&str> {
    static AUTHORS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
        let name = r"\p{Lu}[\p{L}\p{M}’'–-]+";
        let surname = format!(r"(?:\p{{Ll}}+[ ’'])*{name}");
        let initials = r"(?:\p{Lu}\.(?:-\p{Lu}\.)?\s*)+";
        let inverted = format!(r"{surname},\s*{initials}");
        let first = format!(r"{initials}{surname}");
        let compact = format!(r"{surname}\s+[A-Z]{{1,5}}");
        let full = format!(r"(?:{name}\s+|\p{{Lu}}\.?\s+)+{name}");
        let join = r"(?:\s*[,;]\s*(?:(?:&|and)\s+)?|\s+(?:and|&)\s+)";
        let more = r"(?:,?\s*et\s+al)?";
        [
            format!(r"^{inverted}(?:{join}{inverted})*(?:,?\s*et\s+al\.)?"),
            format!(r"^{first}(?:{join}{first})*{more}[.,]"),
            // Parse full names first. In “Diederik P. Kingma and Jimmy Ba.”
            // the first period is a middle initial, not the author boundary.
            format!(r"^{full}(?:{join}{full})+{more}[.,]"),
            format!(r"^{compact}(?:{join}{compact})+{more}\."),
            format!(r"^{compact},?\s*et\s+al\.|^{surname}\s+[A-Z]{{2,5}}\."),
        ].iter().map(|pattern| Regex::new(pattern).unwrap()).collect()
    });
    AUTHORS.iter().find_map(|pattern| pattern.find(entry).map(|m| m.as_str()))
}

/// Return just the title's UTF-8 byte range in one natural-text citation.
/// Source punctuation, authors and publication fields stay with their glyphs.
pub fn reference_title_range(text: &str) -> Option<Range<usize>> {
    static ANOTHER_ENTRY: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\s\[\s*\d+\s*\]\s*\p{Lu}|(?:\.|\[CrossRef\]|\[PubMed\])\s+\d+[.)]\s+\p{Lu}").unwrap()
    });
    static YEAR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\((?:18|19|20)\d{2}[a-z]?\)\.\s*").unwrap());
    static SENTENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.!?]\s+").unwrap());
    static AUTHOR_FRAGMENT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b\p{Lu}\.\s|\bet al\b|^\s*(?:;|&|and\s)").unwrap()
    });
    static COMMA_VENUE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^(?:in[:\s]|[^,]*\d|[^,]+,\s*(?:\(?\d|vol\.|no\.|pp?\.))").unwrap()
    });
    static DATED_CONFERENCE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^(?:19|20)\d{2}\s+(?:\d{1,3}(?:st|nd|rd|th)\s+)?(?:[\p{L}-]+\s+){0,5}(?:conference|symposium|workshop|congress)\b").unwrap()
    });
    static METADATA: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)https?://|www\.|\b(?:doi\s*:|10\.\d{4,9}/|vol\.|pp?\.|no\.|isbn\b)").unwrap()
    });
    let number = REFERENCE_NUMBER.find(text);
    let entry = number.map_or_else(|| text.trim_start(), |m| &text[m.end()..]);
    if ANOTHER_ENTRY.is_match(entry) {
        return None;
    }
    let mut quotes = entry.match_indices(['“', '”', '"']);
    let (start, end) = if let Some((opening, left)) = quotes.next() {
        let (closing, right) = quotes.next()?;
        let prefix = entry[..opening].trim_end();
        if !matches!((left, right), ("“", "”") | ("\"", "\"")) || quotes.next().is_some()
            || !prefix.ends_with([',', '.', ':', '，']) || !prefix.chars().any(char::is_alphabetic)
            || (number.is_none() && author_prefix(prefix).is_none())
        {
            return None;
        }
        (opening + left.len(), closing)
    } else {
        let authors = author_prefix(entry)?;
        let mut rest = entry[authors.len()..].trim_start();
        let comma = authors.trim_end().ends_with(',') || rest.starts_with(',');
        rest = rest.trim_start_matches([':', ',']).trim_start();
        if let Some(year) = YEAR.find(rest) {
            rest = &rest[year.end()..];
        }
        let start = entry.len() - rest.len();
        let boundary = if comma {
            rest.find(',')?
        } else {
            SENTENCE.find(rest)?.start()
        };
        let venue = rest[boundary + 1..].trim_start();
        if !(venue.starts_with(char::is_uppercase) || venue.starts_with("in ")
            || venue.starts_with("in:") || venue.starts_with("arXiv") || DATED_CONFERENCE.is_match(venue))
            || !venue.contains(|ch: char| ch.is_ascii_digit())
            || METADATA.find(venue).is_some_and(|m| m.start() == 0)
            || (comma && !COMMA_VENUE.is_match(venue))
            || AUTHOR_FRAGMENT.is_match(&rest[..boundary])
            || rest[..boundary].split_whitespace().count() < 2
        {
            return None;
        }
        let question = rest[boundary..].starts_with(['?', '!']);
        (start, start + boundary + usize::from(question))
    };
    let title = entry[start..end].trim_start();
    let start = text.len() - entry.len() + end - title.len();
    let title = title.trim_end().trim_end_matches([',', '.', '，', '。']).trim_end();
    if !title.chars().any(char::is_alphabetic) || METADATA.is_match(title) {
        return None;
    }
    Some(start..start + title.len())
}

// Keep the bibliography grammar in calendar order so a numeric month can
// select the same spelling rules as a printed date.
const MONTHS: [&str; 12] = [
    "jan(?:uary)?", "feb(?:ruary)?", "mar(?:ch)?", "apr(?:il)?", "may", "jun(?:e)?",
    "jul(?:y)?", "aug(?:ust)?", "sep(?:t(?:ember)?)?", "oct(?:ober)?", "nov(?:ember)?", "dec(?:ember)?",
];
const DAY: &str = r"(?:0?[1-9]|[12][0-9]|3[01])";

fn day_and_month(day: &str, month: &str) -> String {
    format!(r"(?:{day}\s+{month}\.?|{month}\.?\s+{day},?)\s+")
}

/// Exclude a localized month from the quantity check only when both complete
/// inline tokens belong to that month in the source. Keep the reply intact.
pub(super) fn measurement_date_text<'a>(source: &str, target: &'a str) -> Cow<'a, str> {
    const YEAR_TOKEN: &str = r#"<f id="[1-9][0-9]*">[0-9]{4}</f>"#;
    static DAY_TOKEN: LazyLock<String> = LazyLock::new(|| format!(r#"<f id="[1-9][0-9]*">{DAY}</f>"#));
    static LOCAL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(r"({YEAR_TOKEN})\s*年\s*(0?[1-9]|1[0-2])\s*月\s*({})\s*日", *DAY_TOKEN)).unwrap()
    });
    static ENGLISH: LazyLock<[Regex; 12]> = LazyLock::new(|| MONTHS.map(|month| {
        let fields = day_and_month(&format!("({})", *DAY_TOKEN), &format!(r"(?i:\b{month})"));
        Regex::new(&format!("{fields}({YEAR_TOKEN})")).unwrap()
    }));
    let mut prose = Cow::Borrowed(target);
    if !target.contains('月') { return prose; }
    for date in LOCAL.captures_iter(target) {
        let (_, [year, month, day]) = date.extract();
        let english = &ENGLISH[month.parse::<usize>().unwrap() - 1];
        if english.captures_iter(source).any(|m| m.extract::<2>().1 == [day, year]) {
            // Equal-width spaces preserve byte offsets for subsequent matches.
            prose.to_mut().replace_range(date.get(2).unwrap().range(), &" ".repeat(month.len()));
        }
    }
    prose
}

#[test]
fn numeric_months_follow_their_day_and_year_markers() {
    let day = r#"<f id="1">17</f>"#;
    let year = r#"<f id="2">2023</f>"#;
    let other_day = r#"<f id="3">17</f>"#;
    let other_year = r#"<f id="4">2023</f>"#;
    let source = format!("{day} Sept. {year} and December {other_day}, {other_year}, 9 mm");
    let target = format!("{other_year}年12月{other_day}日和{year} 年 09 月 {day} 日，9 mm，新增 7");
    let checked = measurement_date_text(&source, &target);
    assert_eq!(checked, format!("{other_year}年  月{other_day}日和{year} 年    月 {day} 日，9 mm，新增 7"));
    for unmatched in [
        format!("{year}年12月{day}日"),
        format!("{year}年9月{other_day}日"),
        format!("{other_year}年9月{day}日"),
        format!("{year}年9月"),
        format!("{year}年9月17日"),
        "需 9 个月".into(),
    ] {
        assert_eq!(measurement_date_text(&source, &unmatched), unmatched);
    }
}

/// Source ranges to carry through a bibliography translation verbatim.
pub fn reference_metadata_ranges(text: &str) -> Vec<Range<usize>> {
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
        let month = format!("(?:{})", MONTHS.join("|"));
        let days = format!(r"{DAY}(?:\s*[–—-]\s*{DAY})?");
        let fields = day_and_month(&days, &month);
        let date = format!(r"(?i:\b(?:{fields}|{month}(?:\.\s*|\s+))\d{{4}}[a-z]?\b)");
        let code = r"(?:[A-Z]\d+[-–—][A-Z]|[A-Za-z]\d{4,}|\d{4,}[A-Za-z])";
        let field = format!(
            r"(?:{label}(?:{code}|[A-Za-z]?\d+[A-Za-z]?)|\b{code})(?:\s*[–—-]\s*(?:{code}|\d+))*\b"
        );
        Regex::new(&format!(
            r"{link}|{quantity}|{date}|{field}|(?:\.\d+)+\b|\b\d+(?:\s*[.,–—-]\s*\d+)*\b",
        ))
        .unwrap()
    });
    let start = REFERENCE_NUMBER.find(text).map_or(0, |m| m.end());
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

#[test]
fn spaced_links_are_only_repaired_outside_inline_formulas() {
    let protected = r#"<f id="1570">h t t p s : / / a . b / c &amp; λ</f>"#;
    let plain = "h t t p s : / / a . b / c";
    let source = format!("{plain} {protected} {plain}");
    assert_eq!(join_spaced_reference_links(&source), format!("https://a.b/c {protected} https://a.b/c"));
    let unchanged = protected.to_owned();
    let ptr = unchanged.as_ptr();
    let result = join_spaced_reference_links_owned(unchanged);
    assert_eq!(result, protected);
    assert_eq!(result.as_ptr(), ptr);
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
    let mut formulas = super::paragraph_helpers::INLINE_FORMULA.find_iter(text).peekable();
    for scheme in SCHEME.find_iter(text) {
        if scheme.start() < copied {
            continue;
        }
        // This repair runs after marker serialization. A protected URL must be
        // copied byte-for-byte so the formula can still be found during replay.
        while formulas.peek().is_some_and(|span| span.end() <= scheme.start()) {
            formulas.next();
        }
        if formulas.peek().is_some_and(|span| span.start() <= scheme.start()) {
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
