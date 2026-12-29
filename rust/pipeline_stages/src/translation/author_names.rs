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
    Regex::new(&format!(r"^(?:(?i:and)\s+)?(?P<name>{word}(?:\s+(?:(?:de|del|der|di|da|la|van|von|al|bin)\s+)*{word}){{0,5}})(?:\s+[a-z])?(?:\s*(?:\[\d+\]|[0-9⁰¹²³⁴⁵⁶⁷⁸⁹*∗⁎†‡§✉#]+))*$"))
        .unwrap()
});
static SEPARATOR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[,;，、；&·•]|\s+(?i:and)\s+").unwrap());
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
                if let InputPlaceholder::Formula(mark) = placeholder
                    && (mark.source_chars.trim_end().ends_with([',', ';', '，', '；'])
                        || mark.source_chars.split(',').all(|part| MARK.is_match(part.trim())))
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
    let mut multiword = 0;
    let mut start = 0;
    for (end, next) in SEPARATOR
        .find_iter(view)
        .map(|m| (m.start(), m.end()))
        .chain(std::iter::once((view.len(), view.len())))
    {
        let segment = &view[start..end];
        let mut field = segment.trim();
        let mut offset = start + segment.len() - segment.trim_start().len();
        // A superscript may precede the next author with only a space after it.
        if !names.is_empty() && let Some((marker, rest)) = field.split_once(char::is_whitespace)
            && MARK.is_match(marker)
        {
            offset += field.len() - rest.trim_start().len();
            field = rest.trim_start();
        }
        // The extracted text can lose the space after the final conjunction.
        if !names.is_empty()
            && let Some(after_and) = field.strip_prefix("and").filter(|rest| rest.starts_with(char::is_uppercase))
        {
            field = after_and;
            offset += 3;
        }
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
        if source.split_whitespace().count() >= 2 {
            multiword += 1;
        } else if !source.chars().skip(1).any(char::is_uppercase) {
            return None;
        }
        names.push(Name { source, range });
    }
    // Allow a fused name when at least two other fields independently look
    // like full names. Standalone acronyms and short title-case headings stay prose.
    (!names.is_empty() && (multiword == names.len() || multiword >= 2)).then_some(names)
}

pub(crate) fn biography_name(text: &str) -> Option<Range<usize>> {
    static BIO: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"received (?:the |a |his |her )(?:[BMD]\.|Ph\.|degree|bachelor|master|doctor)|was born in ",
            r"|graduated\s+(?:with|from)\s+",
            r"|,\s*(?:photograph\s+and\s+)?biography\s+(?:(?:is|are|was|were)\s+)?not\s+available\b",
        )).unwrap()
    });
    let prefix = text[..BIO.find(text)?.start()].trim_end();
    let name = PERSON.captures(prefix)?.name("name")?;
    (name.as_str() == prefix && prefix.contains(' ')).then(|| name.range())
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
    page.iter().enumerate().filter(|(_, paragraph)| article_title(paragraph))
        .find_map(|(title_index, title)| detect_after_title(page, title_index, title, &input))
}

fn article_title(paragraph: &ParagraphFacts) -> bool {
    static SECTION_NUMBER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^\s*\d+(?:\.\d+)*[.)]?(?:\s|$)").unwrap()
    });
    (paragraph.title || matches!(paragraph.layout_label.as_deref(), Some("doc_title" | "title_hybrid")))
        && !paragraph.invisible_metadata
        && paragraph.unicode.as_deref().is_some_and(|text| {
            text.split_whitespace().count() >= 2
                && !matches!(text.trim().to_ascii_lowercase().as_str(), "article information" | "graphical abstract")
                && text.chars().any(char::is_alphabetic)
                && !SECTION_NUMBER.is_match(text)
        })
}

pub fn matching_cover_rows(cover: &[ParagraphFacts], title_index: usize, article: &Byline) -> Vec<usize> {
    let names = article.rows.iter().flat_map(|(_, row)| row.iter().map(|name| name.source.as_str()))
        .collect::<Vec<_>>();
    let matches_author = |source: &str| {
        if names.contains(&source) { return true; }
        let Some((initial, surname)) = source.split_once(' ') else { return false };
        let initial = initial.trim_end_matches('.');
        initial.chars().count() == 1 && names.iter().filter(|name| {
            name.starts_with(initial) && name.split_once(' ').is_some_and(|(_, family)| family == surname)
        }).count() == 1
    };
    let mut rows = Vec::new();
    for (index, row) in cover.iter().enumerate().skip(title_index + 1) {
        let Some(raw) = row.unicode.as_deref() else { break };
        let label = row.layout_label.as_deref().unwrap_or_default();
        if row.title || row.invisible_metadata || !(candidate_label(label) || label == "affiliation") { break; }
        let text = raw.trim();
        if biography_name(text).is_some() { break; }
        if AFFILIATION.is_match(text) {
            if let Some(first_word) = names.iter().find_map(|name| {
                text.strip_prefix(name)?.strip_prefix(char::is_whitespace)?.split_whitespace().next()
            }) {
                if first_word.starts_with(char::is_lowercase) && !AFFILIATION.is_match(first_word) { break; }
                rows.push(index);
            }
        } else if parse_row(text, text).is_some_and(|line| line.iter().all(|name| matches_author(&name.source))) {
            rows.push(index);
        } else {
            break;
        }
    }
    rows
}

pub fn reading_byline<'a>(
    page: &[ParagraphFacts],
    input: impl Fn(usize) -> Option<&'a TranslateInput>,
) -> Option<Byline> {
    static ORGANIZATION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^[\d*†‡∗,\s]*(?:\p{Lu}[\p{L}.'’\-]*\s+){0,6}(?i:university|department|faculty|institute|laborator(?:y|ies)|school|college|academy|hospital|corporation|inc|ltd)\b").unwrap()
    });
    static CONTACT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s*(?:correspondence|corresponding author|contributing authors?|e-?mail)\s*[:：]|\S+@\S+\.\S+").unwrap()
    });
    static BODY_START: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s*(?:abstract|keywords?|introduction|summary|background|highlights)\b").unwrap()
    });
    let title_index = page.iter().position(article_title)?;
    let title = &page[title_index];
    let mut group = detect_after_title(page, title_index, title, &input).unwrap_or_else(|| Byline {
        title: title.unicode.clone().unwrap(),
        rows: Vec::new(),
        affiliation: String::new(),
    });
    let mut pending_names = Vec::new();
    let mut in_header = true;
    for (index, paragraph) in page.iter().enumerate().skip(title_index + 1) {
        let label = paragraph.layout_label.as_deref().unwrap_or_default();
        let text = paragraph.unicode.as_deref().unwrap_or_default();
        if paragraph.title || BODY_START.is_match(text) || biography_name(text).is_some()
            || !(candidate_label(label) || matches!(label, "affiliation" | "footnote" | "footnote_hybrid"))
        {
            in_header = false;
            pending_names.clear();
            continue;
        }
        if group.rows.iter().any(|(position, _)| *position == index) {
            continue;
        }
        let organization = ORGANIZATION.is_match(text);
        let contact = CONTACT.is_match(text);
        if matches!(label, "author" | "authors" | "author_info_hybrid" | "affiliation")
            || (in_header && organization && !text.contains(". "))
            || (contact && (organization || label.starts_with("footnote") || in_header))
        {
            group.rows.append(&mut pending_names);
            group.rows.push((index, Vec::new()));
        } else if in_header && parse_row(text, text).is_some() {
            pending_names.push((index, Vec::new()));
        } else {
            in_header = false;
            pending_names.clear();
        }
    }
    (!group.rows.is_empty()).then_some(group)
}

fn detect_after_title<'a>(
    page: &[ParagraphFacts],
    title_index: usize,
    title: &ParagraphFacts,
    input: &impl Fn(usize) -> Option<&'a TranslateInput>,
) -> Option<Byline> {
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
            if prepared.is_some() && (view.as_deref().is_some_and(|visible| parse_row(visible, visible).is_some())
                || parse_row(raw, raw).is_some())
            {
                has_marker = true;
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
    fn repeated_cover_matches_only_confirmed_names_within_the_header() {
        let facts = |lines: &[&str]| lines.iter().enumerate().map(|(i, text)| ParagraphFacts {
            title: i == 0, unicode: Some(text.to_string()), debug_id: Some(i.to_string()),
            layout_label: Some("plain text".into()), ..Default::default()
        }).collect::<Vec<_>>();
        let cover = facts(&["Light in optical fibers", "Qian Wang", "Gerald Farrell Coastal University",
            "W. Yan", "Study Overview", "Qian Wang"]);
        for (authors, expected) in [
            ("Qian Wang, Gerald Farrell, and Wei Yan", vec![1, 2, 3]),
            ("Qian Wang, Gerald Farrell, Wei Yan, and Wen Yan", vec![1, 2]),
            ("Qian Wang, Gerald Farrell, and Ming Yan", vec![1, 2]),
        ] {
            let article = facts(&["Light in optical fibers", authors, "Abstract"]);
            let byline = detect(&article, |_| None).unwrap();
            assert_eq!(matching_cover_rows(&cover, 0, &byline), expected);
        }
        let article = facts(&["Tidal flow modelling", "Nora Bell and Iris Cole", "Abstract"]);
        let byline = detect(&article, |_| None).unwrap();
        for prose in [
            "Iris Cole received a degree from Coastal University.",
            "Iris Cole graduated with an honours degree from Coastal University.",
            "Iris Cole, photograph and biography not available at the time of publication.",
            "Iris Cole led a field study at Coastal University.",
        ] {
            let cover = facts(&["Tidal flow modelling", "Nora Bell Coastal University", prose, "Iris Cole"]);
            assert_eq!(matching_cover_rows(&cover, 0, &byline), [1], "{prose}");
        }
    }

    #[test]
    fn reading_scope_keeps_multicolumn_contacts_local_and_preserves_article_content() {
        let page = [
            "2D and 3D Reconstruction of Tidal Flow",
            "Anne James∗",
            "Coastal University anne@example.org",
            "Marc Johnson Marine Systems, Inc. marc@example.org",
            "Sarah Cole Institute of Information Engineering sarah@example.org",
            "Abstract",
            "A university team examined water flow.",
            "John Wells received a degree from Coastal University.",
            "Marine Laboratory, Coastal University. Correspondence to lab@example.org",
        ].into_iter().enumerate().map(|(index, text)| ParagraphFacts {
            debug_id: Some(index.to_string()),
            unicode: Some(text.to_owned()),
            layout_label: Some("plain text".into()),
            title: matches!(index, 0 | 5),
            ..Default::default()
        }).collect::<Vec<_>>();
        let byline = reading_byline(&page, |_| None).unwrap();
        assert_eq!(byline.rows.iter().map(|row| row.0).collect::<Vec<_>>(), [1, 2, 3, 4, 8]);
        let batches = crate::translation::llm_only::plan_batches(&[page], 1);
        let submitted = batches.iter().flat_map(|batch| batch.paragraphs.iter().map(|id| id.index));
        assert_eq!(submitted.collect::<Vec<_>>(), [0, 5, 6, 7]);
    }

    #[test]
    fn detects_extracted_bylines_with_lost_spaces_and_publisher_separators() {
        for (text, expected) in [
            ("Mochitha Vijayan , S. S. Sridhar, and DhinakaranVijayalakshmi", 3),
            ("S. Sridevi , T. Kanimozhi , N. Ayyanar , Sunny Chugh , M. Valliammai , andJ. Mohanr", 6),
            ("Xiaozheng Jiang1 · Zhengrong Tong1 · Wang Hao1 · Weihua Zhang1", 4),
            ("ZHIQINHE,1,3 JIANGBING DU,1,*, XINYI CHEN, WEIHONG SHEN, AND ZUYUAN HE", 5),
        ] {
            let page = ["A realistic article title", text, "Abstract: study details"]
                .into_iter().enumerate().map(|(index, text)| ParagraphFacts {
                    title: index == 0,
                    debug_id: Some(index.to_string()),
                    unicode: Some(text.to_owned()),
                    layout_label: Some("plain text".into()),
                    ..Default::default()
                }).collect::<Vec<_>>();
            let group = detect(&page, |_| None).unwrap_or_else(|| panic!("{text}"));
            assert_eq!(group.rows[0].1.len(), expected, "{text}");
        }
    }

    #[test]
    fn affiliation_numbers_separate_names_without_becoming_part_of_the_names() {
        use super::super::ordinary::inline_placeholder;
        let row = TranslateInput {
            text: r#"Nora Bell<f id="1">1</f> Iris Cole<f id="2">2</f> Jean Reed<f id="3">1</f> Alex Wu<f id="4">3</f>"#.into(),
            placeholders: ["1", "2", "1", "3"].into_iter().enumerate().map(|(index, value)| {
                InputPlaceholder::Formula(inline_placeholder("", index as i64 + 1, index, value, value))
            }).collect(),
            original_tokens: Vec::new(),
        };
        let names = parse_row(&row.text, &masked(&row)).unwrap();
        assert_eq!(names.iter().map(|name| name.source.as_str()).collect::<Vec<_>>(),
                   ["Nora Bell", "Iris Cole", "Jean Reed", "Alex Wu"]);
        let targets = ["贝尔", "科尔", "里德", "吴"].map(str::to_owned);
        assert_eq!(reconstruct(&row.text, &names, &targets, &HashSet::new()).unwrap().text,
                   r#"贝尔<f id="1">1</f> 科尔<f id="2">2</f> 里德<f id="3">1</f> 吴<f id="4">3</f>"#);
    }

    #[test]
    fn leaves_author_biographies_available_for_prose_translation() {
        assert_eq!(biography_name("J. Mohanrajreceived the B.Tech. degree"), Some(0..11));
        assert_eq!(biography_name("Sunny Chugh was born in India"), Some(0..11));
        assert_eq!(biography_name("The receiver received the signal"), None);
        let graduation = "Inés Cruz graduated with an honours degree from Coastal University.";
        let unavailable = "Alex Reed, photograph and biography not available at the time of publication.";
        assert_eq!(biography_name(graduation), Some(0.."Inés Cruz".len()));
        assert_eq!(biography_name(unavailable), Some(0.."Alex Reed".len()));
        assert_eq!(biography_name("Alex Reedgraduated from Coastal University."), Some(0..9));
        assert_eq!(biography_name("The students graduated with an honours degree."), None);
        assert_eq!(biography_name("Alex Reed, photograph and biography are included below."), None);
        let page = ["A realistic article title", "S. Sridevi, and J. Mohanraj",
            "S. Sridevi received a degree from Anna University, India.", graduation, unavailable]
            .into_iter().enumerate().map(|(index, text)| ParagraphFacts {
                title: index == 0,
                debug_id: Some(index.to_string()),
                unicode: Some(text.to_owned()),
                layout_label: Some("plain text".into()),
                ..Default::default()
            }).collect::<Vec<_>>();
        let group = detect(&page, |_| None).unwrap();
        assert_eq!(group.rows.len(), 1);
        assert_eq!(group.rows[0].0, 1);
        let batches = crate::translation::llm_only::plan_batches(&[page], 1);
        let submitted = batches.iter().flat_map(|batch| batch.paragraphs.iter().map(|id| id.index));
        assert_eq!(submitted.collect::<Vec<_>>(), [0, 2, 3, 4]);
    }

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
