//! Resolve visible cross-references before translation, independently of PDF geometry.
use babeldoc_ir::{ParagraphLayoutRole, ParagraphOrigin};
use regex::Regex;
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::LazyLock,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Label {
    Figure(u32),
    Table(u32),
    Equation(String),
    Citation(u32),
}

struct EquationReference {
    phrase: Range<usize>,
    number: Range<usize>,
    label: String,
    is_target: bool,
}

static EQUATION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(\beq(?:n|uation)?s?\.?\s*|(?:公式|式)\s*)?([(（]\s*([0-9]{1,3}(?:\.[0-9]{1,3})*[a-z]?)\s*[)）])").unwrap()
});

pub(crate) fn parenthesized_labels(text: &str) -> impl Iterator<Item = Range<usize>> + '_ {
    EQUATION.captures_iter(text).map(|captures| captures.get(2).unwrap().range())
}

fn equation_references(text: &str, preceding_line: Option<&str>) -> Vec<EquationReference> {
    static CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:\b(?:see|in|from|using|by|eq(?:n|uation)?s?\.?)|公式|式|见|由)\s*$").unwrap()
    });
    static SEPARATOR: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s*(?:,|,?\s*(?:and|or)|to|[–—-]|、|和|至)\s*$").unwrap()
    });
    let mut references = Vec::new();
    let mut last_mention = None;
    for captures in EQUATION.captures_iter(text) {
        let phrase = captures.get(0).unwrap();
        let prefix = &text[..phrase.start()];
        let mention = captures.get(1).is_some()
            || CONTEXT.is_match(prefix)
            || last_mention.is_some_and(|end| SEPARATOR.is_match(&prefix[end..]))
            || (prefix.trim().is_empty() && preceding_line.is_some_and(|line| CONTEXT.is_match(line)));
        if mention {
            last_mention = Some(phrase.end());
        } else if text.trim() != phrase.as_str() {
            continue;
        }
        references.push(EquationReference {
            phrase: phrase.range(),
            number: captures.get(2).unwrap().range(),
            label: captures[3].to_owned(),
            is_target: !mention,
        });
    }
    references
}

pub fn equation_mentions(text: &str, preceding_line: Option<&str>) -> Vec<Range<usize>> {
    equation_references(text, preceding_line).into_iter()
        .filter_map(|reference| (!reference.is_target).then_some(reference.number))
        .collect()
}

pub(crate) fn reference_boundary(origin: &ParagraphOrigin) -> bool {
    matches!(origin, ParagraphOrigin::DocumentText { layout_role, raw_layout_label, .. }
        if *layout_role == ParagraphLayoutRole::Title
            || crate::shared::layout_helper::is_list_item(Some(raw_layout_label)))
}

pub(crate) fn is_body(origin: &ParagraphOrigin) -> bool {
    matches!(origin, ParagraphOrigin::DocumentText { layout_role, .. }
        if super::llm_only::is_body_role(layout_role))
}

pub fn continues_equation_reference(left: &str, right: &str) -> bool {
    static PREFIX: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:\beq(?:n|uation)?s?\.?|公式|式)\s*$").unwrap()
    });
    let start = right.trim_start();
    PREFIX.is_match(left) && start.starts_with(['(', '（'])
        && equation_mentions(start, Some(left)).first().is_some_and(|number| {
            number.start == 0 && !start[number.end..].trim().is_empty()
        })
}

pub(super) fn is_equation_label(text: &str) -> bool {
    equation_references(text, None).iter().any(|reference| reference.is_target)
}

#[derive(Debug, PartialEq, Eq)]
pub struct CrossReference {
    pub line: usize,
    pub source: Range<usize>,
    pub target_line: usize,
    pub target_start: usize,
}

fn table_number(number: &str) -> Option<u32> {
    if let Ok(n) = number.parse() {
        return Some(n);
    }
    // Restrict to canonical Roman numerals so that words such as 'mix' aren't labels.
    static ROMAN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$").unwrap()
    });
    if number.is_empty() || !ROMAN.is_match(number) {
        return None;
    }
    let (mut total, mut last) = (0, 0);
    for ch in number.bytes().rev() {
        let n = match ch {
            b'I' => 1,
            b'V' => 5,
            b'X' => 10,
            b'L' => 50,
            b'C' => 100,
            b'D' => 500,
            b'M' => 1000,
            _ => return None,
        };
        if n < last {
            total -= n
        } else {
            total += n
        }
        last = n;
    }
    Some(total)
}

/// A label is safe to infer only if there is a unique destination. In
/// particular, different chapters can each have their own Figure 1.
#[derive(Default)]
struct Targets(HashMap<Label, Option<(usize, usize)>>);

impl Targets {
    fn record(&mut self, label: Label, location: (usize, usize)) {
        self.0
            .entry(label)
            .and_modify(|value| {
                if *value != Some(location) {
                    *value = None;
                }
            })
            .or_insert(Some(location));
    }
}

/// Text-only callers have no evidence of line wrapping or label style.
pub fn resolve(lines: &[String]) -> Vec<CrossReference> {
    resolve_with_layout(lines, &HashMap::new(), &HashSet::new())
}

/// A wrapped reference is anchored on the printed number, without covering
/// the unrelated text between the end of one line and the start of the next.
fn wrapped_object(previous: &str, text: &str) -> Option<(Range<usize>, Label)> {
    static PREFIX: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)(?:(\bfig(?:ure)?\.?|图)|\btable|表)\s*$").unwrap());
    static ID: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*([0-9]+|[IVXLCDM]+)").unwrap());
    let prefix = PREFIX.captures(previous)?;
    if previous[..prefix.get(0)?.start()].trim().is_empty() {
        return None;
    }
    let id = ID.captures(text)?.get(1)?;
    let tail = &text[id.end()..];
    if tail.starts_with(|c: char| c.is_ascii_alphanumeric())
        || tail
            .strip_prefix('.')
            .is_some_and(|s| s.starts_with(|c: char| c.is_ascii_digit()))
    {
        return None;
    }
    let label = if prefix.get(1).is_some() {
        Label::Figure(id.as_str().parse().ok()?)
    } else {
        Label::Table(table_number(id.as_str())?)
    };
    Some((id.range(), label))
}

/// Offsets are Unicode scalar indices, matching Python's string and glyph slices.
/// Layout evidence for a larger leading label and adjacent lines is optional.
pub fn resolve_with_layout(
    lines: &[String],
    label_ends: &HashMap<usize, usize>,
    continuations: &HashSet<usize>,
) -> Vec<CrossReference> {
    static HEADING: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?i)^\s*(?:(?:section\s+)?[0-9]+(?:\.[0-9]+)*[.)]?\s+)?",
            r"(?:references(?: and (?:notes|links)| cited)?|bibliography|reference list|",
            r"works cited|literature cited|cited literature|further reading|参考文献)\s*[.:：]?\s*$"
        ))
        .unwrap()
    });
    static AFTER_LIST: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
        r"(?i)^\s*(?:appendix(?:\s+[a-z0-9]+(?:[.: ]+.*)?)?|appendices|supplementary (?:material|information)|",
        r"acknowledge?ments?|author contributions|funding|data availability|附录(?:\s*[a-z0-9]+)?)\s*[:：]?\s*$"
    )).unwrap()
    });
    static ENTRY: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"^\s*(?:\[\s*([0-9]{1,4})\s*\]|\(\s*([0-9]{1,4})\s*\)|([0-9]{1,4})[.)](?:\s|$))",
        )
        .unwrap()
    });
    static OBJECT: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
        r"(?i)(?:\bfig(?:ure)?s?\.?\s*([0-9]+)(?:[a-z]\b|\([a-z]\)|\b)|",
        r"\btables?\.?\s*([0-9]+|(?-i:[IVXLCDM]+))\b|图\s*([0-9]+)|表\s*([0-9]+|(?-i:[IVXLCDM]+)))"
    )).unwrap()
    });
    static OBJECT_LEAD_IN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(?:\b(?:see|in|from|cf\.)|参见|见|如)\s*$").unwrap()
    });
    static CONTINUED: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s*[(:：.（]?\s*(?:cont\.?|continued\.?|续)\s*[)）.]?\s*$").unwrap()
    });
    static CITATION: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\[\s*[0-9]{1,4}(?:\s*[,;–—-]\s*[0-9]{1,4})*\s*\]").unwrap());
    static NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[0-9]+").unwrap());

    let mut targets = Targets::default();
    let mut mentions = Vec::new();
    let mut bibliography = false;
    for (line, text) in lines.iter().enumerate() {
        if HEADING.is_match(text) {
            bibliography = true;
            continue;
        }
        if bibliography && AFTER_LIST.is_match(text) {
            bibliography = false;
            continue;
        }
        let first = text.len() - text.trim_start().len();
        let location = (line, text[..first].chars().count());
        if !bibliography
            && line > 0
            && continuations.contains(&line)
            && let Some((range, label)) = wrapped_object(&lines[line - 1], text)
        {
            mentions.push((line, range, label));
        }
        // A floating caption can occur after the bibliography in PDF stream order.
        for caps in OBJECT.captures_iter(text) {
            let m = caps.get(0).unwrap();
            let label = if let Some(n) = caps.get(1).or_else(|| caps.get(3)) {
                n.as_str().parse().ok().map(Label::Figure)
            } else {
                caps.get(2)
                    .or_else(|| caps.get(4))
                    .and_then(|n| table_number(n.as_str()))
                    .map(Label::Table)
            };
            let Some(label) = label else { continue };
            let tail = &text[m.end()..];
            // A section-qualified number must never fall back to its first component.
            if tail
                .strip_prefix('.')
                .is_some_and(|s| s.starts_with(|c: char| c.is_ascii_digit()))
            {
                continue;
            }
            // A sentence can wrap just before its final reference. Treating
            // "presented in / Fig. 2. In ..." as a caption would also invalidate
            // every other mention of the real caption elsewhere in the paper.
            let wrapped_mention = m.start() == first
                && line > 0
                && continuations.contains(&line)
                && OBJECT_LEAD_IN.is_match(&lines[line - 1]);
            let caption = m.start() == first
                && !m.as_str().ends_with(')')
                && (label_ends.get(&line) == Some(&text[..m.end()].chars().count())
                    || tail.starts_with(['\u{2002}', '\u{2003}', '\t', ':', '：'])
                    || tail.starts_with(".\t")
                    || (!wrapped_mention
                        && (tail.trim().is_empty()
                            || tail
                                .strip_prefix('.')
                                .is_some_and(|s| s.starts_with(char::is_whitespace)))));
            if caption {
                if !CONTINUED.is_match(tail) {
                    targets.record(label, location);
                }
            } else if !bibliography && !(m.start() == first && CONTINUED.is_match(tail)) {
                mentions.push((line, m.range(), label));
            }
        }
        if bibliography {
            if let Some(caps) = ENTRY.captures(text) {
                let n = caps.iter().skip(1).flatten().next().unwrap();
                targets.record(Label::Citation(n.as_str().parse().unwrap()), location);
            }
            continue;
        }
        let preceding = (line > 0 && continuations.contains(&line)).then(|| lines[line - 1].as_str());
        for reference in equation_references(text, preceding) {
            let label = Label::Equation(reference.label);
            if reference.is_target {
                targets.record(label, location);
            } else {
                mentions.push((line, reference.phrase, label));
            }
        }
        for group in CITATION.find_iter(text) {
            let numbers: Vec<_> = NUMBER.find_iter(group.as_str()).collect();
            // A pair such as [0,1] is common interval notation. Matching just
            // the nonzero endpoint to a bibliography entry creates a false link.
            if let [left, right] = numbers.as_slice()
                && group.as_str().contains(',')
                && (left.as_str() == "0" || right.as_str() == "0")
            {
                continue;
            }
            for n in &numbers {
                let range = if numbers.len() == 1 {
                    group.range()
                } else {
                    group.start() + n.start()..group.start() + n.end()
                };
                mentions.push((line, range, Label::Citation(n.as_str().parse().unwrap())));
            }
        }
    }
    mentions
        .into_iter()
        .filter_map(|(line, range, label)| {
            let &(target_line, target_start) = targets.0.get(&label)?.as_ref()?;
            if line == target_line {
                return None;
            }
            let text = &lines[line];
            let start = text[..range.start].chars().count();
            Some(CrossReference {
                line,
                source: start..start + text[range].chars().count(),
                target_line,
                target_start,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_page_numbers_need_an_explicit_equation_prefix() {
        assert!(continues_equation_reference("We use Eqs.", " (3.2a) and (5)."));
        assert!(continues_equation_reference("根据公式", "（7）求解。"));
        assert!(!continues_equation_reference("We use", "(7) trials."));
        assert!(!continues_equation_reference("We calculate using", "(7) trials."));
        assert!(!continues_equation_reference("We use Equation", "(b) defines (7)."));
        assert!(!continues_equation_reference("We use Eq.", "(7a)"));
    }

    #[test]
    fn wrapped_number_and_tight_caption_require_layout_evidence() {
        let lines = [
            "统计结果见表 ",
            "XIV 的结果。",
            "表 XIV潮汐特征",
            "另见表 XIV。",
            "参见表",
            "XIV.3",
            "参见表",
            "XIVth",
            "见 Fig.",
            "5 shows tides.",
            "Fig. 5. Tides",
        ]
        .map(String::from);
        assert!(resolve(&lines).is_empty());
        let links = resolve_with_layout(&lines, &[(2, 5)].into(), &[1, 5, 7, 9].into());
        let ranges: Vec<_> = links
            .iter()
            .map(|l| (l.line, l.source.clone(), l.target_line))
            .collect();
        assert_eq!(ranges, [(1, 0..3, 2), (3, 2..7, 2), (9, 0..1, 10)]);
    }

    #[test]
    fn zero_endpoint_intervals_are_not_partial_citations() {
        let lines = [
            "Normalised to the range [0,1] using its minimum.",
            "The domain is [0, 2] and the point is [1, 0].",
            "See [1,2], [1] and [2–3].",
            "References",
            "[1] A. Example",
            "[2] B. Example",
            "[3] C. Example",
        ]
        .map(String::from);
        let links = resolve(&lines);
        let pairs: Vec<_> = links.iter().map(|l| (l.line, l.target_line)).collect();
        assert_eq!(pairs, [(2, 4), (2, 5), (2, 4), (2, 5), (2, 6)]);
    }

    #[test]
    fn wrapped_sentence_end_does_not_compete_with_a_real_caption() {
        let lines = [
            "The profiles are presented in ",
            "Fig. 2. In these calculations, the overlap was estimated.",
            "Fig. 2. Calculated spectra",
            "The same diameters are shown in Fig. 2. As before, ...",
        ]
        .map(String::from);
        // Without layout evidence either line could be the caption.
        assert!(resolve(&lines).is_empty());
        let links = resolve_with_layout(&lines, &HashMap::new(), &[1].into());
        let mentions: Vec<_> = links
            .iter()
            .map(|link| (link.line, &lines[link.line][link.source.clone()], link.target_line))
            .collect();
        assert_eq!(mentions, [(1, "Fig. 2", 2), (3, "Fig. 2", 2)]);
    }

    #[test]
    fn adjacent_captions_still_require_a_unique_target() {
        let lines = ["Fig. 2. North", "Fig. 2. South", "See Fig. 2."]
            .map(String::from);
        assert!(resolve_with_layout(&lines, &HashMap::new(), &[1].into()).is_empty());
    }

    #[test]
    fn resolves_repeated_mentions_independently_and_skips_captions() {
        let lines = [
            "见 Fig. 1, Fig. 1, Table.V, Eq. (2), [1, 2–4].",
            "Figure 1 (a) presents data.",
            "Figure 1. Cont.",
            "Fig. 1\u{2002} Diagram",
            "TABLE V",
            "(2)",
            "References",
            "1.",
            "2. Next",
            "[4] Paper",
        ]
        .map(String::from);
        let links = resolve(&lines);
        let labels: Vec<_> = links
            .iter()
            .map(|l| {
                (
                    lines[l.line]
                        .chars()
                        .skip(l.source.start)
                        .take(l.source.len())
                        .collect::<String>(),
                    l.target_line,
                )
            })
            .collect();
        assert_eq!(
            labels,
            [
                ("Fig. 1", 3),
                ("Fig. 1", 3),
                ("Table.V", 4),
                ("Eq. (2)", 5),
                ("1", 7),
                ("2", 8),
                ("4", 9),
                ("Figure 1", 3)
            ]
            .map(|(s, i)| (s.to_string(), i))
        );
        assert_ne!(links[0].source, links[1].source);
    }

    #[test]
    fn translated_labels_can_be_relinked_without_english_word_boundaries() {
        let lines = [
            "结果如图2所示，见表 II 和式（7）及[1]。",
            "图 2. 光纤",
            "表 II：参数",
            "(7)",
            "参考文献",
            "[1] 论文",
        ]
        .map(String::from);
        assert_eq!(
            resolve(&lines)
                .iter()
                .map(|l| l.target_line)
                .collect::<Vec<_>>(),
            [1, 2, 3, 5]
        );
    }

    #[test]
    fn skips_unknown_numbers_and_resolves_across_notations() {
        let lines = [
            "See Table 4 and Eq. (12) and [9].",
            "Table IV",
            "(12)",
            "References",
            "[19] Title",
        ]
        .map(String::from);
        assert_eq!(
            resolve(&lines)
                .iter()
                .map(|l| l.target_line)
                .collect::<Vec<_>>(),
            [1, 2]
        );
    }

    #[test]
    fn duplicate_destinations_and_partial_identifiers_are_never_guessed() {
        let lines = [
            "See Fig. 8, Table 9, Eq. (4) and [3].",
            "Fig. 8. North",
            "Fig. 8. South",
            "Table IX",
            "Table 9: Other",
            "(4)",
            "(4)",
            "Works cited",
            "[3] A",
            "[3] B",
            "Appendix B",
            "Fig. 2. Sample",
            "See Fig. 2.4.",
        ]
        .map(String::from);
        assert!(resolve(&lines).is_empty());
    }

    #[test]
    fn ordinary_numbers_and_caption_like_prose_are_not_targets() {
        let lines = [
            "A sample (4), Trial 8(4), (4) items. See Fig. 3 and Table 7.",
            "Figure 3 presents estimates.",
            "表7对应另一区域。",
            "(4)",
            "Fig. 3.",
            "1. A numbered step",
            "No reference list [1].",
        ]
        .map(String::from);
        assert!(resolve(&lines).is_empty());
    }

    #[test]
    fn numbered_headings_lists_and_appendices_are_scoped() {
        let lines = [
            "Equations (3) and (8), see [6].",
            "(3)",
            "(8)",
            "5. Bibliography",
            "(6) Author",
            "Appendix A",
            "6. Another list",
            "See [6].",
        ]
        .map(String::from);
        assert_eq!(
            resolve(&lines)
                .iter()
                .map(|r| r.target_line)
                .collect::<Vec<_>>(),
            [1, 2, 4, 4]
        );
    }
}
