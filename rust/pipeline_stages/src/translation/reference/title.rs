use crate::translation::ordinary::{InputPlaceholder, MarkerRanges, TranslateInput, quantity_pattern};
use std::{collections::HashMap, sync::LazyLock};

static GLOSSES: LazyLock<HashMap<&str, &str>> = LazyLock::new(|| {
    include_str!("en_zh.tsv").lines().map(|line| line.split_once('\t').unwrap()).collect()
});

fn glosses(word: &str) -> Option<&'static str> {
    let lookup = |word: &str| GLOSSES.get(word).copied();
    lookup(word)
        .or_else(|| lookup(word.strip_suffix('s')?))
        .or_else(|| lookup(&format!("{}y", word.strip_suffix("ies")?)))
        .or_else(|| lookup(word.strip_suffix("es")?))
        .or_else(|| {
            let stem = word.strip_suffix("ing").or_else(|| word.strip_suffix("ed"))?;
            lookup(stem).or_else(|| lookup(&format!("{stem}e")))
        })
}

#[derive(Clone)]
struct Terms(Vec<&'static str>);

impl Terms {
    fn from_title(source: &str) -> Self {
        let mut terms: Vec<_> = source.to_ascii_lowercase().split(|c: char| !c.is_ascii_alphabetic())
            .filter(|word| word.len() >= 3).filter_map(glosses).collect();
        terms.sort_unstable();
        terms.dedup();
        Self(terms)
    }

    fn matches(&self, text: &str) -> usize {
        self.0.iter().filter(|entry| entry.split_whitespace().any(|word| text.contains(word))).count()
    }
}

pub struct Conflict {
    own: Terms,
    foreign: Terms,
}

impl Conflict {
    pub fn still_misplaced(&self, revised: &str) -> bool {
        self.own.matches(revised) == 0 && self.foreign.matches(revised) > 0
    }
}

pub fn misplaced(entries: impl Iterator<Item = (usize, String, String)>) -> HashMap<usize, Conflict> {
    let unmatched: Vec<_> = entries.filter_map(|(pos, source, output)| {
        let terms = Terms::from_title(&source);
        (!terms.0.is_empty() && terms.matches(&output) == 0).then_some((pos, terms, output))
    }).collect();
    let mut conflicts = HashMap::new();
    for (index, (left, a, first)) in unmatched.iter().enumerate() {
        for (right, b, second) in &unmatched[index + 1..] {
            let from_a = a.matches(second);
            let from_b = b.matches(first);
            if from_a > 0 && from_b > 0 && from_a + from_b >= 3 {
                conflicts.insert(*left, Conflict { own: a.clone(), foreign: b.clone() });
                conflicts.insert(*right, Conflict { own: b.clone(), foreign: a.clone() });
            }
        }
    }
    conflicts
}

fn label(marker: &InputPlaceholder) -> bool {
    let InputPlaceholder::Formula(value) = marker else { return false };
    let text = value.source_chars.trim();
    !value.is_list_marker && value.has_readable_value() && text.chars().all(char::is_alphanumeric)
        && !quantity_pattern().find(text).is_some_and(|m| m.as_str() == text)
}

fn object_match(source: &str, target: &str) -> bool {
    source.split_whitespace().next_back().and_then(glosses)
        .is_some_and(|entry| entry.split_whitespace().any(|word| target.trim_start_matches('的').starts_with(word)))
}

fn action_match(verb: &str, phrase: &str) -> bool {
    let Some(word) = verb.split_whitespace().next_back() else { return false };
    let stem = word.strip_suffix("ing").unwrap_or(word);
    [glosses(word), GLOSSES.get(format!("{stem}ed").as_str()).copied(),
        GLOSSES.get(format!("{stem}ion").as_str()).copied()].into_iter().flatten()
        .any(|entry| entry.split_whitespace().any(|word| phrase.ends_with(word)))
}

pub fn preserves_roles(input: &TranslateInput, output: &str, markers: &MarkerRanges) -> bool {
    let ordered = markers.iter().enumerate().all(|(index, (_, source))| index == *source);
    if markers.len() != 2 || !input.placeholders.iter().all(label) { return ordered; }
    let source = input.prose_with_boundaries(&input.text).to_ascii_lowercase();
    let mut fields = source.split('\u{fffc}').map(str::trim);
    let verb = fields.next().unwrap();
    let (Some(middle), Some(last)) = (fields.next(), fields.next()) else { return ordered };
    let prefix = output[..markers[0].0.start].trim();
    let first = output[markers[0].0.end..markers[1].0.start].trim();
    let second = output[markers[1].0.end..].trim();
    if matches!(verb, "comparing" | "comparison of" | "compare") && matches!(middle, "and" | "versus" | "vs.") {
        return ordered || matches!(prefix, "对比" | "比较" | "对照") && matches!(first, "和" | "与" | "及" | "、")
            && object_match(last, second);
    }
    let Some(result) = middle.strip_suffix("using") else { return ordered };
    if !result.is_empty() && !result.ends_with(char::is_whitespace) { return ordered; }
    if matches!(prefix, "用" | "使用" | "利用" | "采用" | "借助" | "通过" | "运用") {
        return !ordered && object_match(last, first) && object_match(result, second) && action_match(verb, first);
    }
    ordered && !(object_match(last, first) && object_match(result, second)
        && !object_match(result, first) && !object_match(last, second))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translation::ordinary::inline_placeholder;

    #[test]
    fn reciprocal_title_evidence_survives_a_rephrased_retry() {
        let conflicts = misplaced([
            (7, "Forest growth".into(), "冬季天气".into()),
            (2, "Winter weather".into(), "森林生长".into()),
            (9, "Radio signals".into(), "无线电信号".into()),
        ].into_iter());
        assert_eq!(conflicts.len(), 2);
        assert!(conflicts[&7].still_misplaced("冬季的天气变化"));
        assert!(!conflicts[&7].still_misplaced("林区的生长情况"));
        assert!(conflicts[&2].still_misplaced("森林的生长"));
    }

    #[test]
    fn absent_terms_or_shared_words_alone_do_not_imply_a_swap() {
        for (left, right) in [("冬季天气", "气候概况"), ("森林生长", "冬季森林"), ("林木增势", "寒季气候")] {
            assert!(misplaced([(0, "Forest growth".into(), left.into()),
                (1, "Winter forest weather".into(), right.into())].into_iter()).is_empty());
        }
    }

    #[test]
    fn exchanging_labels_requires_shared_objects_or_an_explicit_instrument() {
        for (a, b, verb, middle, noun, output, accepted) in [
            ("R5", "T9", "Comparing", "and", "sensors", "比较@与@传感器", true),
            ("R5", "T9", "Comparing", "and", "sensors", "比较@与@温度", false),
            ("R5", "T9", "Comparing", "and", "sensors", "@高于@传感器", false),
            ("R5", "T9", "Estimating", "temperature using", "sensors", "用@传感器测量@温度", false),
            ("R5", "T9", "Estimating", "temperature using", "sensors", "用@传感器估计@温度", true),
            ("24ms", "8ms", "Comparing", "and", "sensors", "比较@与@传感器", false),
        ] {
            let first = inline_placeholder("", 21, 0, a, a);
            let second = inline_placeholder("", 15, 1, b, b);
            let text = format!("{verb} {} {middle} {} {noun}", first.token, second.token);
            let reply = output.replacen('@', &second.token, 1).replacen('@', &first.token, 1);
            let input = TranslateInput { text, placeholders: vec![InputPlaceholder::Formula(first),
                InputPlaceholder::Formula(second)], original_tokens: vec![] };
            let (_, markers) = crate::translation::ordinary::checked_output(&input, &reply, true).unwrap();
            assert_eq!(preserves_roles(&input, &reply, &markers), accepted, "{reply}");
        }
    }
}
