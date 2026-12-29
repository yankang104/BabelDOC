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

#[cfg(test)]
mod tests {
    use super::*;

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
}
