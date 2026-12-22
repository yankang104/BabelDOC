use super::ordinary::{
    InputPlaceholder, MarkerRanges, OutputError, TranslateInput, unchanged_output,
};
use std::ops::Range;

pub const MARKER_BUDGET: usize = 40;

#[derive(Debug)]
pub struct SourceRange {
    pub fragment: usize,
    pub range: Range<usize>,
    pub markers: Range<usize>,
}

impl SourceRange {
    pub fn covers_paragraph(&self, input: &TranslateInput) -> bool {
        self.range == (0..input.text.len())
    }
}

#[derive(Debug)]
pub struct PassageItem {
    pub input: TranslateInput,
    pub sources: Vec<SourceRange>,
}

pub struct AcceptedItem {
    pub text: String,
    pub markers: MarkerRanges,
    pub pieces: Vec<Range<usize>>,
}

pub fn foreign_marker<'items>(
    items: &'items [PassageItem],
    id: usize,
    reply: &str,
) -> Option<(&'items PassageItem, usize)> {
    let submitted = &items[id].input.text;
    items
        .iter()
        .enumerate()
        .filter(|(other, _)| *other != id)
        .find_map(|(_, item)| {
            item.input
                .placeholders
                .iter()
                .position(|marker| {
                    reply.contains(marker.opening()) && !submitted.contains(marker.opening())
                })
                .map(|index| (item, index))
        })
}

#[derive(Debug, PartialEq)]
pub enum Reassembly {
    Unassigned,
    Original,
    Translated {
        first_id: usize,
        text: String,
        partial: bool,
    },
}

pub fn reassemble_fragment<'source>(
    fragment: usize,
    items: &[PassageItem],
    accepted: &[Option<AcceptedItem>],
    source_text: impl Fn() -> &'source str,
) -> Reassembly {
    let mut text = String::new();
    let mut first_id = None;
    let mut translated = false;
    let mut partial = false;
    for (id, item) in items.iter().enumerate() {
        let Some(owner) = item
            .sources
            .iter()
            .position(|source| source.fragment == fragment)
        else {
            continue;
        };
        first_id.get_or_insert(id);
        let piece = if let Some(reply) = &accepted[id] {
            translated = true;
            &reply.text[reply.pieces[owner].clone()]
        } else {
            partial = true;
            &source_text()[item.sources[owner].range.clone()]
        };
        let piece = piece.trim();
        let punctuation = ['。', '！', '？', '；', '，', '、'];
        if !text.is_empty() && !text.ends_with(punctuation) && !piece.starts_with(punctuation) {
            text.push(' ');
        }
        text.push_str(piece);
    }
    match first_id {
        None => Reassembly::Unassigned,
        Some(_) if !translated => Reassembly::Original,
        Some(first_id) => Reassembly::Translated {
            first_id,
            text,
            partial,
        },
    }
}

pub fn has_translated_content(marker: &InputPlaceholder, marked_text: &str) -> bool {
    let InputPlaceholder::Rich(style) = marker else {
        return false;
    };
    let content = &marked_text[style.left.len()..marked_text.len() - style.right.len()];
    !content.trim().is_empty() && !style.matches_source(content)
}

#[derive(Clone, Copy)]
pub enum TextScope {
    RequestItem,
    PhysicalParagraph,
}

pub fn passage_text_issue(
    input: &TranslateInput,
    text: &str,
    markers: &MarkerRanges,
    scope: TextScope,
) -> Option<OutputError> {
    if let Some(issue) = unchanged_output(&input.text, text) {
        return Some(issue);
    }
    let has_text = |value: &str| match scope {
        TextScope::RequestItem => value.chars().any(char::is_alphanumeric),
        TextScope::PhysicalParagraph => !value.trim().is_empty(),
    };
    let mut cursor = 0;
    for (range, index) in markers {
        if has_text(&text[cursor..range.start])
            || has_translated_content(&input.placeholders[*index], &text[range.clone()])
        {
            return None;
        }
        cursor = range.end;
    }
    if has_text(&text[cursor..]) {
        return None;
    }
    let needs_text = matches!(scope, TextScope::PhysicalParagraph)
        || input
            .unmarked_text(&input.text)
            .chars()
            .any(char::is_alphabetic);
    needs_text.then_some(OutputError::NoTranslatedText)
}

impl PassageItem {
    pub fn owner(&self, marker: usize) -> usize {
        self.sources
            .partition_point(|part| part.markers.end <= marker)
    }

    pub fn source_input(&self, owner: usize, input: &TranslateInput) -> TranslateInput {
        let source = &self.sources[owner];
        TranslateInput {
            text: input.text[source.range.clone()].to_owned(),
            placeholders: self.input.placeholders[source.markers.clone()].to_vec(),
            original_tokens: input.original_tokens.clone(),
        }
    }
}

fn period_ends_sentence(before: &str, after: &str) -> bool {
    if after
        .trim_start_matches('.')
        .starts_with([',', ';', '，', '；'])
    {
        return false;
    }
    if after
        .starts_with(|character: char| character.is_ascii_lowercase() || character.is_ascii_digit())
    {
        return false;
    }
    let word = before
        .rsplit(|character: char| !character.is_alphabetic() && character != '.')
        .next()
        .unwrap();
    if word.len() == 1 && word.starts_with(|character: char| character.is_ascii_uppercase()) {
        return false;
    }
    !matches!(
        word.to_ascii_lowercase().as_str(),
        "fig"
            | "figs"
            | "eq"
            | "eqs"
            | "eqn"
            | "eqns"
            | "ref"
            | "refs"
            | "sec"
            | "secs"
            | "vol"
            | "no"
            | "pp"
            | "dr"
            | "prof"
            | "mr"
            | "mrs"
            | "ms"
            | "al"
            | "e.g"
            | "i.e"
            | "vs"
            | "cf"
    )
}

fn sentence_ranges(input: &TranslateInput) -> Vec<Range<usize>> {
    let text = &input.text;
    let mut cursor = 0;
    let mut start = 0;
    let mut ranges = Vec::new();
    for marker in input.placeholders.iter().map(Some).chain([None]) {
        let end = match marker {
            Some(marker) => {
                cursor
                    + text[cursor..]
                        .find(marker.opening())
                        .expect("input marker in source order")
            }
            None => text.len(),
        };
        for (offset, stop) in text[cursor..end].match_indices(['.', '!', '?', '。', '！', '？'])
        {
            let position = cursor + offset;
            let tail = &text[position + stop.len()..];
            if position < start || (stop == "." && !period_ends_sentence(&text[..position], tail)) {
                continue;
            }
            let next = tail
                .trim_start_matches([
                    '.', '!', '?', '。', '！', '？', '”', '’', '"', '\'', ')', '）', '」', '』',
                ])
                .trim_start();
            if !next.is_empty() {
                let boundary = text.len() - next.len();
                ranges.push(start..boundary);
                start = boundary;
            }
        }
        if let Some(marker) = marker {
            cursor = end + marker.opening().len();
            if let InputPlaceholder::Rich(style) = marker {
                cursor += style
                    .content_after_opening(&text[cursor..])
                    .expect("paired input style")
                    .len()
                    + style.right.len();
            }
        }
    }
    ranges.push(start..text.len());
    ranges
}

fn append_source(text: &mut String, source: &str) {
    let source = source.trim();
    if text.ends_with('\u{ad}') {
        text.pop();
    } else if !text.is_empty()
        && !text.ends_with(['-', '‐', '‑'])
        && !source.starts_with([',', '.', ';', '，', '。', '；'])
    {
        text.push(' ');
    }
    text.push_str(source);
}

fn empty_item() -> PassageItem {
    PassageItem {
        input: TranslateInput {
            text: String::new(),
            placeholders: Vec::new(),
            original_tokens: Vec::new(),
        },
        sources: Vec::new(),
    }
}

pub fn plan_passage(inputs: &[&TranslateInput]) -> Vec<PassageItem> {
    let mut items: Vec<PassageItem> = Vec::new();
    for (fragment, input) in inputs.iter().enumerate() {
        let sentences = sentence_ranges(input);
        let mut markers = input.placeholders.iter().peekable();
        for (index, range) in sentences.iter().enumerate() {
            let source = &input.text[range.clone()];
            let mut protected = Vec::new();
            while let Some(marker) = markers.next_if(|marker| source.contains(marker.opening())) {
                protected.push(marker.clone());
            }
            let continuation = fragment > 0 && index == 0;
            let continues = fragment + 1 < inputs.len() && index + 1 == sentences.len();
            let can_extend = !continues
                && items.last().is_some_and(|previous| {
                    previous.sources.len() == 1
                        && previous.sources[0].fragment == fragment
                        && previous.input.placeholders.len() + protected.len() <= MARKER_BUDGET
                });
            if !continuation && !can_extend {
                items.push(empty_item());
            }
            let item = items.last_mut().unwrap();
            let marker_start = item.input.placeholders.len();
            item.input.placeholders.extend(protected);
            let marker_end = item.input.placeholders.len();
            if can_extend {
                let part = &mut item.sources[0];
                part.range.end = range.end;
                part.markers.end = marker_end;
                item.input.text = input.text[part.range.clone()].trim().to_owned();
            } else {
                append_source(&mut item.input.text, source);
                item.sources.push(SourceRange {
                    fragment,
                    range: range.clone(),
                    markers: marker_start..marker_end,
                });
            }
        }
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translation::ordinary::{RichInput, measurement_placeholder};

    fn plain(text: &str) -> TranslateInput {
        TranslateInput {
            text: text.into(),
            placeholders: Vec::new(),
            original_tokens: Vec::new(),
        }
    }

    fn accepted_pieces(pieces: &[&str]) -> Option<AcceptedItem> {
        let mut text = String::new();
        let mut ranges = Vec::new();
        for piece in pieces {
            let start = text.len();
            text.push_str(piece);
            ranges.push(start..text.len());
        }
        Some(AcceptedItem {
            text,
            markers: Vec::new(),
            pieces: ranges,
        })
    }

    #[test]
    fn reassembly_preserves_each_fragments_translation_and_punctuation() {
        let left = plain("First. Continue");
        let right = plain("here. Last.");
        let items = plan_passage(&[&left, &right]);
        let replies = [
            accepted_pieces(&[" 开头。 "]),
            accepted_pieces(&["继续", "下文"]),
            accepted_pieces(&["，结束。"]),
        ];
        assert_eq!(
            reassemble_fragment(0, &items, &replies, || &left.text),
            Reassembly::Translated {
                first_id: 0,
                text: "开头。继续".into(),
                partial: false
            }
        );
        assert_eq!(
            reassemble_fragment(1, &items, &replies, || &right.text),
            Reassembly::Translated {
                first_id: 1,
                text: "下文，结束。".into(),
                partial: false
            }
        );
    }

    #[test]
    fn foreign_marker_locates_the_source_item_and_respects_literals() {
        let marker = measurement_placeholder("", 43, 0, "3 nm").unwrap();
        let mut left = plain("Measure {43:3 nm}. Continue");
        left.placeholders.push(InputPlaceholder::Formula(marker));
        let right = plain("here. Enter {43:3 nm} as literal text.");
        let items = plan_passage(&[&left, &right]);
        let (owner, index) = foreign_marker(&items, 1, "继续 {43:3 nm}").unwrap();
        assert_eq!(owner.input.placeholders[index].marker_id(), 43);
        assert_eq!(owner.sources[0].fragment, 0);
        assert!(foreign_marker(&items, 2, "输入 {43:3 nm} 文本。").is_none());
    }

    #[test]
    fn reassembly_restores_only_the_failed_source_range() {
        let left = plain("First. Continue");
        let right = plain("here. Last.");
        let items = plan_passage(&[&left, &right]);
        let replies = [
            accepted_pieces(&["Début."]),
            None,
            accepted_pieces(&["Fin."]),
        ];
        assert_eq!(
            reassemble_fragment(0, &items, &replies, || &left.text),
            Reassembly::Translated {
                first_id: 0,
                text: "Début. Continue".into(),
                partial: true
            }
        );
        assert_eq!(
            reassemble_fragment(1, &items, &replies, || &right.text),
            Reassembly::Translated {
                first_id: 1,
                text: "here. Fin.".into(),
                partial: true
            }
        );
    }

    #[test]
    fn reassembly_distinguishes_failed_and_unassigned_fragments() {
        let source = plain("No translation.");
        let items = plan_passage(&[&source]);
        assert_eq!(
            reassemble_fragment(0, &items, &[None], || &source.text),
            Reassembly::Original
        );
        assert_eq!(
            reassemble_fragment(1, &items, &[None], || unreachable!()),
            Reassembly::Unassigned
        );
    }

    #[test]
    fn projects_only_the_sentence_which_continues_on_the_next_page() {
        let left = plain("Results are stable. In Fig. 3 we measure 0.95 mm and");
        let right = plain("compare the sensors.The second result is final.");
        let items = plan_passage(&[&left, &right]);
        assert_eq!(
            items
                .iter()
                .map(|item| item.input.text.as_str())
                .collect::<Vec<_>>(),
            [
                "Results are stable.",
                "In Fig. 3 we measure 0.95 mm and compare the sensors.",
                "The second result is final.",
            ]
        );
        assert_eq!(items[1].sources.len(), 2);
        for (index, input) in [&left, &right].iter().enumerate() {
            let rebuilt: String = items
                .iter()
                .flat_map(|item| &item.sources)
                .filter(|part| part.fragment == index)
                .map(|part| &input.text[part.range.clone()])
                .collect();
            assert_eq!(rebuilt, input.text);
        }
    }

    #[test]
    fn a_middle_fragment_can_end_one_sentence_and_start_the_next() {
        let items = plan_passage(&[
            &plain("Simple bench\u{ad}"),
            &plain("marking works. It also"),
            &plain("saves time."),
        ]);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].input.text, "Simple benchmarking works.");
        assert_eq!(items[1].input.text, "It also saves time.");
        assert_eq!(items[1].sources[0].fragment, 1);
    }

    #[test]
    fn physical_boundaries_keep_lexical_hyphens() {
        for (left, right, expected) in [
            ("A few-", "mode fiber.", "A few-mode fiber."),
            (
                "A state-",
                "of-the-art method.",
                "A state-of-the-art method.",
            ),
            ("An X‑", "ray pulse.", "An X‑ray pulse."),
        ] {
            let items = plan_passage(&[&plain(left), &plain(right)]);
            assert_eq!(items[0].input.text, expected);
        }
    }

    #[test]
    fn rich_spans_do_not_define_internal_sentence_boundaries() {
        let mut left = plain("First. <bold>One. Two.</bold> plus");
        left.placeholders.push(InputPlaceholder::Rich(RichInput {
            id: 7,
            composition_index: 1,
            left: "<bold>".into(),
            right: "</bold>".into(),
            left_pattern: String::new(),
            right_pattern: String::new(),
            source_text: "One. Two.".into(),
        }));
        let items = plan_passage(&[&left, &plain("more text. 还有下文。")]);
        assert_eq!(items.len(), 3);
        assert_eq!(
            items[1].input.text,
            "<bold>One. Two.</bold> plus more text."
        );
        assert_eq!(items[1].input.placeholders, left.placeholders);
        assert_eq!(items[2].input.text, "还有下文。");
    }

    #[test]
    fn dots_in_an_enumeration_do_not_end_the_continuation() {
        let items = plan_passage(&[
            &plain("Compare the"),
            &plain("sets x, y, .., z. Results follow."),
        ]);
        assert_eq!(items[0].input.text, "Compare the sets x, y, .., z.");
    }

    #[test]
    fn over_budget_groups_only_break_between_complete_sentences() {
        let mut paragraph = plain("");
        for index in 0..43 {
            let marker = measurement_placeholder("", index, index as usize, "3.2 nm").unwrap();
            paragraph.text.push_str(&format!("Sample {}", marker.token));
            paragraph
                .text
                .push_str(if index == 24 { ". " } else { " " });
            paragraph
                .placeholders
                .push(InputPlaceholder::Formula(marker));
        }
        let items = plan_passage(&[&paragraph]);
        assert_eq!(
            items
                .iter()
                .map(|item| item.input.placeholders.len())
                .collect::<Vec<_>>(),
            [25, 18]
        );
        paragraph.text = paragraph.text.replace("}. ", "} ");
        let items = plan_passage(&[&paragraph]);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].input.placeholders.len(), 43);
    }
}
