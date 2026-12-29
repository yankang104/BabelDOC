use super::paragraph_helpers::{caption_body, period_ends_sentence};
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
    pub submitted: bool,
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
    let mut has_accepted_item = false;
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
            // An empty slice is an accepted move to another page. Restoring
            // this entire paragraph would repeat the moved source text.
            has_accepted_item = true;
            if reply.pieces[owner].is_empty() {
                continue;
            }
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
        Some(_) if !has_accepted_item => Reassembly::Original,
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

fn sentence_ranges(input: &TranslateInput) -> Vec<Range<usize>> {
    let text = &input.text;
    let visible = visible_text(input);
    let mut visible_start = 0;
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
            let at = visible_start + offset;
            if position < start || (stop == "." && !period_ends_sentence(&visible[..at], &visible[at + 1..])) {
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
        visible_start += end - cursor;
        if let Some(marker) = marker {
            cursor = end + marker.opening().len();
            match marker {
                InputPlaceholder::Rich(style) => {
                    let content = style.content_after_opening(&text[cursor..]).expect("paired input style");
                    visible_start += content.len();
                    cursor += content.len() + style.right.len();
                }
                InputPlaceholder::Formula(_) => visible_start += '\u{fffc}'.len_utf8(),
            }
        }
    }
    ranges.push(start..text.len());
    ranges
}

fn visible_text(input: &TranslateInput) -> String {
    let mut visible = String::with_capacity(input.text.len());
    let mut cursor = 0;
    for marker in input.placeholders.iter().map(Some).chain([None]) {
        let end = match marker {
            Some(marker) => {
                cursor
                    + input.text[cursor..]
                        .find(marker.opening())
                        .expect("input marker in source order")
            }
            None => input.text.len(),
        };
        visible.push_str(&input.text[cursor..end]);
        if let Some(marker) = marker {
            cursor = end + marker.opening().len();
            match marker {
                InputPlaceholder::Rich(style) => {
                    let content = style
                        .content_after_opening(&input.text[cursor..])
                        .expect("paired input style");
                    visible.push_str(content);
                    cursor += content.len() + style.right.len();
                }
                InputPlaceholder::Formula(_) => visible.push('\u{fffc}'),
            }
        }
    }
    visible
}

fn independent_sentence(input: &TranslateInput) -> bool {
    let text = input.unmarked_text(&input.text);
    if super::ordinary::english_prose(&text) {
        return true;
    }
    let body = caption_body(&text).unwrap_or(&text).trim().trim_matches(['“', '”', '‘', '’', '"', '\'']);
    let Some(clause) = body.strip_suffix(['.', '!', '?', '。', '！', '？']) else { return false };
    let Some((subject, predicate)) = clause.split_once(char::is_whitespace) else { return false };
    let predicate = predicate.trim_start();
    !matches!(subject, "A" | "An" | "The")
        && subject.starts_with(|c: char| c.is_ascii_uppercase())
        && subject.bytes().all(|c| c.is_ascii_alphabetic())
        && predicate.len() > 1 && predicate.bytes().all(|c| c.is_ascii_lowercase())
}

fn complete_end(input: &TranslateInput) -> bool {
    let text = visible_text(input);
    let trimmed = text.trim_end();
    if trimmed.ends_with('\u{fffc}')
        && input
            .placeholders
            .last()
            .is_some_and(|marker| matches!(marker, InputPlaceholder::Formula(_)))
    {
        return trimmed
            .trim_end_matches('\u{fffc}')
            .trim_end()
            .ends_with([':', '：']);
    }
    trimmed
        .trim_end_matches(['”', '’', '"', '\'', ')', '）', '」', '』'])
        .trim_end()
        .ends_with(['.', '!', '?', '。', '！', '？'])
}

pub(super) fn append_source(text: &mut String, source: &str) {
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
        submitted: true,
    }
}

pub fn plan_passage(inputs: &[&TranslateInput]) -> Vec<PassageItem> {
    plan_passage_at_selection_edges(inputs, false, false)
}

pub fn plan_passage_at_selection_edges(
    inputs: &[&TranslateInput],
    unselected_page_before: bool,
    unselected_page_after: bool,
) -> Vec<PassageItem> {
    plan_body_passage(inputs, unselected_page_before, unselected_page_after, false)
}

pub fn plan_body_passage(
    inputs: &[&TranslateInput],
    unselected_page_before: bool,
    unselected_page_after: bool,
    separate_sentences: bool,
) -> Vec<PassageItem> {
    let mut items: Vec<PassageItem> = Vec::new();
    for (fragment, input) in inputs.iter().enumerate() {
        let sentences = sentence_ranges(input);
        let mut markers = input.placeholders.iter().peekable();
        for (index, range) in sentences.iter().enumerate() {
            let source = &input.text[range.clone()];
            let source_input = TranslateInput {
                text: source.to_owned(),
                placeholders: input
                    .placeholders
                    .iter()
                    .filter(|marker| source.contains(marker.opening()))
                    .cloned()
                    .collect(),
                original_tokens: input.original_tokens.clone(),
            };
            let submitted = !(fragment == 0
                && index == 0
                && unselected_page_before
                || fragment + 1 == inputs.len()
                    && index + 1 == sentences.len()
                    && unselected_page_after
                    && !complete_end(&source_input));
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
                        && previous.submitted == submitted
                        && previous.input.placeholders.len() + protected.len() <= MARKER_BUDGET
                        && !(separate_sentences && submitted
                            && independent_sentence(&previous.input)
                            && independent_sentence(&source_input))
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
            // Every fragment belongs to the same sentence. A continuation
            // cannot make a missing beginning on an omitted page complete.
            item.submitted &= submitted;
        }
    }
    items
}

pub fn submitted_selected_text(
    input: &TranslateInput,
    unselected_page_before: bool,
    unselected_page_after: bool,
) -> Option<String> {
    submitted_passage_text(&[input], unselected_page_before, unselected_page_after)
}

pub(super) fn submitted_passage_text(
    inputs: &[&TranslateInput],
    unselected_page_before: bool,
    unselected_page_after: bool,
) -> Option<String> {
    let mut submitted = String::new();
    if !unselected_page_before && !unselected_page_after {
        for input in inputs {
            append_source(&mut submitted, &input.text);
        }
        return (!submitted.is_empty()).then_some(submitted);
    }
    for item in plan_passage_at_selection_edges(
        inputs,
        unselected_page_before,
        unselected_page_after,
    ) {
        if !item.submitted {
            continue;
        }
        append_source(&mut submitted, &item.input.text);
    }
    (!submitted.is_empty()).then_some(submitted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translation::ordinary::{RichInput, inline_placeholder, measurement_placeholder};

    fn plain(text: &str) -> TranslateInput {
        TranslateInput {
            text: text.into(),
            placeholders: Vec::new(),
            original_tokens: Vec::new(),
        }
    }

    #[test]
    fn independent_body_sentences_keep_physical_owners_and_abbreviations() {
        let first = plain("The voltage appears in Fig. 3. The sensor remains stable. We used");
        let last = plain("a calibrated detector. We report the final reading.");
        let parts = plan_body_passage(&[&first, &last], false, false, true);
        assert_eq!(parts.iter().map(|p| p.input.text.as_str()).collect::<Vec<_>>(), [
            "The voltage appears in Fig. 3.", "The sensor remains stable.", "We used a calibrated detector.", "We report the final reading.",
        ]);
        assert_eq!(parts[2].sources.len(), 2);
        assert_eq!(plan_body_passage(&[&first, &last], false, false, false).len(), 3);
    }

    #[test]
    fn selected_edge_planner_only_submits_complete_inner_sentence() {
        let input = plain("with fruit. Apples are red. The result depends on");
        let items = plan_passage_at_selection_edges(&[&input], true, true);
        assert_eq!(
            items
                .iter()
                .filter(|item| item.submitted)
                .map(|item| item.input.text.as_str())
                .collect::<Vec<_>>(),
            vec!["Apples are red."]
        );
        let uppercase_tail = plain("The result depends on");
        assert!(plan_passage_at_selection_edges(&[&uppercase_tail], true, false)
            .iter()
            .all(|item| !item.submitted));
    }

    #[test]
    fn confirmed_continuation_keeps_only_the_following_sentence_in_the_request() {
        let input = plain("As a result of the condition. The method succeeds.");
        let items = plan_passage_at_selection_edges(&[&input], true, false);
        assert_eq!(
            items
                .iter()
                .filter(|item| item.submitted)
                .map(|item| item.input.text.as_str())
                .collect::<Vec<_>>(),
            vec!["The method succeeds."]
        );
    }

    #[test]
    fn selected_chain_cannot_readmit_an_incomplete_opening() {
        let first = plain("of the measured");
        let middle = plain("response across");
        let last = plain("all samples. The detector was calibrated.");
        let inputs = [&first, &middle, &last];
        let selected = plan_passage_at_selection_edges(&inputs, true, false);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].sources.len(), 3);
        assert!(!selected[0].submitted);
        assert!(selected[1].submitted);
        assert_eq!(selected[1].input.text, "The detector was calibrated.");
        let whole = plan_passage(&inputs);
        assert!(whole.iter().all(|item| item.submitted));
        assert_eq!(whole[0].input.text, "of the measured response across all samples.");
    }

    #[test]
    fn selected_page_submits_a_standalone_opening_to_translation_and_terms() {
        for sentence in [
            "7 observations were excluded.",
            "p values were measured.",
            "iPhones were used to record the measurements.",
            "Spectrometers record spectra.",
            "“The samples dried.”",
            "测量已经完成。",
            "As a result of the condition. The method succeeds.",
        ] {
            let input = plain(sentence);
            let items = plan_passage_at_selection_edges(&[&input], false, true);
            assert_eq!(items.len(), 1);
            assert!(items[0].submitted, "{sentence}");
            assert!(items[0].sources[0].covers_paragraph(&input));
            assert_eq!(items[0].input.text, sentence);
            assert_eq!(submitted_selected_text(&input, false, true).as_deref(), Some(sentence));
        }
    }

    #[test]
    fn selected_page_still_excludes_incomplete_openings_and_keeps_following_prose() {
        for fragment in [
            "of the parameters under investigation.",
            "the measured values were stable.",
            ", which agrees with the measurements.",
            "The model was fitted using the central",
            "The data are shown in Fig.",
        ] {
            assert_eq!(submitted_selected_text(&plain(fragment), true, false), None, "{fragment}");
        }
        let input = plain("The samples are dry. The value was calculated using the central");
        let items = plan_passage_at_selection_edges(&[&input], false, true);
        assert_eq!(items.len(), 2);
        assert!(items[0].submitted && !items[1].submitted);
        assert_eq!(submitted_selected_text(&input, false, true).as_deref(), Some("The samples are dry."));
    }

    #[test]
    fn opening_checks_visible_prose_and_keeps_the_joined_sentence_in_order() {
        let mut left = plain("<i>The samples</i> are dry. We inspected the central");
        left.placeholders.push(InputPlaceholder::Rich(RichInput {
            id: 8,
            composition_index: 0,
            left: "<i>".into(),
            right: "</i>".into(),
            left_pattern: String::new(),
            right_pattern: String::new(),
            source_text: "The samples".into(),
        }));
        let right = plain("diameter of the beam. The last value was");
        let items = plan_passage_at_selection_edges(&[&left, &right], false, true);
        assert_eq!(items.len(), 3);
        assert!(items[0].submitted && items[1].submitted && !items[2].submitted);
        assert_eq!(items[0].input.text, "<i>The samples</i> are dry.");
        assert_eq!(items[0].input.placeholders, left.placeholders);
        assert_eq!(items[1].input.text, "We inspected the central diameter of the beam.");
        assert_eq!(items[1].sources.iter().map(|s| s.fragment).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(items[2].input.text, "The last value was");
    }

    #[test]
    fn selected_page_does_not_submit_formula_ending_without_sentence_punctuation() {
        let marker = InputPlaceholder::Formula(inline_placeholder("", 1, 0, "x = y", "x = y"));
        let input = TranslateInput {
            text: r#"The results depend on <f id="1">x = y</f>"#.into(),
            placeholders: vec![marker],
            original_tokens: Vec::new(),
        };
        assert!(plan_passage_at_selection_edges(&[&input], false, true)
            .iter()
            .all(|item| !item.submitted));
    }

    #[test]
    fn selected_page_submits_a_colon_introduction_with_its_final_formula() {
        let marker = InputPlaceholder::Formula(inline_placeholder("", 1, 0, "x = y", "x = y"));
        let input = TranslateInput {
            text: r#"The results are as follows: <f id="1">x = y</f>"#.into(),
            placeholders: vec![marker],
            original_tokens: Vec::new(),
        };
        assert!(plan_passage_at_selection_edges(&[&input], false, true)
            .iter()
            .any(|item| item.submitted));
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
        let mut left = plain(r#"Measure <f id="43">3 nm</f>. Continue"#);
        left.placeholders.push(InputPlaceholder::Formula(marker));
        let right = plain(r#"here. Enter <f id="43">3 nm</f> as literal text."#);
        let items = plan_passage(&[&left, &right]);
        let (owner, index) = foreign_marker(&items, 1, r#"继续 <f id="43">3 nm</f>"#).unwrap();
        assert_eq!(owner.input.placeholders[index].marker_id(), 43);
        assert_eq!(owner.sources[0].fragment, 0);
        assert!(foreign_marker(&items, 2, r#"输入 <f id="43">3 nm</f> 文本。"#).is_none());
    }

    #[test]
    fn identical_escaped_values_keep_distinct_owners_across_pages() {
        let value = "x < y. A & B";
        let mut left = plain(r#"Start. Compare <f id="41">x &lt; y. A &amp; B</f> with"#);
        let mut right = plain(r#"<f id="42">x &lt; y. A &amp; B</f>. End."#);
        for (part, id) in [(&mut left, 41), (&mut right, 42)] {
            part.placeholders.push(InputPlaceholder::Formula(inline_placeholder("", id, 0, value, value)));
        }
        let items = plan_passage(&[&left, &right]);
        assert_eq!(items.len(), 3);
        let joined = &items[1];
        assert_eq!(joined.input.text, r#"Compare <f id="41">x &lt; y. A &amp; B</f> with <f id="42">x &lt; y. A &amp; B</f>."#);
        assert_eq!(joined.input.placeholders.len(), 2);
        assert_eq!((joined.owner(0), joined.owner(1)), (0, 1));
        assert_eq!(joined.source_input(0, &left).placeholders, left.placeholders);
        assert_eq!(joined.source_input(1, &right).placeholders, right.placeholders);
        let inputs = [&left, &right];
        assert_eq!(submitted_passage_text(&inputs, false, false).unwrap(), format!("{} {}", left.text, right.text));
        assert_eq!(submitted_passage_text(&inputs, true, false).unwrap(), format!("{} End.", joined.input.text));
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
    fn moving_a_whole_sentence_does_not_restore_its_source_with_failed_context() {
        let left = plain("First. Continue");
        let right = plain("here. Last.");
        let items = plan_passage(&[&left, &right]);
        for (fragment, pieces, original, remaining) in [
            (0, ["", "译文。"], &left.text, "First."),
            (1, ["译文。", ""], &right.text, "Last."),
        ] {
            let replies = [None, accepted_pieces(&pieces), None];
            assert_eq!(
                reassemble_fragment(fragment, &items, &replies, || original),
                Reassembly::Translated {
                    first_id: fragment,
                    text: remaining.into(),
                    partial: true,
                }
            );
        }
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
    fn a_styled_abbreviation_keeps_the_subject_with_its_predicate() {
        let mut first = plain("Background. Lee <i>et al</i>. [21] use random Fourier");
        first.placeholders.push(InputPlaceholder::Rich(RichInput {
            id: 3,
            composition_index: 1,
            left: "<i>".into(),
            right: "</i>".into(),
            left_pattern: String::new(),
            right_pattern: String::new(),
            source_text: "et al".into(),
        }));
        let last = plain("features for regression. Results follow.");
        let items = plan_passage(&[&first, &last]);
        assert_eq!(items[0].input.text, "Background.");
        assert_eq!(items[1].input.text, "Lee <i>et al</i>. [21] use random Fourier features for regression.");
        assert_eq!(items[1].input.placeholders, first.placeholders);
        assert_eq!(items[2].input.text, "Results follow.");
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
            let marker = measurement_placeholder("", index + 1, index as usize, "3.2 nm").unwrap();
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
        paragraph.text = paragraph.text.replace("</f>. ", "</f> ");
        let items = plan_passage(&[&paragraph]);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].input.placeholders.len(), 43);
    }
}
