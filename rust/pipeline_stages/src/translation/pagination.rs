use super::ordinary::{measurement_unit_pattern, quantity_pattern};
use crate::shared::layout_helper::unicode::category_is;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug)]
pub struct FragmentSpace {
    pub requires_text: bool,
    pub width: f64,
    pub height: f64,
    pub line_height: f64,
    pub source_weight: f64,
    pub prefix_width: f64,
    pub suffix_width: f64,
}

#[derive(Clone, Debug)]
pub struct ProtectedSpan {
    pub translated: bool,
    /// A display marker is a paragraph boundary even when both sides were
    /// translated together for context.
    pub ends_paragraph: bool,
    pub range: Range<usize>,
    pub owner: usize,
    pub width: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaginationError {
    NoLegalBreak,
    OwnershipConflict { span: usize },
}

impl PaginationError {
    pub fn code(self) -> &'static str {
        match self {
            Self::NoLegalBreak => "no_legal_break",
            Self::OwnershipConflict { .. } => "ownership_conflict",
        }
    }
}

impl std::fmt::Display for PaginationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.code())
    }
}

impl std::error::Error for PaginationError {}

struct Glyph {
    offset: usize,
    character: char,
    protected_width: Option<f64>,
    translated: bool,
    ends_paragraph: bool,
}

fn collect_glyphs(text: &str, spans: &[ProtectedSpan]) -> Vec<Glyph> {
    let prose = |range: Range<usize>| {
        let start = range.start;
        text[range]
            .char_indices()
            .map(move |(offset, character)| Glyph {
                offset: start + offset,
                character,
                protected_width: None,
                translated: !character.is_whitespace(),
                ends_paragraph: false,
            })
    };
    let mut glyphs = Vec::new();
    let mut start = 0;
    for span in spans {
        glyphs.extend(prose(start..span.range.start));
        glyphs.push(Glyph {
            offset: span.range.start,
            character: '\u{fffc}',
            protected_width: Some(span.width),
            translated: span.translated,
            ends_paragraph: span.ends_paragraph,
        });
        start = span.range.end;
    }
    glyphs.extend(prose(start..text.len()));
    glyphs
}

fn allows_unspaced_break(character: char) -> bool {
    matches!(character, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}'
        | '\u{ac00}'..='\u{d7af}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{323af}')
}

fn break_penalty(left: char, right: char, gap: &str) -> Option<usize> {
    if "([{（【〔〈《〖「『“‘«".contains(left)
        || ",.;:!?%)]}，。．、：；！？％‰）】〕〉》〗」』”’»…".contains(right)
        || gap.contains(['\u{a0}', '\u{202f}'])
        || category_is(right, "Mn")
    {
        return None;
    }
    if "，、。；：！？,;:!?".contains(left) || (left == '.' && !gap.is_empty()) {
        return Some(0);
    }
    if !gap.is_empty() {
        return Some(1);
    }
    if allows_unspaced_break(left)
        || allows_unspaced_break(right)
        || (left == '\u{fffc}' && right == '\u{fffc}')
    {
        return Some(2);
    }
    None
}

struct Break {
    offset: usize,
    glyph: usize,
    penalty: usize,
}

fn legal_breaks(text: &str, glyphs: &[Glyph]) -> Vec<Break> {
    static UNIT: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(&format!("^{}", measurement_unit_pattern()))
            .expect("measurement unit pattern is valid")
    });
    let mut breaks = vec![Break {
        offset: 0,
        glyph: 0,
        penalty: 0,
    }];
    let mut quantities = quantity_pattern().find_iter(text).peekable();
    let mut unit_end = 0;
    let mut visible = glyphs
        .iter()
        .enumerate()
        .filter(|(_, glyph)| !glyph.character.is_whitespace());
    let Some((mut previous, _)) = visible.next() else {
        return breaks;
    };
    for (index, glyph) in visible {
        let left = &glyphs[previous];
        let gap = &text[glyphs[previous + 1].offset..glyph.offset];
        previous = index;
        // Restore the source boundary before applying word or unit rules.
        // The next clause need not start with whitespace or a CJK character.
        if left.ends_paragraph {
            breaks.push(Break { offset: glyph.offset, glyph: index, penalty: 0 });
            continue;
        }
        if left.protected_width.is_some()
            && let Some(unit) = UNIT.find(&text[glyph.offset..])
        {
            unit_end = glyph.offset + unit.end();
        }
        if glyph.offset < unit_end {
            continue;
        }
        while quantities
            .peek()
            .is_some_and(|quantity| quantity.end() <= glyph.offset)
        {
            quantities.next();
        }
        if quantities
            .peek()
            .is_some_and(|quantity| quantity.start() < glyph.offset)
        {
            continue;
        }
        if let Some(penalty) = break_penalty(left.character, glyph.character, gap) {
            breaks.push(Break {
                offset: glyph.offset,
                glyph: index,
                penalty,
            });
        }
    }
    breaks.push(Break {
        offset: text.len(),
        glyph: glyphs.len(),
        penalty: 0,
    });
    breaks
}

struct MeasuredRun {
    content: f64,
    space_after: f64,
    letters: usize,
    has_object: bool,
    has_text: bool,
}

fn measure_runs(
    glyphs: &[Glyph],
    breaks: &[Break],
    mut measure: impl FnMut(char) -> f64,
) -> Vec<MeasuredRun> {
    let mut cache = HashMap::new();
    breaks
        .windows(2)
        .map(|pair| {
            let mut content = 0.;
            let mut space_after = 0.;
            let mut letters = 0;
            let mut has_object = false;
            let mut has_text = false;
            for glyph in &glyphs[pair[0].glyph..pair[1].glyph] {
                letters += usize::from(glyph.character.is_alphanumeric());
                has_object |= glyph.protected_width.is_some();
                has_text |= glyph.translated;
                let width = match glyph.protected_width {
                    Some(width) => width,
                    None => *cache
                        .entry(glyph.character)
                        .or_insert_with(|| measure(glyph.character)),
                };
                if glyph.character.is_whitespace() {
                    space_after += width;
                } else {
                    if content > 0. {
                        content += space_after;
                    }
                    content += width;
                    space_after = 0.;
                }
            }
            MeasuredRun {
                content,
                space_after,
                letters,
                has_object,
                has_text,
            }
        })
        .collect()
}

struct Flow<'space> {
    space: &'space FragmentSpace,
    completed_lines: f64,
    line_width: f64,
    widest_run: f64,
    total_width: f64,
    letters: usize,
    has_object: bool,
    has_text: bool,
}

impl<'space> Flow<'space> {
    fn new(space: &'space FragmentSpace, preceding: f64) -> Self {
        Self {
            space,
            completed_lines: (preceding / space.width).floor(),
            line_width: preceding % space.width,
            widest_run: 0.,
            total_width: space.prefix_width + space.suffix_width,
            letters: 0,
            has_object: false,
            has_text: false,
        }
    }

    fn place(&mut self, gap: f64, run: &MeasuredRun) {
        let content = run.content;
        self.letters += run.letters;
        self.has_object |= run.has_object;
        self.has_text |= run.has_text;
        self.total_width += content;
        self.widest_run = self.widest_run.max(content);
        if self.line_width > 0. && self.line_width + gap + content > self.space.width {
            self.completed_lines += 1.;
            self.line_width = 0.;
        }
        if self.line_width > 0. {
            self.line_width += gap;
            self.total_width += gap;
        }
        self.line_width += content;
    }

    fn orphan_penalty(&self) -> usize {
        if self.space.prefix_width > 0. || self.space.suffix_width > 0. {
            // A paragraph can keep just its context when the sentence has
            // no legal split or does not fit. Otherwise prefer using both
            // source areas over cutting at the start or end of the sentence.
            return usize::from(!self.has_text && !self.has_object);
        }
        usize::from(self.letters == 0 || (self.letters == 1 && !self.has_object))
    }

    fn overflow(&self, following: f64) -> f64 {
        let width = self.space.width;
        let available_lines = self.space.height / self.space.line_height;
        let used = self.completed_lines + ((self.line_width.min(width) + following) / width).ceil();
        let vertical = (used / available_lines - 1.).max(0.);
        let horizontal = (self.widest_run / width - 1.).max(0.);
        let shrinkage = (self.total_width / (width * available_lines) - 1.).max(0.);
        vertical * vertical + horizontal * horizontal + shrinkage * shrinkage
    }
}

#[derive(Clone, Copy, Default, PartialEq, PartialOrd)]
struct Cost {
    missing_text: usize,
    overflow: f64,
    orphans: usize,
    penalty: usize,
    proportion_error: f64,
}

fn allowed_ends(
    breaks: &[Break],
    spans: &[ProtectedSpan],
    fragment: usize,
) -> Range<usize> {
    let assigned = spans.partition_point(|span| span.owner <= fragment);
    let mut earliest = 0;
    let mut latest = breaks.len();
    if let Some(required) = spans[..assigned].last() {
        earliest = breaks.partition_point(|cut| cut.offset < required.range.end);
        if required.owner == fragment && required.ends_paragraph {
            // No width, orphan or source-length preference may pull text
            // from below a display into the paragraph above it.
            latest = earliest + 1;
        }
    }
    if assigned < spans.len() {
        latest =
            latest.min(breaks.partition_point(|cut| cut.offset <= spans[assigned].range.start));
    }
    earliest..latest
}

pub fn paginate(
    text: &str,
    fragments: &[FragmentSpace],
    spans: &[ProtectedSpan],
    mut measure: impl FnMut(usize, char) -> f64,
) -> Result<Vec<Range<usize>>, PaginationError> {
    if let Some(span) = spans
        .windows(2)
        .position(|pair| pair[0].owner > pair[1].owner)
    {
        return Err(PaginationError::OwnershipConflict { span });
    }
    let glyphs = collect_glyphs(text, spans);
    let breaks = legal_breaks(text, &glyphs);
    if breaks.len() == 1 {
        return Err(PaginationError::NoLegalBreak);
    }
    let source_total: f64 = fragments.iter().map(|space| space.source_weight).sum();
    let mut source_prefix = 0.;
    let mut previous = vec![None; breaks.len()];
    previous[0] = Some(Cost::default());
    let mut paths = Vec::new();
    let last = fragments.len() - 1;
    for (fragment, space) in fragments[..last].iter().enumerate() {
        let ends = allowed_ends(&breaks, spans, fragment);
        let runs = measure_runs(&glyphs, &breaks, |glyph| measure(fragment, glyph));
        source_prefix += space.source_weight;
        let mut next = vec![None; breaks.len()];
        let mut parents = vec![0; breaks.len()];
        for (start, cost) in previous.iter().enumerate() {
            let Some(cost) = cost else { continue };
            let mut flow = Flow::new(space, space.prefix_width);
            let mut gap = 0.;
            for end in start..ends.end {
                if end > start {
                    let run = &runs[end - 1];
                    flow.place(gap, run);
                    gap = run.space_after;
                } else if space.requires_text || space.prefix_width == 0. {
                    continue;
                }
                if end < ends.start {
                    continue;
                }
                let deviation =
                    breaks[end].glyph as f64 / glyphs.len() as f64 - source_prefix / source_total;
                let candidate = Cost {
                    missing_text: cost.missing_text
                        + usize::from(space.requires_text && !flow.has_text),
                    overflow: cost.overflow + flow.overflow(space.suffix_width),
                    orphans: cost.orphans + flow.orphan_penalty(),
                    penalty: cost.penalty + breaks[end].penalty,
                    proportion_error: cost.proportion_error + deviation * deviation,
                };
                if next[end].is_none_or(|best| candidate < best) {
                    next[end] = Some(candidate);
                    parents[end] = start;
                }
            }
        }
        paths.push(parents);
        previous = next;
    }
    let runs = measure_runs(&glyphs, &breaks, |glyph| measure(last, glyph));
    let space = &fragments[last];
    let mut flow = Flow::new(space, space.suffix_width);
    let mut best = None;
    for start in (0..=runs.len()).rev() {
        if start < runs.len() {
            let run = &runs[start];
            let gap = if start + 1 == runs.len() { 0. } else { run.space_after };
            flow.place(gap, run);
        } else if space.requires_text || space.suffix_width == 0. {
            continue;
        }
        let Some(mut candidate) = previous[start] else {
            continue;
        };
        candidate.missing_text += usize::from(space.requires_text && !flow.has_text);
        candidate.overflow += flow.overflow(space.prefix_width);
        candidate.orphans += flow.orphan_penalty();
        if best.is_none_or(|(cost, _)| candidate < cost) {
            best = Some((candidate, start));
        }
    }
    let (_, mut end) = best.ok_or(PaginationError::NoLegalBreak)?;
    let mut result = vec![breaks[end].offset..text.len()];
    for parents in paths.iter().rev() {
        let start = parents[end];
        result.push(breaks[start].offset..breaks[end].offset);
        end = start;
    }
    result.reverse();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn space(width: f64) -> FragmentSpace {
        FragmentSpace {
            requires_text: false,
            width,
            height: 1.,
            line_height: 1.,
            source_weight: 1.,
            prefix_width: 0.,
            suffix_width: 0.,
        }
    }

    fn protect(text: &str, object: &str, owner: usize, width: f64) -> ProtectedSpan {
        let start = text.find(object).unwrap();
        ProtectedSpan {
            translated: false,
            ends_paragraph: object == "<eq/>",
            range: start..start + object.len(),
            owner,
            width,
        }
    }

    fn split<'text>(
        text: &'text str,
        fragments: &[FragmentSpace],
        spans: &[ProtectedSpan],
    ) -> Result<Vec<&'text str>, PaginationError> {
        let ranges = paginate(text, fragments, spans, |_, _| 1.)?;
        let slices: Vec<_> = ranges.iter().map(|range| &text[range.clone()]).collect();
        assert_eq!(slices.concat(), text);
        Ok(slices)
    }

    #[test]
    fn paginate_an_unmarked_reply_across_two_fragments() {
        assert_eq!(
            split("甲乙丙丁", &[space(2.), space(2.)], &[]).unwrap(),
            ["甲乙", "丙丁"]
        );
    }

    #[test]
    fn display_boundary_keeps_the_explanation_in_its_source_paragraph() {
        // Even if the first box has lots of spare space, the explanation
        // belongs below the displayed equation, including its first word.
        for (left, right) in [
            ("可得<eq/>", "其中功率保持恒定。"),
            ("可得 <eq/> ", "其中功率保持恒定。"),
            ("We obtain<eq/>", "where power is constant."),
        ] {
            let text = format!("{left}{right}");
            let display = protect(&text, "<eq/>", 0, 0.);
            assert_eq!(
                split(&text, &[space(60.), space(3.)], &[display]).unwrap(),
                [left, right]
            );
        }
    }

    #[test]
    fn display_boundary_locks_only_its_own_cut_in_a_longer_passage() {
        let text = "甲乙丙丁可得<eq/>其中系数如下。";
        let display = protect(text, "<eq/>", 1, 0.);
        let pieces = split(text, &[space(3.), space(20.), space(2.)], &[display]).unwrap();
        assert_eq!(pieces[2], "其中系数如下。");
        assert!(!pieces[0].is_empty());
        assert!(pieces[1].ends_with("<eq/>"));
    }

    #[test]
    fn simultaneous_breaks_account_for_existing_prose_on_both_pages() {
        let fragments = [
            FragmentSpace {
                prefix_width: 6.,
                height: 2.,
                ..space(4.)
            },
            space(3.),
            FragmentSpace {
                suffix_width: 5.,
                height: 2.,
                ..space(3.)
            },
        ];
        assert_eq!(
            split("甲乙丙丁戊己", &fragments, &[]).unwrap(),
            ["甲乙", "丙丁戊", "己"]
        );
    }

    #[test]
    fn glyph_width_and_line_height_outrank_source_proportion() {
        let text = "甲乙丙丁戊己";
        let fragments = [
            FragmentSpace {
                line_height: 2.,
                height: 4.,
                source_weight: 5.,
                ..space(3.)
            },
            space(4.),
        ];
        let ranges = paginate(
            text,
            &fragments,
            &[],
            |fragment, _| if fragment == 0 { 2. } else { 1. },
        )
        .unwrap();
        assert_eq!(&text[ranges[0].clone()], "甲乙");
    }

    #[test]
    fn formula_width_counts_once_and_rich_text_stays_on_its_page() {
        let text = r#"甲<f id="1">x &lt; y &amp; z</f>乙<style>加粗</style>丙"#;
        let protected = [
            protect(text, r#"<f id="1">x &lt; y &amp; z</f>"#, 0, 3.),
            protect(text, "<style>加粗</style>", 1, 2.),
        ];
        let ranges = paginate(text, &[space(4.), space(4.)], &protected, |_, glyph| {
            assert!("甲乙丙".contains(glyph));
            1.
        })
        .unwrap();
        assert_eq!(&text[ranges[0].clone()], r#"甲<f id="1">x &lt; y &amp; z</f>"#);
        assert_eq!(&text[ranges[1].clone()], "乙<style>加粗</style>丙");
    }

    #[test]
    fn sentence_ending_in_an_inline_formula_stays_before_the_next_sentence() {
        let text = r#"结果为<f id="7">x</f>。"#;
        let protected = [protect(text, r#"<f id="7">x</f>"#, 0, 2.)];
        let following = FragmentSpace { suffix_width: 3., ..space(8.) };
        assert_eq!(split(text, &[space(8.), following], &protected).unwrap(), [text, ""]);
        let standalone = FragmentSpace { requires_text: true, ..following };
        assert_eq!(split(text, &[space(8.), standalone], &protected), Err(PaginationError::NoLegalBreak));
    }

    #[test]
    fn surrounding_sentences_do_not_pull_a_splittable_sentence_to_one_page() {
        let preceding = FragmentSpace { prefix_width: 4., ..space(15.) };
        let following = FragmentSpace { suffix_width: 4., ..space(15.) };
        let pieces = split("光穿过一层薄膜。", &[preceding, following], &[]).unwrap();
        assert!(pieces.iter().all(|piece| !piece.is_empty()));
        let unbreakable = split("（光）", &[preceding, following], &[]).unwrap();
        assert!(unbreakable.iter().any(|piece| piece.is_empty()));
    }

    #[test]
    fn full_first_page_keeps_its_prefix_and_places_the_sentence_on_the_next_page() {
        let preceding = FragmentSpace { prefix_width: 5., ..space(5.) };
        assert_eq!(split("完整句子。", &[preceding, space(6.)], &[]).unwrap(), ["", "完整句子。"]);
    }

    #[test]
    fn original_object_ownership_overrides_a_better_fit() {
        let text = "甲乙丙{link}丁";
        let protected = [protect(text, "{link}", 0, 1.)];
        assert_eq!(
            split(text, &[space(2.), space(3.)], &protected).unwrap(),
            ["甲乙丙{link}", "丁"]
        );
    }

    #[test]
    fn ownership_conflict_points_to_the_first_span_of_the_first_reversed_pair() {
        let text = r#"甲<f id="1">1</f>乙<f id="2">1</f>丙<f id="3">1</f>丁<f id="4">1</f>戊<f id="5">1</f>"#;
        let protected = [
            protect(text, r#"<f id="1">1</f>"#, 0, 1.),
            protect(text, r#"<f id="2">1</f>"#, 1, 1.),
            protect(text, r#"<f id="3">1</f>"#, 0, 1.),
            protect(text, r#"<f id="4">1</f>"#, 1, 1.),
            protect(text, r#"<f id="5">1</f>"#, 0, 1.),
        ];
        assert_eq!(
            split(text, &[space(10.), space(10.)], &protected),
            Err(PaginationError::OwnershipConflict { span: 1 })
        );
    }

    #[test]
    fn ordered_objects_with_no_break_between_them_have_no_legal_break() {
        let text = r#"甲<f id="1">x</f>word<f id="2">y</f>乙"#;
        let protected = [
            protect(text, r#"<f id="1">x</f>"#, 0, 1.),
            protect(text, r#"<f id="2">y</f>"#, 1, 1.),
        ];
        assert_eq!(
            split(text, &[space(10.), space(10.)], &protected),
            Err(PaginationError::NoLegalBreak)
        );
    }

    #[test]
    fn keep_compounds_measurements_and_paired_punctuation_intact() {
        for text in [
            "  optical  ",
            "full-wave",
            "l’énergie",
            "（光）",
            "（ 光 ）",
            "300.5 nm/RIU",
            "−1.2 × 10^−3 GHz",
            "12.5 %",
            "1.5 mm²",
            "e\u{301}tage",
        ] {
            assert_eq!(
                split(text, &[space(5.), space(5.)], &[]),
                Err(PaginationError::NoLegalBreak),
                "{text}"
            );
        }
        let text = "field  3.5 GHz   response";
        assert_eq!(
            split(text, &[space(5.), space(7.), space(8.)], &[]).unwrap(),
            ["field  ", "3.5 GHz   ", "response"]
        );
    }

    #[test]
    fn no_break_inside_a_partially_emphasized_word() {
        let text = "micro<style>scope</style>";
        let protected = [protect(text, "<style>scope</style>", 1, 5.)];
        assert_eq!(
            split(text, &[space(5.), space(5.)], &protected),
            Err(PaginationError::NoLegalBreak)
        );
    }

    #[test]
    fn keep_a_protected_measurement_with_its_trailing_unit() {
        let marker = r#"<f id="7">35</f>"#;
        for unit in ["GHz", "nm/RIU", "°C"] {
            let text = format!("{marker} {unit}");
            let protected = [protect(&text, marker, 0, 2.)];
            assert_eq!(
                split(&text, &[space(3.), space(6.)], &protected),
                Err(PaginationError::NoLegalBreak)
            );
        }
        let text = format!("频率为{marker} GHz，测量结束。");
        let protected = [protect(&text, marker, 0, 2.)];
        let slices = split(&text, &[space(5.), space(12.)], &protected).unwrap();
        assert!(slices[0].contains(&format!("{marker} GHz")));
    }

    #[test]
    fn prefer_prose_over_isolated_characters_and_formulas_when_space_permits() {
        let narrow_source = FragmentSpace {
            source_weight: 0.1,
            ..space(10.)
        };
        let fragments = [narrow_source, space(10.)];
        assert_eq!(
            split("甲，乙丙丁戊", &fragments, &[]).unwrap(),
            ["甲，乙", "丙丁戊"]
        );
        assert_eq!(
            split("甲乙丙丁，戊。", &[space(10.), narrow_source], &[]).unwrap(),
            ["甲乙丙", "丁，戊。"]
        );
        let text = r#"<f id="1">x</f>甲乙丙丁"#;
        let protected = [protect(text, r#"<f id="1">x</f>"#, 0, 1.)];
        let slices = split(text, &fragments, &protected).unwrap();
        assert!(slices[0].starts_with(r#"<f id="1">x</f>甲"#));
        assert_eq!(
            split(text, &[space(1.), space(4.)], &protected).unwrap(),
            [r#"<f id="1">x</f>"#, "甲乙丙丁"]
        );
    }

    #[test]
    fn standalone_paragraph_needs_text_even_when_the_formula_fills_the_line() {
        let text = r#"<f id="1">x</f>甲乙丙丁"#;
        let mut protected = [protect(text, r#"<f id="1">x</f>"#, 0, 1.)];
        let standalone = FragmentSpace {
            requires_text: true,
            ..space(1.)
        };
        let fragments = [standalone, space(4.)];
        assert_eq!(split(text, &fragments, &protected).unwrap()[0], r#"<f id="1">x</f>甲"#);
        protected[0].translated = true;
        assert_eq!(split(text, &fragments, &protected).unwrap()[0], r#"<f id="1">x</f>"#);
    }

    #[test]
    fn word_spaces_do_not_need_room_after_wrapping() {
        let fragments = [
            FragmentSpace {
                height: 2.,
                source_weight: 2.,
                ..space(4.)
            },
            space(10.),
        ];
        assert_eq!(
            split("four five last", &fragments, &[]).unwrap(),
            ["four five ", "last"]
        );
    }

    #[test]
    fn prefer_clause_breaks_then_relative_source_lengths_when_space_permits() {
        assert_eq!(
            split("甲乙，丙丁戊己", &[space(10.), space(10.)], &[]).unwrap(),
            ["甲乙，", "丙丁戊己"]
        );
        let fragments = [
            FragmentSpace {
                source_weight: 2.,
                ..space(10.)
            },
            space(10.),
        ];
        assert_eq!(
            split("甲乙丙丁戊己", &fragments, &[]).unwrap(),
            ["甲乙丙丁", "戊己"]
        );
    }

    #[test]
    fn long_sentences_reuse_glyph_widths_per_fragment() {
        let text = "甲乙丙丁".repeat(500);
        let mut calls = 0;
        let ranges = paginate(&text, &[space(1000.), space(1000.)], &[], |_, _| {
            calls += 1;
            1.
        })
        .unwrap();
        assert_eq!(ranges, [0..3000, 3000..6000]);
        assert!(calls <= 8);
    }
}
