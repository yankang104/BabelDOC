use super::*;
use std::ops::Range;
use babeldoc_ir::FormulaProtectionReason;

pub(crate) fn list_marker_range(text: &str) -> Option<Range<usize>> {
    let text = text.lines().next()?;
    let start = text.len() - text.trim_start().len();
    let token = prefix(&text[start..])?;
    Some(start..start + token.len())
}

fn prefix(s: &str) -> Option<&str> {
    static PREFIX: LazyLock<Regex> = LazyLock::new(|| {
        let atom = r"(?:[0-9０-９]{1,4}|[a-zA-ZＡ-Ｚａ-ｚ]|[ivxlcdmIVXLCDM]{1,10}|[一二三四五六七八九十百零〇]{1,6}|[Ⅰ-ⅿ])";
        let levels = format!(r"{atom}(?:[.．]{atom}){{0,5}}");
        let closed = format!(
            r"\({levels}\)|（{levels}）|\[{levels}\]|［{levels}］|【{levels}】|{levels}[)）、]|[①-⓪❶-➓㉑-㉟㊱-㊿]"
        );
        let symbol = r"[\p{S}\p{Pd}\p{Po}\p{Co}]{1,3}\u{fe0f}?";
        let open = format!(r"{levels}[.．：:]|{atom}(?:[.．]{atom}){{1,5}}|[Ⅰ-ⅿ]");
        Regex::new(&format!(
            r"^(?:({closed})[\s\p{{L}}\p{{N}}]|({symbol})[\s\p{{L}}]|({open})[\s\p{{Han}}\p{{Hiragana}}\p{{Katakana}}\p{{Hangul}}])"
        ))
        .unwrap()
    });
    let matched = PREFIX.captures(s)?;
    let token = matched.iter().skip(1).flatten().next()?.as_str();
    let remainder = &s[token.len()..];
    if remainder.trim().is_empty()
        || crate::translation::ordinary::starts_with_measurement(s)
        || (token.trim_end_matches(['.', '．']).contains(['.', '．'])
            && token.chars().filter(|c| c.is_ascii_alphabetic()).count() > 1
            && !token.chars().any(char::is_numeric))
    {
        return None;
    }
    for part in token.split(|c: char| !c.is_ascii_alphabetic()) {
        if part.len() > 1 && roman(part).is_none() {
            return None;
        }
    }
    if token.chars().all(|c| ".。,，、:：;；!?！？'\"∥".contains(c)) {
        return None;
    }
    Some(token)
}

fn is_cjk(ch: char) -> bool {
    matches!(ch,'\u{3400}'..='\u{9fff}'|'\u{3040}'..='\u{30ff}'|'\u{ac00}'..='\u{d7a3}')
}

fn narrow(ch: char) -> char {
    if ('！'..='～').contains(&ch) {
        char::from_u32(ch as u32 - 0xfee0).unwrap()
    } else {
        ch
    }
}

fn chinese_number(s: &str) -> Option<u32> {
    let (mut value, mut digit) = (0, None);
    for ch in s.chars() {
        if matches!(ch, '十' | '百') {
            value += digit.take().unwrap_or(1) * if ch == '十' { 10 } else { 100 };
        } else {
            digit = Some(
                "零一二三四五六七八九"
                    .chars()
                    .position(|c| c == ch || (c == '零' && ch == '〇'))? as u32,
            );
        }
    }
    Some(value + digit.unwrap_or_default())
}

fn roman(s: &str) -> Option<u32> {
    static ROMAN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$").unwrap()
    });
    if s.is_empty() || !ROMAN.is_match(&s.to_ascii_uppercase()) {
        return None;
    }
    let (mut total, mut last) = (0, 0);
    for ch in s.chars().rev() {
        let n = [1, 5, 10, 50, 100, 500, 1000]["IVXLCDM".find(ch.to_ascii_uppercase())?];
        if n < last {
            total -= n;
        } else {
            total += n;
        }
        last = n;
    }
    Some(total)
}

fn follows(left: &str, right: &str) -> bool {
    if !left.chars().any(char::is_alphanumeric) {
        return left == right;
    }
    let parts = |s: &str| {
        let core = s.trim_matches(|c: char| "()[]【】、.:".contains(c));
        let offset = core.rfind('.').map_or(0, |left_range| left_range + 1);
        let start = s.len() - s.trim_start_matches(['(', '[', '【']).len() + offset;
        start..start + core.len() - offset
    };
    let (left_range, right_range) = (parts(left), parts(right));
    if left[..left_range.start] != right[..right_range.start]
        || left[left_range.end..] != right[right_range.end..]
    {
        return false;
    }
    let (previous, next) = (&left[left_range], &right[right_range]);
    let consecutive = |previous: Option<u32>, next: Option<u32>| matches!((previous, next), (Some(first), Some(second)) if first + 1 == second);
    if consecutive(previous.parse().ok(), next.parse().ok())
        || consecutive(chinese_number(previous), chinese_number(next))
    {
        return true;
    }
    if previous.starts_with(char::is_uppercase) != next.starts_with(char::is_uppercase) {
        return false;
    }
    if consecutive(roman(previous), roman(next)) {
        return true;
    }
    let single = |s: &str| {
        s.chars()
            .next()
            .filter(|c| c.len_utf8() == s.len())
            .map(|c| c as u32)
    };
    consecutive(single(previous), single(next)) && !previous.starts_with(is_cjk)
}

struct Row<'a> {
    bounds: BoundingBox,
    marker: Option<String>,
    body: &'a str,
    body_x: f64,
    marker_end: f64,
    baseline: f64,
    marker_range: Option<Range<usize>>,
}

impl<'text> Row<'text> {
    fn from_line(bounds: BoundingBox, characters: &[ParagraphFinderCharacter], text: &'text str) -> Self {
        let baseline = characters.first().map_or(bounds.y, |glyph| glyph.bounding_box().y);
        let Some(range) = list_marker_range(text) else {
            return Self { bounds, marker: None, body: text, body_x: bounds.x, marker_end: bounds.x, baseline, marker_range: None };
        };
        let body = text[range.end..].trim_start();
        let body_offset = text.len() - body.len();
        let mut offset = 0;
        let mut marker_end = bounds.x;
        let first_glyph = characters.iter().find(|glyph| {
            offset += glyph.char_unicode_cow().map_or(0, |value| value.len());
            if offset == range.end {
                marker_end = glyph.bounding_box().x2;
            }
            offset > body_offset
        }).unwrap();
        Self {
            bounds,
            marker_range: Some(range.clone()),
            marker: Some(text[range].chars().map(narrow).collect()),
            body,
            body_x: first_glyph.bounding_box().x,
            marker_end,
            baseline,
        }
    }

    fn height(&self) -> f64 {
        self.bounds.y2 - self.bounds.y
    }
    fn adjacent(&self, next: &Self) -> bool {
        let current_bounds = self.bounds;
        let next_bounds = next.bounds;
        let height = self.height().max(next.height());
        let step = ((current_bounds.y + current_bounds.y2) - (next_bounds.y + next_bounds.y2)) / 2.;
        height > 0.
            && (0.45 * height..=2.6 * height).contains(&step)
            && (current_bounds.x - next_bounds.x).abs() <= 6. * height
    }
    fn ends_sentence(&self) -> bool {
        self.body.trim_end().ends_with(['.', '。', '!', '！', '?', '？', '；', ';'])
    }
    fn continues(&self, first: &Self, previous: &Self) -> bool {
        if self.marker.is_some() || !previous.adjacent(self) {
            return false;
        }
        let offset = (self.bounds.x - first.body_x).abs();
        let margin = (self.bounds.x - first.bounds.x).abs();
        let height = first.height();
        offset <= 0.45 * height
            || (!previous.ends_sentence() && self.body.starts_with(char::is_lowercase) && margin.min(offset) <= 0.7 * height)
    }
    fn prose(&self) -> bool {
        static CITATION: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(?i:\bdoi\s*:|doi\.org/|\bet al\.)|^[\p{L}-]+,\s+\p{Lu}\.").unwrap()
        });
        let s = self.body;
        if s.is_empty() || CITATION.is_match(s) {
            return false;
        }
        let letters = s.chars().filter(|c| c.is_alphabetic()).count();
        if letters < 2 && !s.starts_with(is_cjk) {
            return false;
        }
        if s.contains(['=', '≤', '≥', '∑', '∫', '→']) && letters < 12 {
            return false;
        }
        true
    }
}

fn same_run(rows: &[Row<'_>], previous: &Range<usize>, next: &Range<usize>) -> bool {
    let first = &rows[previous.start];
    let second = &rows[next.start];
    if previous.end != next.start || !rows[previous.end - 1].adjacent(second) {
        return false;
    }
    let distance = (first.bounds.x - second.bounds.x).abs();
    match (&first.marker, &second.marker) {
        (Some(left), Some(right)) => {
            distance <= first.height().max(second.height()) && follows(left, right)
        }
        (None, None) => {
            let tolerance = 0.45 * first.height();
            let continuation = |start: usize| rows[start + 1].bounds.x;
            distance <= tolerance
                && (continuation(previous.start) - continuation(next.start)).abs() <= tolerance
        }
        _ => false,
    }
}

fn resembles_author_pair(rows: &[Row<'_>], run: &[Range<usize>]) -> bool {
    let [first, second] = run else { return false };
    let initial = |row: &Row<'_>| {
        row.marker.as_deref().is_some_and(|marker| {
            marker.len() == 2 && marker.ends_with('.')
                && marker.starts_with(|letter: char| letter.is_ascii_uppercase())
        }) && row.body.starts_with(char::is_uppercase)
    };
    let head = &rows[first.start];
    let next = &rows[second.start];
    let (Some((_, first_predicate)), Some((_, next_predicate))) = (
        head.body.split_once(char::is_whitespace), next.body.split_once(char::is_whitespace)
    ) else { return false };
    first.len() == 1
        && initial(head)
        && initial(next)
        && first_predicate.starts_with(char::is_lowercase) && first_predicate == next_predicate
        && !head.ends_sentence()
        && !head.body.ends_with(',')
        && !rows[..first.start].last().is_some_and(|intro| {
            intro.adjacent(head) && intro.body.ends_with([':', '：'])
        })
}

fn hanging_end(rows: &[Row<'_>], start: usize) -> Option<usize> {
    let first = &rows[start];
    let second = rows.get(start + 1)?;
    let h = first.height();
    let indent = second.bounds.x - first.bounds.x;
    if second.marker.is_some()
        || !first.adjacent(second)
        || first.body.starts_with(char::is_numeric)
        || first.body.contains('@')
        || second.body.contains('@')
        || !(1.1 * h..=5. * h).contains(&indent)
        || !first.prose()
        || !second.prose()
        || first.ends_sentence()
        || first.body.ends_with(['：', ':'])
        || first.bounds.x2 < second.bounds.x + h
    {
        return None;
    }
    let mut end = start + 2;
    while let Some(row) = rows.get(end) {
        if row.marker.is_some()
            || rows[end - 1].ends_sentence()
            || !rows[end - 1].adjacent(row)
            || (row.bounds.x - second.bounds.x).abs() > 0.4 * h
        {
            break;
        }
        if row.body.contains('@') {
            return None;
        }
        end += 1;
    }
    Some(end)
}

fn list_items(rows: &[Row<'_>], native_list: bool) -> Vec<Range<usize>> {
    let mut candidates = Vec::new();
    let mut start = 0;
    while start < rows.len() {
        let first = &rows[start];
        let end = if first.marker.is_some() && first.prose() {
            let mut end = start + 1;
            while end < rows.len() && rows[end].continues(first, &rows[end - 1]) {
                end += 1;
            }
            end
        } else if first.marker.is_none() && let Some(end) = hanging_end(rows, start) {
            end
        } else {
            start += 1;
            continue;
        };
        candidates.push(start..end);
        start = end;
    }
    let mut items = Vec::new();
    for run in candidates.chunk_by(|previous, next| same_run(rows, previous, next)) {
        if run.len() < 2 || (!native_list && resembles_author_pair(rows, run)) {
            continue;
        }
        let (last, earlier) = run.split_last().unwrap();
        items.extend_from_slice(earlier);
        let mut last = last.clone();
        if !native_list && rows[last.start].marker.is_some()
            && let Some(end) = (last.start + 1..last.end).find(|&index| rows[index - 1].ends_sentence())
        {
            last.end = end;
        }
        items.push(last);
    }
    items
}

fn body_label(label: &str) -> bool {
    matches!(label, "plain text" | "text" | "paragraph_hybrid" | "paragraph")
}

pub(super) fn identify_numbered_headings(
    paragraphs: &mut [WorkingParagraph],
    titles: &std::collections::BTreeSet<String>,
) {
    for paragraph in paragraphs.iter_mut().filter(|p| body_label(&p.raw_layout_label)) {
        let text = paragraph_text(paragraph);
        if list_marker_range(&text).is_some() && titles.contains(&text.split_whitespace().collect::<String>()) {
            paragraph.raw_layout_label = "paragraph_title".into();
        }
    }
}

struct ListBlock {
    marker: String,
    bounds: BoundingBox,
    body_x: f64,
    space: f64,
    bottom: f64,
    start: f64,
    baseline: f64,
    first_pitch: Option<f64>,
    last_pitch: Option<f64>,
    open_lead: Option<String>,
    unpunctuated_line: bool,
    introduced: bool,
    possible_year: bool,
}

impl ListBlock {
    fn from_rows(rows: &[Row<'_>], heading: bool) -> Option<Self> {
        let first = rows.first()?;
        let marker = first.marker.as_deref()?;
        let digits = marker.strip_suffix('.').filter(|n| n.bytes().all(|b| b.is_ascii_digit()));
        let numbered = digits.is_some();
        let bullet = matches!(marker, "•" | "●" | "◦" | "▪" | "‣" | "⁃");
        let sentence = rows.iter().rev().any(Row::ends_sentence);
        if !(numbered || bullet) || !first.prose()
            || (first.body.starts_with(char::is_numeric)
                && crate::translation::ordinary::starts_with_measurement(first.body))
            || first.body.split_once('=').is_some_and(|(left, _)| !left.trim_end().contains(char::is_whitespace))
        {
            return None;
        }
        let last = rows.last().unwrap();
        let block = Self {
            marker: marker.to_owned(),
            bounds: first.bounds,
            body_x: first.body_x,
            space: first.body_x - first.marker_end,
            bottom: last.bounds.y,
            start: first.baseline,
            baseline: last.baseline,
            first_pitch: rows.get(1).map(|next| first.baseline - next.baseline),
            last_pitch: rows.iter().rev().nth(1).map(|prior| prior.baseline - last.baseline),
            introduced: false,
            unpunctuated_line: rows.len() == 1 && !sentence && !heading,
            possible_year: !heading && digits.is_some_and(|n| n.len() == 4),
            open_lead: (!sentence && !heading && numbered)
                .then(|| first.body.split_whitespace().next().unwrap().to_owned()),
        };
        if block.beyond(first.baseline, first.bounds.y)
            || !rows.windows(2).all(|pair| {
                let next = &pair[1];
                next.marker.is_none() && pair[0].adjacent(next)
                    && block.beyond(next.bounds.x, first.bounds.x)
                    && block.aligned(next.bounds.x, first.body_x)
            })
        {
            return None;
        }
        Some(block)
    }

    fn beyond(&self, a: f64, b: f64) -> bool {
        let height = self.bounds.y2 - self.bounds.y;
        let scale = self.bounds.y.abs() + self.bounds.y2.abs() + height;
        let distance = a - b;
        distance - 0.45 * height > f64::EPSILON * (scale + a.abs() + b.abs() + distance.abs())
    }

    fn aligned(&self, a: f64, b: f64) -> bool {
        !self.beyond(a.max(b), a.min(b))
    }

    fn introduced_by(&self, lead: &WorkingParagraph) -> bool {
        if lead.lines.len() != 1 || lead.vertical || !body_label(&lead.raw_layout_label) {
            return false;
        }
        let bounds = lead.lines[0].bounding_box();
        self.aligned(bounds.x, self.bounds.x)
            && bounds.y - self.bounds.y2 > self.bounds.y2 - self.bounds.y
            && list_marker_range(&paragraph_text(lead)).is_none()
    }

    fn list_pair(&self, prior: &Self) -> bool {
        !self.unpunctuated_line && !prior.unpunctuated_line
            && (self.open_lead.is_none() || self.open_lead != prior.open_lead
                || self.marker.len() != prior.marker.len())
    }

    fn same_pitch(&self, prior: &Self) -> bool {
        let step = prior.baseline - self.start;
        let continuous = |pitch: f64| {
            (step - pitch).abs() <= f64::EPSILON
                * (self.bounds.y.abs() + self.bounds.y2.abs() + self.start.abs() + prior.baseline.abs() + pitch.abs())
        };
        prior.last_pitch.is_some_and(continuous) && self.first_pitch.is_some_and(continuous)
    }

    fn aligned_with(&self, prior: &Self) -> bool {
        let width_change = prior.marker.len() != self.marker.len();
        !(self.possible_year && prior.possible_year)
            && self.aligned(prior.bounds.x, self.bounds.x)
            && (self.aligned(prior.body_x, self.body_x) || (width_change && self.aligned(prior.space, self.space)))
            && (self.aligned(prior.bottom, self.bounds.y2) || self.same_pitch(prior))
    }

    fn increasing_hanging_numbers(&self, prior: &Self) -> bool {
        let number = |block: &Self| block.marker.strip_suffix('.')?.parse::<u32>().ok();
        matches!((number(prior), number(self)), (Some(a), Some(b)) if b > a)
            && self.same_pitch(prior)
    }
}

pub(crate) fn numbered_prefixes<'a>(
    paragraphs: impl ExactSizeIterator<Item = (
        &'a ParagraphFinderParagraph,
        impl Iterator<Item = Option<(&'a BoundingBox, &'a [ParagraphFinderCharacter])>>,
    )>,
) -> Vec<Option<(Range<usize>, FormulaProtectionReason)>> {
    use FormulaProtectionReason::{ListMarker, NumberedPrefix};
    let mut prefixes = vec![None; paragraphs.len()];
    let mut preceding: Option<(&RenderScope, bool, ListBlock, Range<usize>)> = None;
    for (index, (paragraph, mut lines)) in paragraphs.enumerate() {
        let previous = preceding.take();
        let ParagraphOrigin::DocumentText { raw_layout_label, .. } = paragraph.origin() else { continue };
        let native = lh::is_list_item(Some(raw_layout_label));
        let heading = matches!(raw_layout_label.as_str(), "title" | "paragraph_title");
        if !native && !heading && !body_label(raw_layout_label) {
            continue;
        }
        let Some((&bounds, chars)) = lines.next().flatten() else { continue };
        let text = text_chars(chars);
        let first = Row::from_line(bounds, chars, &text);
        let Some(range) = first.marker_range.clone() else { continue };
        if native {
            prefixes[index] = Some((range.clone(), ListMarker));
        }
        if *paragraph.vertical() || *paragraph.ocr_state() == babeldoc_ir::ParagraphOcrState::InvisibleMetadataSkip {
            continue;
        }
        let Some(rest) = lines.collect::<Option<Vec<_>>>() else { continue };
        let texts = rest.iter().map(|(_, glyphs)| text_chars(glyphs)).collect::<Vec<_>>();
        let mut rows = Vec::with_capacity(rest.len() + 1);
        rows.push(first);
        for ((bounds, chars), text) in rest.into_iter().zip(&texts) {
            rows.push(Row::from_line(*bounds, chars, text));
        }
        let Some(block) = ListBlock::from_rows(&rows, heading || native) else { continue };
        if heading && block.marker.ends_with('.') {
            prefixes[index] = Some((range.clone(), NumberedPrefix));
        }
        let eligible = body_label(raw_layout_label) || raw_layout_label == "paragraph_title";
        if let Some((scope, prior_eligible, prior, prior_range)) = previous
            && scope == paragraph.scope() && block.aligned_with(&prior)
        {
            let consecutive = follows(&prior.marker, &block.marker);
            if consecutive && eligible && prior_eligible && block.list_pair(&prior) {
                prefixes[index - 1] = Some((prior_range, ListMarker));
                prefixes[index] = Some((range.clone(), ListMarker));
            } else if block.marker.ends_with('.') && (consecutive || block.increasing_hanging_numbers(&prior)) {
                let number = |range: Range<usize>| {
                    if consecutive { range } else { range.start..range.end - 1 }
                };
                prefixes[index - 1].get_or_insert((number(prior_range), NumberedPrefix));
                prefixes[index].get_or_insert((number(range.clone()), NumberedPrefix));
            }
        }
        preceding = Some((paragraph.scope(), eligible, block, range));
    }
    prefixes
}

pub(super) fn split_lists(
    paragraphs: Vec<WorkingParagraph>,
    ids: &mut dyn DebugIdSource,
) -> Result<Vec<WorkingParagraph>, StageError> {
    let mut paragraphs_out: Vec<WorkingParagraph> = Vec::with_capacity(paragraphs.len());
    let mut numbered: Option<ListBlock> = None;
    for mut paragraph in paragraphs {
        let preceding = numbered.take();
        let native_list = lh::is_list_item(Some(&paragraph.raw_layout_label));
        let body_layout = body_label(&paragraph.raw_layout_label);
        if paragraph.vertical || !(native_list || body_layout) || paragraph.lines.is_empty() {
            paragraphs_out.push(paragraph);
            continue;
        }
        let texts = paragraph
            .lines
            .iter()
            .map(|line| text_chars(line.characters()))
            .collect::<Vec<_>>();
        let rows = paragraph
            .lines
            .iter()
            .zip(&texts)
            .map(|(line, text)| Row::from_line(*line.bounding_box(), line.characters(), text))
            .collect::<Vec<_>>();
        if body_layout && let Some(mut block) = ListBlock::from_rows(&rows, false) {
            block.introduced = block.unpunctuated_line && paragraphs_out.last().is_some_and(|previous| {
                previous.scope == paragraph.scope && block.introduced_by(previous)
            });
            if let Some(prior) = preceding
                && let Some(previous) = paragraphs_out.last_mut()
                && previous.scope == paragraph.scope
                && follows(&prior.marker, &block.marker) && block.aligned_with(&prior)
                && (block.list_pair(&prior) || (prior.introduced && block.unpunctuated_line))
            {
                block.introduced = prior.introduced;
                previous.raw_layout_label = "list_item".into();
                paragraph.raw_layout_label = "list_item".into();
            }
            numbered = Some(block);
            paragraphs_out.push(paragraph);
            continue;
        }
        let items = list_items(&rows, native_list);
        if items.is_empty() {
            paragraphs_out.push(paragraph);
            continue;
        }
        let mut lines = std::mem::take(&mut paragraph.lines).into_iter();
        let mut offset = 0;
        let mut emit = |end: usize, list: bool| -> Result<(), StageError> {
            if end == offset {
                return Ok(());
            }
            let mut part = paragraph.clone();
            if offset > 0 {
                part.debug_id = id(ids)?;
            }
            if list && !native_list {
                part.raw_layout_label = "list_item".into();
            } else if !list && native_list {
                part.raw_layout_label = "text".into();
            }
            part.unicode = None;
            part.lines = lines.by_ref().take(end - offset).collect();
            part.update(false)?;
            paragraphs_out.push(part);
            offset = end;
            Ok(())
        };
        for item in items {
            emit(item.start, false)?;
            emit(item.end, true)?;
        }
        emit(rows.len(), false)?;
    }
    Ok(paragraphs_out)
}

#[cfg(test)]
mod tests {
    use super::super::masthead_tests::row_at;
    use super::*;

    struct Ids(u8);
    impl DebugIdSource for Ids {
        fn next_id(&mut self) -> Result<String, StageError> {
            self.0 += 1;
            Ok(format!("Test{}", self.0))
        }
    }

    fn split(label: &str, rows: &[(&str, f64, f64)]) -> Vec<WorkingParagraph> {
        let p = WorkingParagraph {
            layout_id: LayoutId(7),
            raw_layout_label: label.into(),
            debug_id: "ABCDE".into(),
            direct_chars: vec![],
            lines: rows
                .iter()
                .map(|&(s, x, y)| row_at(s, "", y, x, 0.5))
                .collect(),
            bounding_box: None,
            scope: RenderScope::PageMainStream,
            unicode: None,
            vertical: false,
            first_line_indent: false,
            render_order: None,
        };
        split_lists(vec![p], &mut Ids(0)).unwrap()
    }

    fn separate_paragraph(first: &str, x: f64, y: f64, indent: f64) -> WorkingParagraph {
        WorkingParagraph {
            layout_id: LayoutId(13),
            raw_layout_label: "plain text".into(),
            debug_id: first.into(),
            direct_chars: vec![],
            lines: vec![
                row_at(first, "", y, x, 0.5),
                row_at("over the input domain.", "", y - 1.2, x + indent, 0.5),
            ],
            bounding_box: None,
            scope: RenderScope::PageMainStream,
            unicode: None,
            vertical: false,
            first_line_indent: false,
            render_order: None,
        }
    }

    #[test]
    fn consecutive_numbered_paragraphs_keep_their_lines_and_complete_markers() {
        let first = separate_paragraph("1. We would like the composed NTK", 10., 60., 1.5);
        let mut second = separate_paragraph("2. We would like to control the bandwidth", 10., 57.4, 1.5);
        second.layout_id = LayoutId(12);
        let source = vec![first, second];
        let parts = split_lists(source.clone(), &mut Ids(0)).unwrap();
        assert_eq!(parts.len(), source.len());
        for ((part, original), marker) in parts.iter().zip(&source).zip(["1.", "2."]) {
            assert_eq!(part.raw_layout_label, "list_item");
            assert_eq!(part.layout_id, original.layout_id);
            assert_eq!(part.debug_id, original.debug_id);
            assert_eq!(part.lines, original.lines);
            let text = paragraph_text(part);
            assert_eq!(&text[list_marker_range(&text).unwrap()], marker);
        }
    }

    #[test]
    fn consecutive_fullwidth_markers_keep_their_printed_form() {
        let input = ["１． First item", "２． Second item", "３． Third item"];
        let paragraphs = input.iter().enumerate()
            .map(|(i, text)| separate_paragraph(text, 10., 60. - i as f64 * 2.4, 3.5))
            .collect();
        let parts = split_lists(paragraphs, &mut Ids(0)).unwrap();
        assert_eq!(parts.len(), input.len());
        for (part, expected) in parts.iter().zip(["１．", "２．", "３．"]) {
            assert_eq!(part.raw_layout_label, "list_item");
            let text = paragraph_text(part);
            assert_eq!(&text[list_marker_range(&text).unwrap()], expected);
        }
    }

    #[test]
    fn separate_numbers_require_consecutive_aligned_body_paragraphs() {
        for (left, right, label, x, y, indent) in [
            ("1. First item", "3. Third item", "text", 10., 57.6, 1.5),
            ("1. First item", "2. Second item", "text", 90., 57.6, 1.5),
            ("1. First item", "2. Second item", "text", 10., 56.4, 1.5),
            ("1. First item", "2. Second item", "text", 10., 57.3, 1.5),
            ("1. First item", "2. Second item", "text", 10., 57.6, 0.),
            ("1. First item", "2. Second item", "text", 10., 57.6, 2.5),
            ("1. Introduction", "2. Methods", "title", 10., 57.6, 1.5),
            ("1.1 Introduction", "1.2 Methods", "text", 10., 57.6, 2.),
            ("1.1. Introduction", "1.2. Methods", "text", 10., 57.6, 2.5),
            ("1.25 nm measured", "2.25 nm measured", "text", 10., 57.6, 2.5),
            ("1. First note", "2. Second note", "footnote", 10., 57.6, 1.5),
            ("1. x = y", "2. y = z", "text", 10., 57.6, 1.5),
            ("(1) Estimate f", "(2) Estimate g", "text", 10., 57.6, 2.),
        ] {
            let mut first = separate_paragraph(left, 10., 60., indent);
            let mut second = separate_paragraph(right, x, y, indent);
            first.raw_layout_label = label.into();
            second.raw_layout_label = label.into();
            let parts = split_lists(vec![first, second], &mut Ids(0)).unwrap();
            assert_eq!(parts.len(), 2);
            assert!(parts.iter().all(|p| p.raw_layout_label == label), "{left} {right} {x} {y} {indent}");
        }
    }

    #[test]
    fn intervening_text_and_raised_footnotes_break_a_numbered_run() {
        let first = separate_paragraph("1. First item", 10., 60., 1.5);
        let second = separate_paragraph("2. Second item", 10., 57.6, 1.5);
        let middle = separate_paragraph("Other text", 90., 60., 0.);
        let mut raised = second.clone();
        let digit = &mut raised.lines[0].characters_mut()[0];
        digit.set_bounding_box(BoundingBox { y: 58.1, ..*digit.bounding_box() });
        for input in [vec![first.clone(), middle, second], vec![first, raised]] {
            let parts = split_lists(input, &mut Ids(0)).unwrap();
            assert!(parts.iter().all(|p| p.raw_layout_label == "plain text"));
        }
    }

    fn single_line(text: &str, x: f64, y: f64) -> WorkingParagraph {
        let mut item = separate_paragraph(text, x, y, 0.);
        item.lines.truncate(1);
        item
    }

    #[test]
    fn separate_single_lines_need_a_sequence_of_complete_sentences() {
        for (first, second, expected) in [
            ("7. Close the windows.", "8. Lock the doors.", "list_item"),
            ("7. Check the volume!", "8. Is the tank full?", "list_item"),
            ("7. Thermal exchange", "8. Air pressure", "plain text"),
            ("7. Check the filter.", "8. Air pressure", "plain text"),
            ("7. Check the filter.", "9. Lock the doors.", "plain text"),
            ("7.5 ml per cup.", "8.5 ml per cup.", "plain text"),
            ("7. p = q.", "8. q = r.", "plain text"),
        ] {
            let source = vec![single_line(first, 30., 42.), single_line(second, 30., 40.7)];
            let parts = split_lists(source.clone(), &mut Ids(0)).unwrap();
            assert_eq!(parts.len(), 2);
            for (part, original) in parts.iter().zip(&source) {
                assert_eq!(part.raw_layout_label, expected, "{first} {second}");
                assert_eq!(part.lines, original.lines);
            }
        }
    }

    #[test]
    fn complete_single_lines_join_adjacent_hanging_items() {
        let source = vec![
            single_line("35. Inspect the trays.", 14., 61.),
            separate_paragraph("36. Record the changes", 14., 59.7, 2.),
            single_line("37. Reset the counter.", 14., 57.2),
        ];
        let parts = split_lists(source, &mut Ids(0)).unwrap();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|p| p.raw_layout_label == "list_item"));
    }

    #[test]
    fn parallel_unpunctuated_headings_lack_sentence_evidence() {
        for (left, right, expected) in [
            ("4. Overview of tides", "5. Overview of wind", "plain text"),
            ("4. Collect the readings", "5. Compare the readings", "list_item"),
        ] {
            let mut first = separate_paragraph(left, 24., 45., 1.5);
            let mut second = separate_paragraph(right, 24., 42.6, 1.5);
            first.lines[1] = row_at("in spring", "", 43.8, 25.5, 0.5);
            second.lines[1] = row_at("in autumn", "", 41.4, 25.5, 0.5);
            let parts = split_lists(vec![first, second], &mut Ids(0)).unwrap();
            assert!(parts.iter().all(|p| p.raw_layout_label == expected), "{left} {right}");
        }
    }

    #[test]
    fn translated_numbered_rows_keep_the_same_gap_boundary() {
        for y in [90., 600., -240.] {
            for (gap, expected) in [(0.4499, "list_item"), (0.45, "list_item"), (0.4501, "plain text")] {
                let first = separate_paragraph("6. Estimate demand", 24., y, 1.5);
                let second = separate_paragraph("7. Update the forecast", 24., y - 1.2 - 1. - gap, 1.5);
                let parts = split_lists(vec![first, second], &mut Ids(0)).unwrap();
                assert!(parts.iter().all(|p| p.raw_layout_label == expected), "{y} {gap}");
            }
        }
    }

    #[test]
    fn neighboring_columns_and_changing_digit_widths_have_distinct_gaps() {
        for (x, indent, expected) in [(13., 2., "list_item"), (28., 2., "plain text"), (13., 3., "plain text")] {
            let first = separate_paragraph("9. Weigh the powder", 13., 73., 1.5);
            let second = separate_paragraph("10. Store the vials", x, 70.6, indent);
            let parts = split_lists(vec![first, second], &mut Ids(0)).unwrap();
            assert!(parts.iter().all(|p| p.raw_layout_label == expected));
        }
    }

    #[test]
    fn a_common_line_pitch_can_continue_across_separate_text_boxes() {
        for (step, expected) in [(1.6, "list_item"), (1.9, "plain text")] {
            let mut first = separate_paragraph("6. Attach the plate", 18., 75., 1.5);
            first.lines[1] = row_at("to the frame.", "", 73.4, 19.5, 0.5);
            let mut second = separate_paragraph("7. Remove the cover", 18., 73.4 - step, 1.5);
            second.lines[1] = row_at("from the switch.", "", 71.8 - step, 19.5, 0.5);
            let parts = split_lists(vec![first, second], &mut Ids(0)).unwrap();
            assert!(parts.iter().all(|p| p.raw_layout_label == expected));
        }
    }

    #[test]
    fn numeric_values_and_assignments_remain_body_text() {
        for (first, second) in [
            ("2019. Prices rose.", "2020. Prices fell."),
            ("14. 25 kg of iron.", "15. 75 kg of tin."),
            ("1. distance = velocity times time.", "2. energy = power times time."),
        ] {
            let paragraphs = vec![single_line(first, 25., 56.), single_line(second, 25., 54.8)];
            let parts = split_lists(paragraphs, &mut Ids(0)).unwrap();
            assert!(parts.iter().all(|p| p.raw_layout_label == "plain text"));
        }
    }

    #[test]
    fn repeated_bullets_in_separate_boxes_keep_their_layout_boundaries() {
        for bullet in ["•", "●"] {
            let first = single_line(&format!("{bullet} Select the lens."), 28., 52.);
            let second = single_line(&format!("{bullet} Set the focus."), 28., 50.8);
            let parts = split_lists(vec![first, second], &mut Ids(0)).unwrap();
            assert!(parts.iter().all(|p| p.raw_layout_label == "list_item"));
        }
    }

    #[test]
    fn a_detached_lead_can_introduce_a_tight_run_of_short_steps() {
        for (x, y, label) in [(18., 85., "list_item"), (38., 85., "plain text"), (18., 81.2, "plain text")] {
            let parts = split_lists(vec![
                single_line("Field work", x, y),
                single_line("3. Gather seeds", 18., 80.),
                single_line("4. Fill containers", 18., 78.7),
                single_line("5. Label boxes", 18., 77.4),
            ], &mut Ids(0)).unwrap();
            assert_eq!(parts[0].raw_layout_label, "plain text");
            assert!(parts[1..].iter().all(|p| p.raw_layout_label == label));
        }
    }

    #[test]
    fn numbered_outline_entries_keep_their_heading_role_in_a_tight_run() {
        let mut source = vec![
            single_line("Field work", 18., 85.),
            single_line("3. Gather seeds", 18., 80.),
            single_line("4. Fill containers", 18., 78.7),
        ];
        identify_numbered_headings(&mut source, &["3.Gatherseeds".into(), "4.Fillcontainers".into()].into());
        let parts = split_lists(source, &mut Ids(0)).unwrap();
        assert_eq!(parts[0].raw_layout_label, "plain text");
        assert!(parts[1..].iter().all(|p| p.raw_layout_label == "paragraph_title"));
    }

    #[test]
    fn marker_byte_ranges_exclude_padding_and_the_first_word() {
        for (source, label) in [
            ("  (iv) Inspect the output", "(iv)"),
            ("　【三】说明", "【三】"),
            ("（ｂ）中文", "（ｂ）"),
            ("３．２．４　数据", "３．２．４"),
            ("十一、标记", "十一、"),
            ("②结果", "②"),
            ("[A] Read", "[A]"),
            ("☞ Compare", "☞"),
            ("Ⅲ. Sample", "Ⅲ."),
            ("１）测试", "１）"),
            ("[1]Inspect", "[1]"),
            ("①Inspect", "①"),
            ("•Inspect", "•"),
            ("(a)Inspect", "(a)"),
            ("(1)5 nm is required", "(1)"),
            ("①5 nm is required", "①"),
            ("２）６个样本", "２）"),
        ] {
            let range = list_marker_range(source).unwrap_or_else(|| panic!("{source}"));
            assert_eq!(&source[range], label);
        }
        for source in [
            "Introductory text",
            "  continuation",
            "一段正文",
            "(only) text",
            "(1)",
            "Fig. 3",
            "3.14mm",
            "e.g. study",
            "U.S. authors",
            "-0.2 mm",
            "−0.2 mm",
            "  1.25 nm was measured.",
            "[1, 2] result",
        ] {
            assert_eq!(list_marker_range(source), None, "{source}");
        }
    }

    #[test]
    fn multiline_norms_are_not_list_items() {
        let rows = [
            ("By the triangle inequality,", 10., 6.),
            ("∥choosing∥ the minimum gives ∥u∥ ≤", 10., 4.8),
            ("∥v∥ for every admissible value.", 10., 3.6),
        ];
        let paragraphs = split("plain text", &rows);
        assert_eq!(paragraphs.len(), 1);
        assert_eq!(paragraphs[0].raw_layout_label, "plain text");
        assert_eq!(paragraphs[0].lines.len(), rows.len());
        for (text, expected) in [("∥∥q∥∥ is a norm", None), ("∥w∥ is a norm", None),
            ("• Estimate ∥v∥", Some("•")), ("(a) Estimate ∥v∥", Some("(a)"))] {
            assert_eq!(list_marker_range(text).map(|range| &text[range]), expected);
        }
    }

    #[test]
    fn preserve_indented_prose_following_completed_items() {
        for (first, second, prose) in [
            (
                "A. First step.",
                "B. Second step.",
                "An independent paragraph.",
            ),
            ("(a)Inspect.", "(b)Verify.", "Another paragraph."),
            ("•第一项。", "•第二项。", "这是下一段。"),
            ("1) Mix.", "2) Test.", "2025 was a turning point."),
            ("1) Mix.", "2) Test.", "“Independent paragraph.”"),
            ("1) Mix.", "2) Test.", "lowercase text in the next paragraph."),
        ] {
            let parts = split(
                "text",
                &[
                    ("Steps:", 10., 60.),
                    (first, 10., 58.8),
                    (second, 10., 57.6),
                    (prose, 11., 56.4),
                ],
            );
            assert_eq!(parts.len(), 4, "{first}, {second}");
            assert_eq!(parts[1].raw_layout_label, "list_item");
            assert_eq!(parts[2].raw_layout_label, "list_item");
            assert_eq!(parts[3].raw_layout_label, "text");
            assert_eq!(paragraph_text(&parts[3]), prose);
        }
    }

    #[test]
    fn split_native_and_inferred_items_at_the_same_boundaries() {
        let rows = [
            ("(1)5 nm is sufficient", 20., 60.),
            ("for calibration.", 21.5, 58.8),
            ("(2)6 nm is required", 20., 57.6),
            ("An independent paragraph.", 21., 56.4),
        ];
        for (label, expected_item) in [
            ("text", "list_item"),
            ("list_item", "list_item"),
            ("list_item_hybrid", "list_item_hybrid"),
        ] {
            let parts = split(label, &rows);
            assert_eq!(parts.len(), 3, "{label}");
            assert_eq!(parts[0].raw_layout_label, expected_item);
            assert_eq!(paragraph_text(&parts[0]), "(1)5 nm is sufficient for calibration.");
            assert_eq!(parts[1].raw_layout_label, expected_item);
            assert_eq!(paragraph_text(&parts[1]), rows[2].0);
            assert_eq!(parts[2].raw_layout_label, "text");
            assert_eq!(paragraph_text(&parts[2]), rows[3].0);
        }
    }

    #[test]
    fn complete_lettered_steps_do_not_require_an_introductory_line() {
        for (label, first, second) in [
            ("text", "A. Prepare samples.", "B. Record results."),
            ("text", "A. Measure the input", "B. Record the result"),
            ("text", "A. Prepare samples", "B. Record results"),
            ("list_item", "A. Measure length", "B. Record length"),
        ] {
            let parts = split(label, &[(first, 10., 60.), (second, 10., 58.8)]);
            assert_eq!(parts.len(), 2);
            assert!(parts.iter().all(|part| part.raw_layout_label == "list_item"));
        }
    }

    #[test]
    fn aligned_sentences_between_markers_stay_with_their_item() {
        let rows = [
            ("(a) Prepare samples.", 10., 60.),
            ("Wait for ten minutes.", 12., 58.8),
            ("(b) Record results.", 10., 57.6),
            ("Repeat twice.", 12., 56.4),
        ];
        let parts = split("text", &rows);
        assert_eq!(paragraph_text(&parts[0]), "(a) Prepare samples. Wait for ten minutes.");
        assert_eq!(parts[2].raw_layout_label, "text");
        let native = split("list_item", &rows);
        assert_eq!(paragraph_text(&native[1]), "(b) Record results. Repeat twice.");
    }

    #[test]
    fn recognize_local_runs_with_distinct_notations_and_preserve_surrounding_prose() {
        for (first, second) in [
            ("(i) First", "(ii) Next"),
            ("IV. Start", "V. Stop"),
            ("[9] Start", "[10] Stop"),
            ("[A] Start", "[B] Stop"),
            ("2.4.1 Prepare", "2.4.2 Measure"),
            ("A.1) Start", "A.2) Stop"),
            ("①第一步", "②第二步"),
            ("⑴范围", "⑵方式"),
            ("ⅲ 方法", "ⅳ 分析"),
            ("（一）范围", "（二）方式"),
            ("九、方法", "十、分析"),
            ("［１］选择", "［２］确认"),
            ("ａ．选择", "ｂ．确认"),
            ("☞ Alpha", "☞ Beta"),
            ("— Alpha", "— Beta"),
            ("◆第一项", "◆第二项"),
            ("A. Alpha", "B. Beta"),
            ("\u{f0d8} Alpha", "\u{f0d8} Beta"),
        ] {
            let input = [
                ("Body text.", 10., 60.),
                (first, 12., 58.8),
                (second, 12., 57.6),
                ("Separate prose.", 10., 56.4),
                ("a) Collect", 10., 55.2),
                ("b) Verify", 10., 54.),
                ("A final sentence.", 10., 52.8),
            ];
            let parts = split("paragraph", &input);
            assert_eq!(parts.len(), input.len(), "{first}, {second}");
            for (i, part) in parts.iter().enumerate() {
                assert_eq!(paragraph_text(part), input[i].0);
                assert_eq!(
                    part.raw_layout_label,
                    if matches!(i, 1 | 2 | 4 | 5) {
                        "list_item"
                    } else {
                        "paragraph"
                    }
                );
            }
        }
    }

    #[test]
    fn require_repeated_hanging_indent_for_unmarked_items() {
        let mut rows = [
            ("Available choices:", 10., 60.),
            ("Prepare calibrated samples", 10., 58.8),
            ("in advance.", 12., 57.6),
            ("Select measured values", 10., 56.4),
            ("with care.", 12., 55.2),
            ("End of instructions.", 12., 54.),
        ];
        let parts = split("text", &rows);
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[1].raw_layout_label, "list_item");
        assert_eq!(parts[2].raw_layout_label, "list_item");
        assert_eq!(paragraph_text(&parts[3]), "End of instructions.");
        assert_eq!(
            paragraph_text(&parts[1]),
            "Prepare calibrated samples in advance."
        );
        assert_eq!(list_marker_range(&paragraph_text(&parts[1])), None);
        rows[4].1 = 10.;
        assert_eq!(split("text", &rows).len(), 1);
        let affiliations = [
            ("1 Center of Engineering,", 10., 58.8),
            ("University in City One", 11.5, 57.6),
            ("2 School of Mathematics,", 10., 56.4),
            ("University in City Two", 11.5, 55.2),
        ];
        assert_eq!(split("text", &affiliations).len(), 1);
    }

    #[test]
    fn independent_runs_in_two_columns_do_not_share_a_continuation() {
        let rows = [
            ("(1) First", 10., 58.8),
            ("(2) Second", 10., 57.6),
            ("outside the list", 90., 60.),
            ("(a) Local", 90., 58.8),
            ("(b) Other", 90., 57.6),
            ("new paragraph", 90., 53.8),
        ];
        let parts = split("text", &rows);
        assert_eq!(parts.len(), rows.len());
        assert_eq!(parts[2].raw_layout_label, "text");
        assert_eq!(parts[5].raw_layout_label, "text");
        for (part, (text, _, _)) in parts.iter().zip(rows) {
            assert_eq!(paragraph_text(part), text);
        }
    }

    #[test]
    fn dates_do_not_turn_instructions_into_references() {
        let steps = [
            ("[3] Compare the 2022 and 2023 results.", 10., 50.),
            ("[4] In 2024, repeat the experiment.", 10., 48.8),
        ];
        let parts = split("text", &steps);
        assert_eq!(parts.len(), 2);
        for (part, (original, ..)) in parts.iter().zip(steps) {
            assert_eq!(part.raw_layout_label, "list_item");
            assert_eq!(paragraph_text(part), original);
        }
        let references = [
            ("[3] Doe, A. (2023). Results.", 10., 50.),
            ("[4] Roe, B. (2024). Experiments.", 10., 48.8),
        ];
        assert_eq!(split("text", &references).len(), 1);
    }

    #[test]
    fn keep_formulas_citations_mismatched_prefixes_and_unrelated_sentences_intact() {
        for (first, second) in [
            ("(1) x = y", "(2) y = z"),
            ("(a) = x + y", "(b) = y + z"),
            ("[1] Doe, A. (2021). Study", "[2] Roe, B. (2022). Analysis"),
            ("1.2 Analysis", "2.3 Conclusion"),
            ("1.25 nm", "1.26 nm"),
            ("1.25 nm was measured.", "1.26 nm was recorded."),
            ("(a) Text", "[b] Next"),
            ("– First", "◆ Second"),
            ("An ordinary paragraph.", "A second ordinary paragraph."),
            ("A. Smith reports", "B. Jones reports"),
        ] {
            assert_eq!(
                split("text", &[(first, 10., 50.), (second, 10., 48.8)]).len(),
                1,
                "{first}, {second}"
            );
        }
    }

    #[test]
    fn aligned_lists_keep_their_markers_and_indented_continuations() {
        for (first, second) in [
            ("(a) Find", "(b) Save"),
            ("a) Find", "b) Save"),
            ("(9) Find", "(10) Save"),
            ("9. Find", "10. Save"),
            ("11) Find", "12) Save"),
            ("• Find", "• Save"),
        ] {
            let parts = split(
                "plain text",
                &[
                    ("Steps", 10., 54.),
                    (first, 10., 52.8),
                    ("the sample", 12., 51.6),
                    (second, 10.1, 50.4),
                    ("the result", 12., 49.2),
                ],
            );
            assert_eq!(parts.len(), 3, "{first}, {second}");
            assert_eq!(parts[0].raw_layout_label, "plain text");
            assert_eq!(parts[0].debug_id, "ABCDE");
            assert_eq!(paragraph_text(&parts[0]), "Steps");
            assert_eq!(paragraph_text(&parts[1]), format!("{first} the sample"));
            assert_eq!(paragraph_text(&parts[2]), format!("{second} the result"));
            assert!(
                parts[1..]
                    .iter()
                    .all(|p| p.raw_layout_label == "list_item" && p.layout_id == LayoutId(7))
            );
            assert_ne!(parts[1].debug_id, parts[2].debug_id);
            assert!(parts[1].bounding_box.unwrap().y > parts[2].bounding_box.unwrap().y2);
        }
    }

    #[test]
    fn ignore_inline_markers_mixed_styles_out_of_order_rows_and_neighboring_columns() {
        for (first, second, x, y) in [
            ("(a) Alpha (b) Beta", "continued", 10., 48.8),
            ("(a) Alpha", "b) Beta", 10., 48.8),
            ("1. Alpha", "2) Beta", 10., 48.8),
            ("1. Alpha", "3. Beta", 10., 48.8),
            ("(b) Beta", "(a) Alpha", 10., 48.8),
            ("a) Alpha", "b) Beta", 10., 50.),
            ("a) Alpha", "b) Beta", 10.1, 49.9),
            ("a) Alpha", "b) Beta", 10., 51.2),
            ("a) Alpha", "b) Beta", 92., 48.8),
            ("1.25 m", "2.55 m", 10., 48.8),
        ] {
            let parts = split("text", &[(first, 10., 50.), (second, x, y)]);
            assert_eq!(parts.len(), 1, "{first}, {second} at {x}, {y}");
            assert_eq!(parts[0].lines.len(), 2);
            assert_eq!(parts[0].raw_layout_label, "text");
        }
    }

    #[test]
    fn keep_captions_references_and_cross_column_continuations_in_their_own_layouts() {
        for label in [
            "reference_entry:3:0",
            "reference",
            "figure_caption",
            "cross_column_body:2",
        ] {
            let parts = split(label, &[("1. Alpha", 10., 50.), ("2. Beta", 10., 48.8)]);
            assert_eq!(parts.len(), 1, "{label}");
            assert_eq!(parts[0].raw_layout_label, label);
        }
        let parts = split(
            "plain text",
            &[
                ("1. Alpha", 10., 50.),
                ("unrelated column", 100., 48.8),
                ("2. Beta", 10., 47.6),
            ],
        );
        assert_eq!(parts.len(), 1);
    }
}
