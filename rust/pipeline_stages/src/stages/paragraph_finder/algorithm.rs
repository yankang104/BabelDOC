//! Keep pseudocode structure when a layout detector returns an algorithm as prose.
use super::{WorkingParagraph, char_visual, id, is_body_layout_label, text_chars, union_boxes};
use super::super::paragraph_finder_inputs::DebugIdSource;
use crate::shared::layout_helper::CharacterLike;
use babeldoc_ir::ParagraphFinderLine;
use crate::StageError;
use regex::Regex;
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineKind {
    Header,
    Step,
    Control,
    Code,
    Continuation,
}

static HEADER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:input|data|output|hyperparameters?)\s*:").expect("algorithm header")
});
static NUMBERED: LazyLock<Regex> = LazyLock::new(|| {
    // A decimal point without a following space is not a numbered step.
    Regex::new(r"^\s*\d{1,3}(?:\s*[:)]\s*\S|\s*\.\s+\S|\s+[A-Z])")
        .expect("algorithm step")
});
static CONTROL: LazyLock<Regex> = LazyLock::new(|| {
    // A sentence beginning with “For”, “If” or “While” is not by itself
    // control flow. Require a loop binding, delimiter or explicit keyword.
    Regex::new(concat!(
        r"(?i)^\s*(?:for\s+(?:each\s+[^.!?]+|\w+\s+(?:in\b|∈).+)",
        r"|(?:if|while|for|else\s+if)\b.+(?:\bthen|\bdo|[:{])",
        r"|(?:else|repeat|end\s+(?:if|for|while|repeat))\s*[:{]?",
        r"|until\s+[^.!?]+)\s*$",
    ))
        .expect("algorithm control")
});
static COMMENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:,\s+|//\s*|#\s*)([A-Za-z]{3,}\s+[A-Za-z]{2,}.*)$")
        .expect("algorithm comment")
});

fn classify(text: &str, previous: Option<LineKind>) -> LineKind {
    if HEADER.is_match(text) { return LineKind::Header; }
    if NUMBERED.is_match(text) { return LineKind::Step; }
    if CONTROL.is_match(text) { return LineKind::Control; }
    if text.chars().any(|c| matches!(c, '=' | '←' | '→' | '<' | '>' | 'ˆ' | '^' | '˜' | '¯')) {
        return LineKind::Code;
    }
    // A new capitalized physical line after a control line usually starts the
    // loop body. Lowercase/unmarked lines stay with their preceding wrapped row.
    if previous == Some(LineKind::Control) && text.trim_start().chars().next().is_some_and(char::is_uppercase) {
        return LineKind::Step;
    }
    LineKind::Continuation
}

fn algorithm_shape(texts: &[String]) -> bool {
    let headers = texts.iter().filter(|text| HEADER.is_match(text)).count();
    let steps = texts.iter().filter(|text| NUMBERED.is_match(text)).count();
    let controls = texts.iter().filter(|text| CONTROL.is_match(text)).count();
    (steps >= 2 && (headers > 0 || controls > 0)) || (headers >= 2 && controls >= 2)
}

fn split_comment(
    line: &mut ParagraphFinderLine,
    text: &str,
) -> Result<Option<ParagraphFinderLine>, StageError> {
    let Some(capture) = COMMENT.captures(text).and_then(|m| m.get(1)) else { return Ok(None); };
    let mut offset = 0;
    let split = line.characters().iter().position(|ch| {
        let start = offset;
        offset += ch.char_unicode_cow().map_or(0, |s| s.len());
        start == capture.start()
    });
    let Some(index) = split.filter(|&index| index > 0) else { return Ok(None); };
    let suffix = line.characters_mut().split_off(index);
    line.set_bounding_box(union_boxes(&line.characters().iter().map(char_visual).collect::<Result<Vec<_>, _>>()?)?);
    let bounds = union_boxes(&suffix.iter().map(char_visual).collect::<Result<Vec<_>, _>>()?)?;
    Ok(Some(ParagraphFinderLine::new(bounds, suffix)))
}

pub(super) fn split(
    paragraphs: Vec<WorkingParagraph>,
    ids: &mut dyn DebugIdSource,
) -> Result<Vec<WorkingParagraph>, StageError> {
    let mut result = Vec::with_capacity(paragraphs.len());
    for mut paragraph in paragraphs {
        if paragraph.vertical || !is_body_layout_label(&paragraph.raw_layout_label) || paragraph.lines.len() < 4 {
            result.push(paragraph);
            continue;
        }
        let texts = paragraph.lines.iter().map(|line| text_chars(line.characters())).collect::<Vec<_>>();
        if !algorithm_shape(&texts) {
            result.push(paragraph);
            continue;
        }

        let lines = std::mem::take(&mut paragraph.lines);
        let mut groups: Vec<(&str, Vec<ParagraphFinderLine>)> = Vec::new();
        let mut accents = Vec::new();
        let mut previous = None;
        for (mut line, text) in lines.into_iter().zip(texts) {
            if text.chars().all(|c| c.is_whitespace() || matches!(c, 'ˆ' | '^' | '˜' | '¯')) {
                accents.push(line);
                continue;
            }
            let kind = classify(&text, previous);
            match kind {
                LineKind::Header | LineKind::Step => {
                    if !accents.is_empty() {
                        groups.push(("algorithm_code", std::mem::take(&mut accents)));
                    }
                    groups.push(("algorithm_step", vec![line]));
                }
                LineKind::Control => {
                    if !accents.is_empty() {
                        groups.push(("algorithm_code", std::mem::take(&mut accents)));
                    }
                    groups.push(("algorithm_code", vec![line]));
                }
                LineKind::Code => {
                    let comment = split_comment(&mut line, &text)?;
                    accents.push(line);
                    groups.push(("algorithm_code", std::mem::take(&mut accents)));
                    if let Some(comment) = comment { groups.push(("algorithm_comment", vec![comment])); }
                }
                LineKind::Continuation => {
                    if !accents.is_empty() {
                        accents.push(line);
                        groups.push(("algorithm_code", std::mem::take(&mut accents)));
                    } else if let Some((_, rows)) = groups.last_mut() { rows.push(line); }
                    else { groups.push(("algorithm_step", vec![line])); }
                }
            }
            previous = Some(kind);
        }
        if !accents.is_empty() { groups.push(("algorithm_code", accents)); }
        for (index, (label, rows)) in groups.into_iter().enumerate() {
            let mut part = paragraph.clone();
            if index > 0 { part.debug_id = id(ids)?; }
            part.raw_layout_label = label.into();
            part.lines = rows;
            part.update(false)?;
            result.push(part);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::masthead_tests::row;
    use babeldoc_ir::{BoundingBox, LayoutId, RenderScope};
    use super::super::super::paragraph_finder_inputs::RandomDebugIdSource;

    fn paragraph(lines: &[&str]) -> WorkingParagraph {
        let bounds = BoundingBox { x: 10., y: 10., x2: 300., y2: 200. };
        WorkingParagraph {
            debug_id: "ABCDE".into(), layout_id: LayoutId(2), raw_layout_label: "plain text".into(),
            direct_chars: Vec::new(),
            lines: lines.iter().enumerate().map(|(i, text)| row(text, "", 190. - i as f64 * 10.)).collect(),
            bounding_box: Some(bounds), scope: RenderScope::PageMainStream, unicode: None,
            vertical: false, first_line_indent: false, render_order: None,
        }
    }

    #[test]
    fn splits_unordered_input_data_output_and_nested_control_rows() {
        let p = paragraph(&[
            "Input: domain and basis", "Hyperparameters: batch size and bounds", "Output: trained model",
            "while model not converged do", "Sample a function", "for each training sample",
            "Sample coefficients", "if the function space is constrained then", "Project the sample",
            "end if", "Define the observations", "end for", "Train the model", "end while",
        ]);
        let mut ids = RandomDebugIdSource;
        let result = split(vec![p], &mut ids).unwrap();
        assert_eq!(result.len(), 14);
        assert_eq!(result[0].raw_layout_label, "algorithm_step");
        assert_eq!(result[3].raw_layout_label, "algorithm_code");
        assert_eq!(result[4].raw_layout_label, "algorithm_step");
        assert_eq!(result[7].raw_layout_label, "algorithm_code");
        assert_eq!(result[9].raw_layout_label, "algorithm_code");
        assert_eq!(result.iter().map(|p| p.lines.len()).sum::<usize>(), 14);
    }

    #[test]
    fn numbered_steps_keep_wrapped_continuations_and_code_comments_separate() {
        let p = paragraph(&[
            "Input: signal and threshold", "1: estimate the signal from samples", "using the measured basis",
            "2: evaluate the reconstruction", "for each candidate", "R = f(x), Predict optical response",
            "if error < threshold:", "return the estimate",
        ]);
        let mut ids = RandomDebugIdSource;
        let result = split(vec![p], &mut ids).unwrap();
        assert_eq!(result.len(), 7);
        assert_eq!(result[1].lines.len(), 2);
        assert_eq!(result[4].raw_layout_label, "algorithm_code");
        assert_eq!(result[5].raw_layout_label, "algorithm_comment");
    }

    #[test]
    fn ordinary_prose_and_numbered_prose_are_not_split_as_algorithms() {
        let mut ids = RandomDebugIdSource;
        for lines in [
            vec!["Input: the study begins", "The method is described", "Output: a conclusion", "The results follow"],
            vec!["1. The first result is stable", "2. The second result is consistent", "3. The final result is robust", "The discussion follows"],
            vec!["1. The first result is stable.", "For example, this is significant.", "2. The second result is robust.", "Further reading is available."],
            vec!["Input: signal", "1.234 volts", "2.456 volts", "This is the measured range."],
            vec!["1. Estimate the signal.", "If the response is small, report it.", "2. Measure the noise.", "While noisy, the reading remains valid."],
        ] {
            let result = split(vec![paragraph(&lines)], &mut ids).unwrap();
            assert_eq!(result.len(), 1);
        }
    }
}
