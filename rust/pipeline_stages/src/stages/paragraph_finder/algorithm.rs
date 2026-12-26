//! Keep pseudocode structure when a layout detector returns an algorithm as prose.
use super::{WorkingParagraph, char_visual, id, is_body_layout_label, text_chars, union_boxes};
use super::super::paragraph_finder_inputs::DebugIdSource;
use crate::shared::layout_helper::CharacterLike;
use babeldoc_ir::{BoundingBox, ParagraphFinderLine};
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

const OPERATORS: [char; 15] = ['=', '<', '>', '≤', '≥', '≠', '≈', '∈', '∉', '←', '→', 'ˆ', '^', '˜', '¯'];

// Only the line itself can establish code. In particular, a comparison in
// a sentence is not a reason to hide that sentence from the translator.
fn is_expression(text: &str) -> bool {
    let Some((left, _)) = text.split_once(OPERATORS)
        else { return false; };
    let mut words = left.split_whitespace();
    let first = words.next().unwrap_or_default();
    // A single operand, a function call, or an arithmetic left-hand side.
    // Do not guess whether a multi-word label is a command or a parameter.
    !first.chars().all(char::is_alphabetic)
        || !words.next().is_some_and(|word| word.starts_with(char::is_alphanumeric))
}

fn unfinished_row(text: &str, bounds: BoundingBox, right_edge: Option<f64>, next: &str) -> bool {
    let text = text.trim_end();
    let open = text.matches(['(', '[', '{']).count() > text.matches([')', ']', '}']).count();
    if open || text.ends_with([',', ':', '-', '–', '/']) { return true; }
    // One lowercase glyph can be an article or a variable. Treat it as weak
    // wrap evidence only before a short phrase, never after an equation.
    let last = text.split_whitespace().next_back().unwrap_or_default();
    if text.contains(OPERATORS) || !last.chars().all(char::is_lowercase) { return false; }
    if last.chars().count() == 1 { return next.split_whitespace().nth(2).is_none(); }
    right_edge.is_some_and(|x| x - bounds.x2 <= 0.5 * (bounds.y2 - bounds.y))
}

fn classify(text: &str, previous: Option<LineKind>, starts_row: bool, after_sentence: bool) -> LineKind {
    if HEADER.is_match(text) { return LineKind::Header; }
    if NUMBERED.is_match(text) { return LineKind::Step; }
    if CONTROL.is_match(text) { return LineKind::Control; }
    if is_expression(text) { return LineKind::Code; }
    // Never attach unmarked prose to a protected line. For two prose rows,
    // retain hanging indents and physical wraps before starting a new step.
    if matches!(previous, None | Some(LineKind::Control | LineKind::Code))
        || starts_row && (after_sentence || text.trim_start().starts_with(char::is_uppercase))
    {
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
        let mut anchor = None;
        let mut prior_prose = None;
        let right_edge = paragraph.bounding_box.map(|b| b.x2);
        for (mut line, text) in lines.into_iter().zip(texts.iter().map(String::as_str)) {
            if text.chars().all(|c| c.is_whitespace() || matches!(c, 'ˆ' | '^' | '˜' | '¯')) {
                accents.push(line);
                continue;
            }
            // Keep the original left edge across hanging wraps and split comments.
            let aligned = anchor.is_some_and(|first: BoundingBox| {
                (line.bounding_box().x - first.x).abs() <= 0.4 * (first.y2 - first.y)
            });
            let unfinished = prior_prose.is_some_and(|(prior, bounds)| {
                unfinished_row(prior, bounds, right_edge, text)
            });
            let after_sentence = prior_prose.is_some_and(|(prior, _)| {
                prior.trim_end().ends_with(['.', '!', '?', ';'])
            });
            let kind = classify(text, previous, aligned && !unfinished, after_sentence);
            prior_prose = matches!(kind, LineKind::Header | LineKind::Step | LineKind::Continuation)
                .then_some((text, *line.bounding_box()));
            if kind != LineKind::Continuation { anchor = Some(*line.bounding_box()); }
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
                    let comment = split_comment(&mut line, text)?;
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
    use babeldoc_ir::{LayoutId, RenderScope};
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
        assert_eq!(result.len(), 8);
        assert_eq!(result[7].raw_layout_label, "algorithm_step");
        assert_eq!(result[1].lines.len(), 2);
        assert_eq!(result[4].raw_layout_label, "algorithm_code");
        assert_eq!(result[5].raw_layout_label, "algorithm_comment");
    }

    #[test]
    fn equation_instructions_are_independent_translatable_steps() {
        // The captured line has no space before the first norm glyph.
        let lines = [
            "Input: coefficients", "Output: samples", "for j=1 to nbatch do",
            "Sample normalization value αj ∼ N(rm, rσ2)",
            "Normalize g such that∥∥gj∥∥L2 = αj",
            "Choose λ so that f(λ) > 0", "end for",
        ];
        let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), lines.len());
        for (part, text) in result[3..6].iter().zip(&lines[3..6]) {
            assert_eq!(part.raw_layout_label, "algorithm_step", "{text}");
            assert_eq!(super::super::paragraph_text(part), *text);
        }
    }

    #[test]
    fn adjacent_sample_and_define_steps_keep_real_wrapped_lines() {
        let lines = [
            "Input: domain and basis", "Hyperparameters: batch size and standard",
            "deviation rσ2. The minimum and maximum number of basis functions to use Nl,Nh",
            "Output: Trained neural network Υ.", "for j=1 to nbatch do",
            "Sample Nh − Nl basis coefficients from a multi-normal distribution gj ∼ N (0, 1)",
            "Sample normalization value αj ∼ N(rm, rσ2)",
            "if F is not a vector space then", "Project gj onto F.", "end if",
            "Define YΩ as the set of {gj(xi)}Ni", "Define training sample as {YΩ,gj}",
            "end for",
        ];
        let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), lines.len() - 1);
        assert_eq!(super::super::paragraph_text(&result[1]), lines[1..3].join(" "));
        for i in [5, 6, 10, 11] {
            assert_eq!(result[i - 1].raw_layout_label, "algorithm_step");
            assert_eq!(super::super::paragraph_text(&result[i - 1]), lines[i]);
        }
    }

    #[test]
    fn instructions_preserve_assignments_control_comments_and_wrapped_prose() {
        let p = paragraph(&[
            "Input: values", "Output: scores", "while error > tolerance do",
            "Sample coefficients from a", "Gaussian distribution", "with unit variance",
            "Sample = f(x), Normalize the coefficients", "Define(x) ← y",
            "Normalize = g(x) // Compute the norm", "if score = target then",
            "R = f(x)", "end if", "end while",
        ]);
        let result = split(vec![p], &mut RandomDebugIdSource).unwrap();
        let rows = result[2..].iter().map(|p| (p.raw_layout_label.as_str(), super::super::paragraph_text(p)))
            .collect::<Vec<_>>();
        assert_eq!(rows, [
            ("algorithm_code", "while error > tolerance do".into()),
            ("algorithm_step", "Sample coefficients from a Gaussian distribution with unit variance".into()),
            ("algorithm_code", "Sample = f(x), ".into()),
            ("algorithm_comment", "Normalize the coefficients".into()),
            ("algorithm_code", "Define(x) ← y".into()),
            ("algorithm_code", "Normalize = g(x) // ".into()),
            ("algorithm_comment", "Compute the norm".into()),
            ("algorithm_code", "if score = target then".into()),
            ("algorithm_code", "R = f(x)".into()),
            ("algorithm_code", "end if".into()),
            ("algorithm_code", "end while".into()),
        ]);
    }

    #[test]
    fn hanging_indent_keeps_an_instruction_like_continuation() {
        let lines = [
            "Input: values", "Output: weights", "for each batch",
            "Compute the mean from the column named", "Sample weight in the input table",
            "Define the target weights", "end for",
        ];
        let mut p = paragraph(&lines);
        p.lines[4] = super::super::masthead_tests::row_at(lines[4], "", 150., 3., 1.);
        let result = split(vec![p], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), lines.len() - 1);
        assert_eq!(super::super::paragraph_text(&result[3]), lines[3..5].join(" "));
        assert_eq!(super::super::paragraph_text(&result[4]), lines[5]);
    }

    #[test]
    fn commented_assignment_does_not_capture_the_next_instruction() {
        let p = paragraph(&[
            "Input: values", "Output: weights", "for each batch",
            "subset_size = n // Choose the subset", "Choose λ so that f(λ) > 0", "end for",
        ]);
        let result = split(vec![p], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), 7);
        assert_eq!(result[3].raw_layout_label, "algorithm_code");
        assert_eq!(super::super::paragraph_text(&result[3]), "subset_size = n // ");
        assert_eq!(result[4].raw_layout_label, "algorithm_comment");
        assert_eq!(super::super::paragraph_text(&result[4]), "Choose the subset");
        assert_eq!(result[5].raw_layout_label, "algorithm_step");
        assert_eq!(super::super::paragraph_text(&result[5]), "Choose λ so that f(λ) > 0");
    }

    #[test]
    fn multiword_parameters_and_steps_keep_their_natural_language() {
        let p = paragraph(&[
            "Input: values", "Output: weights", "for each batch",
            "Sample size = n", "Update rate = 0.1", "Choose x satisfying A x = b", "end for",
        ]);
        let result = split(vec![p], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), 7);
        assert_eq!(result[3].raw_layout_label, "algorithm_step");
        assert_eq!(result[4].raw_layout_label, "algorithm_step");
        assert_eq!(result[5].raw_layout_label, "algorithm_step");
        assert_eq!(super::super::paragraph_text(&result[5]), "Choose x satisfying A x = b");
    }

    #[test]
    fn unfamiliar_instructions_use_row_shape_and_math_operands() {
        let lines = [
            "Input: observations", "Output: calibrated values", "for each interval",
            "Whiten the observed features", "Reconcile the measured offsets",
            "Enforce conservation ∑ᵢwᵢ = 1", "Recalibrate the residual r(t) = y(t) − b",
            "Rebalance the weights λ = 1/n", "Clip the tail probability p < ε",
            "end for",
        ];
        let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), lines.len());
        for (part, text) in result[3..8].iter().zip(&lines[3..8]) {
            assert_eq!(part.raw_layout_label, "algorithm_step", "{text}");
            assert_eq!(super::super::paragraph_text(part), *text);
        }
    }

    #[test]
    fn unfinished_prose_stays_together_across_capitalized_and_lowercase_wraps() {
        let lines = [
            "Input: values", "Output: weights", "for each batch",
            "Reweight observations (including", "Sample weights in the final column)",
            "using all reference points,", "Normalize the coordinates before averaging",
            "Accumulate the squared errors", "end for",
        ];
        let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), 6);
        assert_eq!(super::super::paragraph_text(&result[3]), lines[3..7].join(" "));
        assert_eq!(super::super::paragraph_text(&result[4]), lines[7]);
    }

    #[test]
    fn right_edge_wraps_do_not_turn_a_capitalized_phrase_into_a_step() {
        let lines = [
            "Input: values", "Output: weights", "for each batch",
            "Reconstruct the covariance using the calibrated", "Gaussian kernel from the pilot run",
            "Reweight the observations", "end for",
        ];
        let mut p = paragraph(&lines);
        p.update(false).unwrap();
        let result = split(vec![p], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), 6);
        assert_eq!(super::super::paragraph_text(&result[3]), lines[3..5].join(" "));
        assert_eq!(super::super::paragraph_text(&result[4]), lines[5]);
    }

    #[test]
    fn multiword_labels_are_separate_from_function_calls_and_code_comments() {
        let p = paragraph(&[
            "Input: samples", "Output: values", "for each batch",
            "Initial learning rate = 0.1", "Current batch size = N", "Forward(x, y) = x + y",
            "C = 0 // Rebalance the weights λ = 1/n", "W ← f(x)", "end for",
        ]);
        let result = split(vec![p], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), 10);
        for i in [3, 4] { assert_eq!(result[i].raw_layout_label, "algorithm_step"); }
        for i in [5, 6, 8, 9] {
            assert_eq!(result[i].raw_layout_label, "algorithm_code");
        }
        assert_eq!(result[7].raw_layout_label, "algorithm_comment");
        assert_eq!(super::super::paragraph_text(&result[7]), "Rebalance the weights λ = 1/n");
    }

    #[test]
    fn trailing_variables_do_not_join_independent_steps() {
        let lines = [
            "Input: observations", "Output: components", "for each batch",
            "Whiten the input x", "Reconstruct the observed features",
            "Recenter the vector μ", "Enforce the bound q < ε", "end for",
        ];
        let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), lines.len());
        assert!(result[3..7].iter().all(|p| p.raw_layout_label == "algorithm_step"));
    }

    #[test]
    fn comparison_steps_are_independent_of_identifier_length() {
        for instruction in [
            "Stop when e < 0.01", "Stop when error < 0.01", "Stop when loss < tolerance",
            "Halt once estimate > threshold", "pause whenever residual[k] <= noiseFloor",
            "Rescale until discrepancy_j ≥ upperBound", "abort once velocity <= minimumSpeed",
        ] {
            let lines = [
                "Input: observations", "Output: estimates", "for each batch",
                "Measure the deviation.", instruction, "end for",
            ];
            let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
            assert_eq!(result.len(), lines.len(), "{instruction}");
            assert_eq!(result[4].raw_layout_label, "algorithm_step", "{instruction}");
            assert_eq!(super::super::paragraph_text(&result[4]), instruction);
        }
    }

    #[test]
    fn a_short_action_can_introduce_an_inline_assignment() {
        for (instruction, output) in [
            ("Initialize x = 0", "Return x"), ("Rebase estimate = 0", "Emit estimate"),
            ("reset deviation[k] = 0", "report deviation[k]"), ("Seed y_i = 1", "Export y_i"),
        ] {
            let lines = [
                "Input: observations", "Output: estimates", "for each batch",
                instruction, "Recalculate the residuals.", output, "end for",
            ];
            let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
            assert_eq!(result.len(), lines.len(), "{instruction}, {output}");
            for i in [3, 5] {
                assert_eq!(result[i].raw_layout_label, "algorithm_step", "{}", lines[i]);
                assert_eq!(super::super::paragraph_text(&result[i]), lines[i]);
            }
        }
    }

    #[test]
    fn mentioning_a_label_in_the_output_header_does_not_change_its_role() {
        let p = paragraph(&[
            "Input: samples", "Output: estimate", "for each batch",
            "Bootstrap estimate = 0", "Update rate = 0.1", "end for",
        ]);
        let result = split(vec![p], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), 6);
        assert_eq!(result[3].raw_layout_label, "algorithm_step");
        assert_eq!(result[4].raw_layout_label, "algorithm_step");
    }

    #[test]
    fn sentence_boundaries_distinguish_lowercase_steps_from_wraps() {
        let lines = [
            "Input: observations", "Output: scores", "for each batch",
            "Record the highest score.", "record the lowest score.", "cache the percentile;",
            "report each deviation", "using every validation sample.", "emit q", "end for",
        ];
        let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), lines.len() - 1);
        for i in [3, 4, 5] {
            assert_eq!(super::super::paragraph_text(&result[i]), lines[i]);
        }
        assert_eq!(super::super::paragraph_text(&result[6]), lines[6..8].join(" "));
        assert_eq!(super::super::paragraph_text(&result[7]), lines[8]);
    }

    #[test]
    fn instructions_own_their_qualifying_clauses_and_do_not_depend_on_later_variable_mentions() {
        for instruction in [
            "Stop when loss < tolerance, otherwise continue.",
            "Break once drift > margin, then recompute the nearest point.",
            "Initialize counter = 0", "Initialize counter = 0.",
            "Seed accumulator = 0 before starting.", "Reset variance = 1 and repeat the sweep.",
            "set threshold = 7 for every other run.",
        ] {
            for next in ["Return the result.", "Return counter", "end for"] {
                let lines = ["Input: streams", "Output: observations", "for each sample",
                    "Measure the deviation.", instruction, next, "end for"];
                let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
                assert_eq!(result.len(), lines.len(), "{instruction} / {next}");
                assert_eq!(result[4].raw_layout_label, "algorithm_step", "{instruction} / {next}");
                assert_eq!(super::super::paragraph_text(&result[4]), instruction);
            }
        }
    }

    #[test]
    fn action_with_a_named_operand_can_open_a_sequence_of_steps() {
        let lines = ["Input: streams", "Output: observations", "for each sample",
            "Prime buffer = 0", "Read the next frame.", "end for"];
        let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result[3].raw_layout_label, "algorithm_step");
        assert_eq!(super::super::paragraph_text(&result[3]), lines[3]);
    }

    #[test]
    fn an_assignment_qualifier_is_prose_even_between_control_rows() {
        for action in ["Adjust duration = 1 during warmup", "Choose rate = 0.1 in each iteration."] {
            let lines = ["Input: streams", "Output: observations", "for each sample", action, "end for"];
            let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
            assert_eq!(result[3].raw_layout_label, "algorithm_step");
        }
    }

    #[test]
    fn control_or_code_cannot_swallow_a_lowercase_instruction() {
        let lines = ["Input: observations", "Output: estimates", "for each interval",
            "measure the current baseline.", "loss ≈ tolerance", "calculate a new baseline.",
            "sample ∈ pool", "return the estimate", "end for"];
        let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), lines.len());
        for i in [3, 5, 7] { assert_eq!(result[i].raw_layout_label, "algorithm_step"); }
        for i in [4, 6] { assert_eq!(result[i].raw_layout_label, "algorithm_code"); }
    }

    #[test]
    fn assignment_roles_do_not_depend_on_unrelated_neighbors() {
        for (text, role) in [
            ("Initialize counter = 0", "algorithm_step"), ("Initialize residual = 0.5", "algorithm_step"),
            ("Set count = 1", "algorithm_step"), ("Initialize residual = f(x)", "algorithm_step"),
            ("Update rate = 0.1", "algorithm_step"), ("Sample size = n", "algorithm_step"),
            ("R = f(x)", "algorithm_code"), ("Initial learning rate = 0.1", "algorithm_step"),
        ] {
            for prior in [None, Some("Measure the deviation."), Some("R = f(y)")] {
                for next in [None, Some("Save the result."), Some("q = h(x)")] {
                    let mut lines = vec!["Input: observations", "Output: estimates", "for each batch"];
                    lines.extend(prior);
                    let index = lines.len();
                    lines.push(text);
                    lines.extend(next);
                    lines.push("end for");
                    let parts = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
                    assert_eq!(parts.len(), lines.len(), "{lines:?}");
                    assert_eq!(parts[index].raw_layout_label, role, "{lines:?}");
                }
            }
        }
    }

    #[test]
    fn comparisons_and_assignments_without_prose_stay_protected() {
        let lines = [
            "Input: weights", "Output: scores", "for each batch", "R = f(x)",
            "sample_size = n", "update_rate = 0.1", "residual < tolerance",
            "residual + penalty < tolerance", "distance − offset = 0",
            "deviation[k] >= noiseFloor", "if loss < tolerance then", "end if", "end for",
        ];
        let result = split(vec![paragraph(&lines)], &mut RandomDebugIdSource).unwrap();
        assert_eq!(result.len(), lines.len());
        for (p, source) in result[2..].iter().zip(&lines[2..]) {
            assert_eq!(p.raw_layout_label, "algorithm_code", "{source}");
            assert_eq!(super::super::paragraph_text(p), *source);
        }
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
