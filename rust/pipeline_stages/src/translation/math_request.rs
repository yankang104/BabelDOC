use super::cross_references::{equation_mentions, is_equation_label};
use super::math_context::{
    collect_symbols, explains_equation, introduces_equation, normalize_label, numbered_references,
};
use super::ordinary::{InputPlaceholder, OutputError, TranslateInput};
use super::passage::{PassageItem, SourceRange};
use super::token_count::count_tokens;
use serde_json::Value;

pub struct MathRequest {
    pub text: String,
    pub context: Option<Value>,
}

impl MathRequest {
    pub fn new(input: &TranslateInput, context: Option<Value>) -> Self {
        Self {
            text: input.text.clone(),
            context,
        }
    }

    pub fn tokens(&self) -> usize {
        count_tokens(&self.text) + context_tokens(self.context.as_ref())
    }

    pub fn for_passage<'job>(
        item: &PassageItem,
        source: impl Fn(usize) -> (&'job TranslateInput, Option<&'job Value>),
    ) -> Self {
        let mut equations = Vec::new();
        let mut variables = serde_json::Map::new();
        for (position, part) in item.sources.iter().enumerate() {
            let (input, Some(context)) = source(part.fragment) else {
                continue;
            };
            let whole = part.covers_paragraph(input);
            let scope = PassageMath::from_part(input, item, position, part);
            if let Some(references) = context["equations"].as_array() {
                for equation in references {
                    if !whole && !scope.includes(equation["label"].as_str().unwrap()) {
                        continue;
                    }
                    if !equations.contains(equation) {
                        equations.push(equation.clone());
                    }
                }
            }
            if let Some(definitions) = context["variables"].as_object() {
                for (symbol, meaning) in definitions {
                    if whole || scope.symbols.contains(symbol) {
                        variables.insert(symbol.clone(), meaning.clone());
                    }
                }
            }
        }
        let mut context = serde_json::Map::new();
        if !equations.is_empty() {
            context.insert("equations".into(), Value::Array(equations));
        }
        if !variables.is_empty() {
            context.insert("variables".into(), Value::Object(variables));
        }
        Self::new(
            &item.input,
            (!context.is_empty()).then_some(Value::Object(context)),
        )
    }
}

#[derive(Default)]
struct PassageMath {
    symbols: Vec<String>,
    labels: Vec<String>,
    adjacent: bool,
    paragraph_labels: Vec<String>,
}

impl PassageMath {
    fn from_part(
        input: &TranslateInput,
        item: &PassageItem,
        position: usize,
        part: &SourceRange,
    ) -> Self {
        if part.covers_paragraph(input) {
            return Self::default();
        }
        let mut scope = Self::default();
        let mut prose = input.text[part.range.clone()].to_owned();
        for placeholder in &item.input.placeholders[part.markers.clone()] {
            match placeholder {
                InputPlaceholder::Formula(formula) => {
                    let inline = formula.inline_value();
                    let value = inline.as_deref().unwrap_or(&formula.source_chars);
                    collect_symbols(value, &mut scope.symbols);
                    prose = prose.replace(&formula.token, value);
                }
                InputPlaceholder::Rich(style) => {
                    prose = prose.replace(&style.left, "").replace(&style.right, "");
                }
            }
        }
        let labels = |source: &TranslateInput| {
            let visible = source.visible_text();
            let mut labels = equation_mentions(&visible, None)
                .into_iter()
                .map(|range| normalize_label(&visible[range]))
                .collect::<Vec<_>>();
            labels.extend(numbered_references(&visible).map(|(_, label)| label));
            for placeholder in &source.placeholders {
                if let InputPlaceholder::Formula(formula) = placeholder
                    && is_equation_label(&formula.source_chars)
                {
                    labels.push(normalize_label(&formula.source_chars));
                }
            }
            labels
        };
        scope.labels = labels(&item.input);
        scope.adjacent = (position == 0 && part.range.start == 0 && explains_equation(&prose))
            || (position + 1 == item.sources.len()
                && part.range.end == input.text.len()
                && introduces_equation(&prose));
        if scope.adjacent {
            scope.paragraph_labels = labels(input);
        }
        scope
    }

    fn includes(&self, label: &str) -> bool {
        self.labels.iter().any(|found| found == label)
            || self.adjacent && !self.paragraph_labels.iter().any(|found| found == label)
    }
}

pub(super) fn model_context(context: Option<&Value>) -> Option<Value> {
    let variables = context?.get("variables")?;
    Some(serde_json::json!({"variables": variables}))
}

pub fn context_tokens(context: Option<&Value>) -> usize {
    model_context(context).map_or(0, |context| {
        let serialized = serde_json::to_string_pretty(&context).unwrap();
        count_tokens(&format!("\"math_context\": {serialized}"))
    })
}

fn complex_expression(value: &str) -> bool {
    let mut depth = 0usize;
    let mut scripts = 0;
    for symbol in value.chars() {
        match symbol {
            '(' | '[' | '（' | '⟨' => depth += 1,
            ')' | ']' | '）' | '⟩' => depth = depth.saturating_sub(1),
            ';' if depth > 0 => return true,
            '^' | '_' => scripts += 1,
            '∑' | '∏' | '∫' | '∮' | '∬' | '∭' => return true,
            _ => (),
        }
        if depth > 1 || scripts > 1 {
            return true;
        }
    }
    value.contains("/(") && value.contains(")/")
}

#[derive(Default)]
pub struct ReadOnlyMath {
    expressions: Vec<String>,
}

impl ReadOnlyMath {
    pub fn from_contexts<'context>(contexts: impl IntoIterator<Item = &'context Value>) -> Self {
        let mut expressions = Vec::new();
        for context in contexts {
            if let Some(equations) = context["equations"].as_array() {
                for equation in equations {
                    for line in equation["lines"].as_array().unwrap() {
                        let value = without_spaces(line.as_str().unwrap());
                        // An empty line or a lone punctuation mark cannot prove
                        // that the model repeated a displayed equation.
                        if !value.trim_matches(['.', ',', ';', ':', '(', ')', '[', ']', '{', '}']).is_empty() {
                            expressions.push(value);
                        }
                    }
                }
            }
            if let Some(variables) = context["variables"].as_object() {
                for (symbol, definition) in variables {
                    expressions.push(without_spaces(&format!(
                        "{symbol}={}",
                        definition.as_str().unwrap()
                    )));
                    expressions.push(without_spaces(&format!("\"{symbol}\":{definition}")));
                }
            }
        }
        Self { expressions }
    }

    pub fn check(&self, input: &TranslateInput, reply: &str) -> Result<(), OutputError> {
        // Exclude only intact tokens. The output parser must see any changed value verbatim.
        let raw_reply = std::cell::LazyCell::new(|| input.unmarked_text(reply));
        let raw_source = std::cell::LazyCell::new(|| input.unmarked_text(&input.text));
        let translated = std::cell::LazyCell::new(|| without_spaces(&raw_reply));
        let source = std::cell::LazyCell::new(|| without_spaces(&raw_source));
        let copied = |expression: &str| {
            // A display row can be a single symbol or number. Match it as a
            // token before compacting whitespace, never inside UV, 12, etc.
            let identifier = |c: char| c.is_ascii_alphanumeric() || c == '_' || matches!(c, 'Α'..='Ω' | 'α'..='ω');
            if !expression.is_empty() && expression.chars().all(identifier) {
                let count = |text: &str| text.split(|c| !identifier(c)).filter(|word| *word == expression).count();
                return count(&raw_reply) > count(&raw_source);
            }
            let copies = translated.matches(expression).count();
            copies > 0 && copies > source.matches(expression).count()
        };
        if self.expressions.iter().any(|value| copied(value)) {
            return Err(OutputError::CopiedMathContext);
        }
        for marker in &input.placeholders {
            if let InputPlaceholder::Formula(formula) = marker
                && let Some(value) = formula.inline_value().as_deref()
                && complex_expression(value)
            {
                // A model can echo either the decoded math or the exact text it saw in the tag.
                let encoded = formula.encoded_inline_value();
                if copied(&without_spaces(value))
                    || encoded.is_some_and(|raw| raw != value && copied(&without_spaces(raw)))
                {
                    return Err(OutputError::DuplicateInlineValue);
                }
            }
        }
        Ok(())
    }
}

fn without_spaces(text: &str) -> String {
    text.chars()
        .filter(|glyph| !glyph.is_whitespace())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use crate::translation::ordinary::{inline_placeholder, prepare_translated_text};
    use crate::translation::passage::plan_passage;

    fn with_markers(text: &str, expressions: &[&str]) -> TranslateInput {
        let placeholders = expressions
            .iter()
            .enumerate()
            .map(|(index, value)| {
                InputPlaceholder::Formula(inline_placeholder(
                    "",
                    index as i64 + 1,
                    index,
                    value,
                    value,
                ))
            })
            .collect();
        prepare_translated_text(&[text.into()], placeholders, Vec::new())
    }

    #[test]
    fn intact_complex_markers_survive_reordering_but_changed_values_are_rejected() {
        for expression in ["[u,v; w,z]", "(1+(x)/(y))/(p+q)", "∑_(i=1)^(N)x_(i)", "h(f(x),y)"] {
            let original = format!(r#"Compare <f id="1">{expression}</f> and <f id="2">r(s(u))</f>."#);
            let input = with_markers(&original, &[expression, "r(s(u))"]);
            let parse = |reply: &str| super::super::ordinary::parse_output(&input, reply);
            assert!(parse(&format!(r#"比较 <f id="2">r(s(u))</f> 和 <f id="1">{expression}</f>。"#)).is_some());
            assert!(parse(r#"比较 <f id="1">changed</f> 和 <f id="2">r(s(u))</f>。"#).is_none());
            assert!(parse(r#"比较 {v1} 和 <f id="2">r(s(u))</f>。"#).is_none());
        }
    }

    #[test]
    fn changed_formula_value_cannot_be_repaired_by_matching_id() {
        let formula = inline_placeholder("", 7, 0, "2D", "2D");
        let input = prepare_translated_text(
            &[r#"The <f id="7">2D</f> box."#.into()],
            vec![InputPlaceholder::Formula(formula)],
            Vec::new(),
        );
        let reply = r#"<f id="7">2D</f>边界框。"#;
        let (output, parts) = super::super::ordinary::try_parse_output(&input, reply).unwrap();
        assert_eq!(output, reply);
        assert!(parts.contains(&super::super::ordinary::ParsedPart::Formula {
            composition_index: 0,
        }));
        for changed in [r#"<f id="7">二维</f>边界框。"#, "{7:2D}边界框。"] {
            assert!(super::super::ordinary::try_parse_output(&input, changed).is_err());
        }
    }

    #[test]
    fn isolated_display_symbols_do_not_match_inside_an_unrelated_word_or_quantity() {
        let contexts = [json!({"equations":[{"label":"(3)", "lines":["V", "2", "."]}]})];
        let guard = ReadOnlyMath::from_contexts(&contexts);
        let input = with_markers("The ultraviolet range has twelve bands.", &[]);
        assert_eq!(guard.check(&input, "UV has 12 bands. Further results follow."), Ok(()));
        assert_eq!(guard.check(&input, "检测到 UV 的频段。"), Ok(()));
        for extra in ["额外的 V。", "额外的 2。"] {
            assert_eq!(guard.check(&input, extra), Err(OutputError::CopiedMathContext));
        }
    }

    #[test]
    fn read_only_fields_reject_extra_lines_but_keep_original_literals_and_markers() {
        let contexts = [
            json!({"equations":[{"label":"(2)","lines":["J = P/V", "Q = kR"]}]}),
            json!({"variables":{"V":"voltage"}}),
        ];
        let read_only = ReadOnlyMath::from_contexts(&contexts);
        let input = with_markers(r#"Check <f id="1">h(f(x),y)</f> when Q = kR."#, &["h(f(x),y)"]);
        let correct = r#"当 Q=kR 时，检查 <f id="1">h(f(x),y)</f>。"#;
        assert_eq!(read_only.check(&input, correct), Ok(()));
        for extra in [
            "J=P / V",
            "Q = kR",
            "V = voltage",
            r#""V": "voltage""#,
        ] {
            assert_eq!(
                read_only.check(&input, &format!("{correct} {extra}")),
                Err(OutputError::CopiedMathContext)
            );
        }
        assert_eq!(
            ReadOnlyMath::default().check(&input, &format!("{correct} h(f(x), y)")),
            Err(OutputError::DuplicateInlineValue)
        );
        assert_eq!(
            read_only.check(&input, r#"当 Q=kR 时，检查 <f id="1">J=P/V</f>。"#),
            Err(OutputError::CopiedMathContext)
        );
    }

    #[test]
    fn escaped_math_is_checked_as_source_text_only_outside_intact_markers() {
        let original = r#"Use <f id="1">h(f(x)) &lt; y &amp; z</f>."#;
        let input = with_markers(original, &["h(f(x)) < y & z"]);
        let reply = r#"使用 <f id="1">h(f(x)) &lt; y &amp; z</f>。"#;
        let read_only = ReadOnlyMath::default();
        assert_eq!(read_only.check(&input, reply), Ok(()));
        for extra in ["h(f(x)) < y & z", "h(f(x)) &lt; y &amp; z"] {
            assert_eq!(
                read_only.check(&input, &format!("{reply} {extra}")),
                Err(OutputError::DuplicateInlineValue)
            );
        }
    }

    #[test]
    fn split_math_context_uses_decoded_symbols_without_tag_or_entity_names() {
        let first = with_markers(r#"Start. Compare <f id="1">P &lt; Q</f> with"#, &["P < Q"]);
        let second = with_markers("the threshold. Stop.", &[]);
        let context = json!({"variables":{
            "P":"power", "Q":"heat", "f":"frequency", "l":"length", "t":"time"
        }});
        let items = plan_passage(&[&first, &second]);
        let request = MathRequest::for_passage(&items[1], |index| match index {
            0 => (&first, Some(&context)),
            _ => (&second, None),
        });
        assert_eq!(request.context, Some(json!({"variables":{"P":"power", "Q":"heat"}})));
        assert_eq!(request.text, r#"Compare <f id="1">P &lt; Q</f> with the threshold."#);
    }

    #[test]
    fn split_sentences_scope_unparenthesized_equation_numbers_to_their_own_reference() {
        let first = with_markers(r#"First calibrate. Using Eqn. <f id="1">12</f>, we find"#, &["12"]);
        let second = with_markers("the result. Then stop.", &[]);
        let context = json!({"equations":[{"label":"(12)","lines":["G = kP"]}]});
        let items = plan_passage(&[&first, &second]);
        let references = items.iter().map(|item| MathRequest::for_passage(item, |index| {
            if index == 0 { (&first, Some(&context)) } else { (&second, None) }
        }).context).collect::<Vec<_>>();
        assert_eq!(references, [None, Some(context), None]);
    }

    #[test]
    fn passage_keeps_display_local_and_sends_only_definitions_used_in_prose() {
        let first = with_markers(
            r#"First use <f id="1">W</f>. Using Equation <f id="2">(7)</f>, we obtain"#,
            &["W", "(7)"],
        );
        let second = with_markers("the solution. We then stop.", &[]);
        let context = json!({"equations":[{"label":"(7)","lines":["Q = kR"]}],
                             "variables":{"W":"energy", "Q":"heat"}});
        let items = plan_passage(&[&first, &second]);
        let requests = items
            .iter()
            .map(|item| {
                MathRequest::for_passage(item, |index| match index {
                    0 => (&first, Some(&context)),
                    _ => (&second, None),
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(requests.len(), 3);
        assert_eq!(
            requests[0].context,
            Some(json!({"variables":{"W":"energy"}}))
        );
        assert_eq!(
            requests[1].context,
            Some(json!({"equations":context["equations"]}))
        );
        assert!(requests[2].context.is_none());
    }

    #[test]
    fn a_split_explanation_keeps_only_the_adjacent_equation_and_its_own_references() {
        let first = with_markers(
            r#"Where <f id="1">P</f> is the power. Using Equation <f id="2">(6)</f>, we obtain"#,
            &["P", "(6)"],
        );
        let second = with_markers("the pressure.", &[]);
        let context = json!({"equations":[{"label":"(6)","lines":["Q = kR"]},
                                         {"label":"(5)","lines":["P = JV"]}]});
        let items = plan_passage(&[&first, &second]);
        let requests = items
            .iter()
            .map(|item| {
                MathRequest::for_passage(item, |index| match index {
                    0 => (&first, Some(&context)),
                    _ => (&second, None),
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(
            requests[0].context,
            Some(json!({"equations":[context["equations"][1]]}))
        );
        assert_eq!(
            requests[1].context,
            Some(json!({"equations":[context["equations"][0]]}))
        );
    }

    #[test]
    fn a_linked_label_stays_with_its_sentence_when_the_paragraph_is_split() {
        let first = with_markers(
            r#"Another result. The bound <f id="1">(23)</f> also applies to"#,
            &["(23)"],
        );
        let next = with_markers("the solution. We then stop.", &[]);
        let context = json!({"equations":[{"label":"(23)","lines":["Q = kR"]}]});
        let items = plan_passage(&[&first, &next]);
        let contexts = items
            .iter()
            .map(|item| {
                MathRequest::for_passage(item, |index| match index {
                    0 => (&first, Some(&context)),
                    _ => (&next, None),
                })
                .context
            })
            .collect::<Vec<_>>();
        assert_eq!(contexts, [None, Some(context), None]);
    }

    #[test]
    fn split_equation_prefix_and_number_keep_their_context_in_the_joined_sentence() {
        let first = with_markers("First stop. We solve Eq.", &[]);
        let second = with_markers(r#"<f id="1">(9)</f> for the pressure. Another sentence."#, &["(9)"]);
        let context = json!({"equations":[{"label":"(9)","lines":["F = pA"]}]});
        let items = plan_passage(&[&first, &second]);
        let requests = items
            .iter()
            .map(|item| {
                MathRequest::for_passage(item, |index| match index {
                    0 => (&first, None),
                    _ => (&second, Some(&context)),
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(requests.len(), 3);
        assert!(requests[0].context.is_none());
        assert_eq!(requests[1].context, Some(context));
        assert!(requests[2].context.is_none());
    }
}
