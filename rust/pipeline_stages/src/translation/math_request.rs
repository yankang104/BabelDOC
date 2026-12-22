use super::cross_references::{equation_mentions, is_equation_label};
use super::math_context::{
    collect_symbols, explains_equation, introduces_equation, normalize_label, numbered_references,
};
use super::ordinary::{InputPlaceholder, OutputError, TranslateInput};
use super::passage::{PassageItem, SourceRange};
use super::token_count::count_tokens;
use serde_json::{Value, json};
use std::borrow::Cow;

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
            let mut scope = PassageMath::from_part(input, item, position, part);
            if let Some(references) = context["equations"].as_array() {
                for equation in references {
                    if !whole && !scope.includes(equation["label"].as_str().unwrap()) {
                        continue;
                    }
                    for line in equation["lines"].as_array().unwrap() {
                        collect_symbols(line.as_str().unwrap(), &mut scope.symbols);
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

    pub fn shorten_copy_errors(&mut self, input: &TranslateInput, reply: &str) -> bool {
        if reply.trim().is_empty() {
            return false;
        }
        let mut expressions = serde_json::Map::new();
        for placeholder in &input.placeholders {
            let InputPlaceholder::Formula(formula) = placeholder else {
                continue;
            };
            let Some((_, marked)) = formula.token.split_once(':') else {
                continue;
            };
            let value = marked.strip_suffix('}').unwrap();
            if !complex_expression(value) || reply.matches(&formula.token).count() == 1 {
                continue;
            }
            let key = format!("v{}", formula.id);
            self.text = self.text.replace(&formula.token, &format!("{{{key}}}"));
            expressions.insert(key, Value::String(value.into()));
        }
        if expressions.is_empty() {
            return false;
        }
        self.context.get_or_insert_with(|| json!({}))["inline"] = Value::Object(expressions);
        true
    }

    pub fn encode_reply(&self, reply: &str) -> String {
        let mut encoded = reply.to_owned();
        if let Some(context) = &self.context
            && let Some(inline) = context["inline"].as_object()
        {
            for (key, value) in inline {
                let original = format!("{{{}:{}}}", &key[1..], value.as_str().unwrap());
                encoded = encoded.replace(&original, &format!("{{{key}}}"));
            }
        }
        encoded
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
                    let value = formula
                        .token
                        .split_once(':')
                        .map_or(formula.source_chars.as_str(), |(_, marked)| {
                            marked.strip_suffix('}').unwrap()
                        });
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

pub fn context_tokens(context: Option<&Value>) -> usize {
    context.map_or(0, |context| {
        let serialized = serde_json::to_string_pretty(context).unwrap();
        count_tokens(&format!("\"math_context\": {serialized}"))
    })
}

#[derive(Default)]
pub struct ReadOnlyMath {
    expressions: Vec<String>,
}

impl ReadOnlyMath {
    pub fn restore_single<'reply>(
        input: &TranslateInput,
        reply: &'reply str,
        context: Option<&Value>,
    ) -> Result<Cow<'reply, str>, OutputError> {
        Self::from_contexts(context).restore_reply(input, reply, context)
    }

    pub fn restore_reply<'reply>(
        &self,
        input: &TranslateInput,
        reply: &'reply str,
        context: Option<&Value>,
    ) -> Result<Cow<'reply, str>, OutputError> {
        let mut restored = Cow::Borrowed(reply);
        if let Some(context) = context
            && let Some(inline) = context["inline"].as_object()
        {
            for (key, value) in inline {
                let marker = format!("{{{key}}}");
                match reply.matches(&marker).count() {
                    0 => return Err(OutputError::MissingFormula),
                    1 => (),
                    _ => return Err(OutputError::DuplicateMarker),
                }
                let token = format!("{{{}:{}}}", &key[1..], value.as_str().unwrap());
                restored = Cow::Owned(restored.replace(&marker, &token));
            }
        }
        self.check(input, &restored)?;
        Ok(restored)
    }

    pub fn from_contexts<'context>(contexts: impl IntoIterator<Item = &'context Value>) -> Self {
        let mut expressions = Vec::new();
        for context in contexts {
            if let Some(equations) = context["equations"].as_array() {
                for equation in equations {
                    for line in equation["lines"].as_array().unwrap() {
                        expressions.push(without_spaces(line.as_str().unwrap()));
                    }
                }
            }
            if let Some(inline) = context["inline"].as_object() {
                for value in inline.values() {
                    expressions.push(without_spaces(value.as_str().unwrap()));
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
        if self.expressions.is_empty() {
            return Ok(());
        }
        let translated = without_spaces(&input.unmarked_text(reply));
        let source = std::cell::LazyCell::new(|| without_spaces(&input.unmarked_text(&input.text)));
        for expression in &self.expressions {
            let copies = translated.matches(expression).count();
            if copies > 0 && copies > source.matches(expression).count() {
                return Err(OutputError::CopiedMathContext);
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
    fn only_incorrect_complex_markers_switch_to_a_read_only_copy() {
        for expression in [
            "[u,v; w,z]",
            "(1+(x)/(y))/(p+q)",
            "∑_(i=1)^(N)x_(i)",
            "h(f(x),y)",
        ] {
            let original = format!("Compare {{1:{expression}}} and {{2:r(s(u))}}.");
            let input = with_markers(&original, &[expression, "r(s(u))"]);
            let context = json!({"variables":{"u":"initial speed"}});
            let mut request = MathRequest::new(&input, Some(context.clone()));
            assert!(!request.shorten_copy_errors(&input, ""));
            assert!(!request.shorten_copy_errors(&input, &original));
            assert_eq!(request.text, original);
            assert!(
                request.shorten_copy_errors(&input, "比较 {1:changed} 和 {2:r(s(u))}。"),
                "{expression}"
            );
            assert_eq!(request.text, "Compare {v1} and {2:r(s(u))}.");
            let updated = request.context.as_ref().unwrap();
            assert_eq!(updated["variables"], context["variables"]);
            assert_eq!(updated["inline"], json!({"v1":expression}));
            let restore =
                |reply| ReadOnlyMath::restore_single(&input, reply, request.context.as_ref());
            assert_eq!(restore("{v2}").unwrap_err(), OutputError::MissingFormula);
            assert_eq!(
                restore("{v1}{v1}").unwrap_err(),
                OutputError::DuplicateMarker
            );
            let repaired = "比较 {2:r(s(u))} 和 {v1}。";
            let restored = restore(repaired).unwrap();
            assert_eq!(
                restored,
                format!("比较 {{2:r(s(u))}} 和 {{1:{expression}}}。")
            );
            assert_eq!(request.encode_reply(&restored), repaired);
        }
        let input = with_markers("Use {1:0.950} if {2:x>0}.", &["0.950", "x>0"]);
        let mut request = MathRequest::new(&input, None);
        assert!(!request.shorten_copy_errors(&input, "若 {2:x<0}，则使用 {1:0.95}。"));
        assert_eq!(request.text, input.text);
        assert!(request.context.is_none());
    }

    #[test]
    fn read_only_fields_reject_extra_lines_but_keep_original_literals_and_markers() {
        let contexts = [
            json!({"equations":[{"label":"(2)","lines":["J = P/V", "Q = kR"]}]}),
            json!({"inline":{"v1":"h(f(x),y)"}, "variables":{"V":"voltage"}}),
        ];
        let read_only = ReadOnlyMath::from_contexts(&contexts);
        let input = with_markers("Check {1:h(f(x),y)} when Q = kR.", &["h(f(x),y)"]);
        let correct = "当 Q=kR 时，检查 {1:h(f(x),y)}。";
        assert_eq!(read_only.check(&input, correct), Ok(()));
        for extra in [
            "J=P / V",
            "Q = kR",
            "h(f(x), y)",
            "V = voltage",
            r#""V": "voltage""#,
        ] {
            assert_eq!(
                read_only.check(&input, &format!("{correct} {extra}")),
                Err(OutputError::CopiedMathContext)
            );
        }
    }

    #[test]
    fn split_sentences_scope_unparenthesized_equation_numbers_to_their_own_reference() {
        let first = with_markers("First calibrate. Using Eqn. {1:12}, we find", &["12"]);
        let second = with_markers("the result. Then stop.", &[]);
        let context = json!({"equations":[{"label":"(12)","lines":["G = kP"]}]});
        let items = plan_passage(&[&first, &second]);
        let references = items.iter().map(|item| MathRequest::for_passage(item, |index| {
            if index == 0 { (&first, Some(&context)) } else { (&second, None) }
        }).context).collect::<Vec<_>>();
        assert_eq!(references, [None, Some(context), None]);
    }

    #[test]
    fn passage_assigns_an_equation_and_its_definitions_only_to_the_referring_sentence() {
        let first = with_markers(
            "First use {1:W}. Using Equation {2:(7)}, we obtain",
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
            Some(json!({"equations":context["equations"],"variables":{"Q":"heat"}}))
        );
        assert!(requests[2].context.is_none());
    }

    #[test]
    fn a_split_explanation_keeps_only_the_adjacent_equation_and_its_own_references() {
        let first = with_markers(
            "Where {1:P} is the power. Using Equation {2:(6)}, we obtain",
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
            "Another result. The bound {1:(23)} also applies to",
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
        let second = with_markers("{1:(9)} for the pressure. Another sentence.", &["(9)"]);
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
