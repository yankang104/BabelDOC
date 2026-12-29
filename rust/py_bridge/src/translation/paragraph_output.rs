use babeldoc_ir::{
    ParagraphTranslationOutcome, PassthroughReason, StyleId, StylesAndFormulasCharacter,
    StylesAndFormulasParagraph, StylesAndFormulasParagraphContent, TranslationCharacter,
    TranslationParagraph, TranslationParagraphContent, TranslationPath,
    TranslationStyledUnicodeText,
};
use babeldoc_pipeline_stages::translation::ordinary::{
    self as ordinary_stage, OutputError, ParsedPart, build_passthrough_outcome,
    build_translated_outcome, classify_passthrough_reason,
};
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::{cell::RefCell, collections::{BTreeMap, HashMap}};
use babeldoc_pipeline_stages::translation::glossary::Glossary;
use super::ordinary::Job;

type Position = (usize, usize);

pub(super) struct ReadingReview {
    preceding: HashMap<Position, Position>,
    translations: RefCell<HashMap<Position, Vec<(String, String)>>>,
}

impl ReadingReview {
    pub(super) fn new(enabled: bool, jobs: &[Job]) -> Self {
        let mut preceding = HashMap::new();
        let mut previous = None;
        if enabled {
            for job in jobs.iter().filter(|j| j.eligible && j.preserved.is_none() && j.reading_text()) {
                let position = (job.page, job.paragraph);
                if let Some(prior) = previous.replace(position) {
                    preceding.insert(position, prior);
                }
            }
        }
        Self { preceding, translations: RefCell::new(HashMap::new()) }
    }

    pub(super) fn issue(
        &self,
        job: &Job,
        input: &ordinary_stage::TranslateInput,
        reply: &str,
        glossaries: &[Glossary],
    ) -> Option<OutputError> {
        let source = input.prose_with_boundaries(&input.text);
        let output = input.prose_with_boundaries(reply);
        if ordinary_stage::generated_loop(&source, &output) {
            return Some(OutputError::RepetitiveOutput);
        }
        if ordinary_stage::copied_prose(&source, &output, glossaries) {
            return Some(OutputError::UntranslatedProse);
        }
        if ordinary_stage::missing_member(&source, &output, glossaries) {
            return Some(OutputError::MissingMember);
        }
        if !ordinary_stage::english_prose(&source) {
            return None;
        }
        if ordinary_stage::incomplete_relation(&source, &output) {
            return Some(OutputError::IncompleteRelation);
        }
        if output.chars().filter(|c| matches!(c, '\u{3400}'..='\u{9fff}' | '\u{20000}'..='\u{323af}')).take(10).count() < 10 {
            return None;
        }
        let key = (job.page, job.paragraph);
        let source = source.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase();
        let target = output.chars().filter(|c| !c.is_whitespace()).collect::<String>();
        let mut translations = self.translations.borrow_mut();
        let duplicate = self.preceding.get(&key).and_then(|pos| translations.get(pos)).is_some_and(|prior| {
            prior.iter().any(|(_, translated)| target == *translated)
                && !prior.iter().any(|(original, _)| source == *original)
        });
        translations.entry(key).or_default().push((source, target));
        duplicate.then_some(OutputError::RepeatedTranslation)
    }
}

pub(super) struct ReplyOrder<T>(BTreeMap<(usize, usize, usize), Option<T>>);

impl<T> ReplyOrder<T> {
    pub(super) fn new() -> Self {
        Self(BTreeMap::new())
    }

    pub(super) fn expect(&mut self, index: usize, job: &Job) {
        self.0.insert((job.page, job.paragraph, index), None);
    }

    pub(super) fn receive(&mut self, index: usize, position: Position, value: T) {
        self.0.insert((position.0, position.1, index), Some(value));
    }

    pub(super) fn waiting_before(&self, job: &Job, index: usize) -> bool {
        self.0.first_key_value().is_some_and(|(key, reply)| {
            reply.is_none() && *key < (job.page, job.paragraph, index)
        })
    }

    pub(super) fn next(&mut self, draining: bool) -> Option<T> {
        while let Some(entry) = self.0.first_entry() {
            if entry.get().is_some() {
                return entry.remove();
            }
            if !draining {
                break;
            }
            entry.remove();
        }
        None
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }
}

#[test]
fn reading_parallel_late_first_sentence_holds_its_neighbours_until_review() {
    use super::ordinary::tests::reading_job;
    let first = reading_job(0, "plain text", "The signal is stable. The response is weak.");
    let mut next = reading_job(0, "plain text", "The second sample reacts.");
    next.paragraph += 1;
    let last = reading_job(1, "plain text", "The test is complete.");
    let mut replies = ReplyOrder::new();
    replies.expect(0, &first);
    replies.expect(1, &first);
    replies.expect(0, &next);
    replies.expect(0, &last);
    replies.receive(0, (last.page, last.paragraph), "last page");
    replies.receive(0, (next.page, next.paragraph), "next paragraph");
    replies.receive(1, (first.page, first.paragraph), "second");
    assert_eq!(replies.next(false), None);
    replies.receive(0, (first.page, first.paragraph), "first");
    assert_eq!(replies.next(false), Some("first"));
    assert_eq!(replies.next(false), Some("second"));
    replies.expect(1, &first);
    assert_eq!(replies.next(false), None);
    replies.receive(1, (first.page, first.paragraph), "corrected");
    assert_eq!(replies.next(false), Some("corrected"));
    assert_eq!(replies.next(false), Some("next paragraph"));
    assert_eq!(replies.next(false), Some("last page"));
    assert_eq!(replies.len(), 0);
}

pub(super) enum AppliedParagraph {
    Translated {
        content: Vec<TranslationParagraphContent>,
        text: String,
        outcome: ParagraphTranslationOutcome,
    },
    Passthrough(PassthroughReason),
}

impl AppliedParagraph {
    pub(super) fn send_draft(
        &self,
        sender: Option<&crate::production_stages::DraftSender>,
        page: usize,
        index: usize,
        src: &StylesAndFormulasParagraph,
    ) -> PyResult<bool> {
        let Self::Translated {
            content,
            text,
            outcome,
        } = self
        else {
            return Ok(false);
        };
        if let Some(sender) = sender {
            let draft = TranslationParagraph::new(
                src.link_destination_ids().clone(),
                *src.id(),
                src.origin().clone(),
                *src.bounding_box(),
                *src.style(),
                content.clone(),
                vec![],
                src.scope().clone(),
                Some(text.clone()),
                *src.vertical(),
                *src.first_line_indent(),
                *src.render_order(),
                *src.ocr_state(),
                *src.bg_rgb(),
                outcome.clone(),
            );
            sender
                .send((page, index, draft))
                .map_err(|_| PyRuntimeError::new_err("Draft typesetting worker stopped"))?;
        }
        Ok(true)
    }
}

type ParseFailure = (OutputError, Option<ordinary_stage::MeasurementDifference>);

pub(super) type ParsedOutput<'a> = Result<(std::borrow::Cow<'a, str>, Vec<ParsedPart>), ParseFailure>;

pub(super) fn apply_output(
    src_para: &StylesAndFormulasParagraph,
    input: &ordinary_stage::TranslateInput,
    text: Option<&str>,
    path: TranslationPath,
    slot: &mut ordinary_stage::ParagraphTracking,
) -> PyResult<(AppliedParagraph, Option<ParseFailure>)> {
    let parsed = text
        .ok_or((OutputError::InvalidReference, None))
        .and_then(|text| ordinary_stage::try_parse_output_detailed(input, text));
    apply_parsed_output(src_para, input, parsed, path, slot)
}

pub(super) fn apply_parsed_output(
    src_para: &StylesAndFormulasParagraph,
    input: &ordinary_stage::TranslateInput,
    parsed: ParsedOutput<'_>,
    path: TranslationPath,
    slot: &mut ordinary_stage::ParagraphTracking,
) -> PyResult<(AppliedParagraph, Option<ParseFailure>)> {
    let (text, parsed) = match parsed {
        Ok(value) => value,
        Err(failure) => {
            return Ok((
                AppliedParagraph::Passthrough(PassthroughReason::NoTranslatedText),
                Some(failure),
            ));
        }
    };
    let content =
        build_translated_paragraph_content(src_para.content(), *src_para.style(), parsed)?;
    slot.output = Some(text.to_string());
    if let Some(last) = slot.llm_translate_trackers.last_mut() {
        last.placeholder_full_match = true;
        if path == TranslationPath::Ordinary && !last.input.is_empty() {
            last.output = text.to_string();
        }
    }
    if let Some(issue) = ordinary_stage::unchanged_output(&input.text, &text) {
        return Ok((
            AppliedParagraph::Passthrough(PassthroughReason::ReturnedUnchanged),
            Some((issue, None)),
        ));
    }
    if let Some(reason) = classify_passthrough_reason(&content, path) {
        return Ok((
            AppliedParagraph::Passthrough(reason),
            Some((OutputError::NoTranslatedText, None)),
        ));
    }
    Ok((
        AppliedParagraph::Translated {
            outcome: build_translated_outcome(src_para.content(), &content, path),
            content,
            text: text.into_owned(),
        },
        None,
    ))
}

pub(super) fn materialize_applied_paragraph(
    mut src_para: StylesAndFormulasParagraph,
    applied: AppliedParagraph,
) -> TranslationParagraph {
    match applied {
        AppliedParagraph::Translated {
            content,
            text,
            outcome,
        } => {
            let source_content = sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
            let mut tr_para = src_para.into_translation(content, source_content, outcome);
            tr_para.set_unicode(Some(text));
            tr_para
        }
        AppliedParagraph::Passthrough(reason) => {
            let outcome = build_passthrough_outcome(src_para.content(), reason);
            let content = sf_content_to_tr_content(std::mem::take(src_para.content_mut()));
            src_para.into_translation(content, Vec::new(), outcome)
        }
    }
}

pub(super) fn sf_char_to_tr_char(ch: StylesAndFormulasCharacter) -> TranslationCharacter {
    let payload = ch.payload().clone().into_translation();
    ch.into_translation(payload)
}

pub(super) fn sf_content_to_tr_content(
    content: Vec<StylesAndFormulasParagraphContent>,
) -> Vec<TranslationParagraphContent> {
    content
        .into_iter()
        .map(|item| match item {
            StylesAndFormulasParagraphContent::Formula { id } => {
                TranslationParagraphContent::Formula { id }
            }
            StylesAndFormulasParagraphContent::StyledSourceText { mut value } => {
                let chars = std::mem::take(value.characters_mut())
                    .into_iter()
                    .map(sf_char_to_tr_char)
                    .collect();
                TranslationParagraphContent::StyledSourceText {
                    value: value.into_translation(chars),
                }
            }
        })
        .collect()
}

fn build_translated_paragraph_content(
    source_content: &[StylesAndFormulasParagraphContent],
    paragraph_style: Option<StyleId>,
    parsed: Vec<ParsedPart>,
) -> PyResult<Vec<TranslationParagraphContent>> {
    let mut compositions = Vec::with_capacity(parsed.len());
    for part in parsed {
        let composition = match part {
            ParsedPart::Text(value) => TranslationParagraphContent::TranslatedText {
                value: TranslationStyledUnicodeText::new(None, paragraph_style, value),
            },
            ParsedPart::Formula { composition_index } => {
                let source = source_content.get(composition_index).ok_or_else(|| {
                    PyRuntimeError::new_err("formula placeholder source disappeared")
                })?;
                match source {
                    StylesAndFormulasParagraphContent::Formula { id } => {
                        TranslationParagraphContent::Formula { id: *id }
                    }
                    StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                        TranslationParagraphContent::StyledSourceText {
                            value: value.clone().into_translation(
                                value
                                    .characters()
                                    .iter()
                                    .cloned()
                                    .map(sf_char_to_tr_char)
                                    .collect(),
                            ),
                        }
                    }
                }
            }
            ParsedPart::Rich {
                composition_index,
                text: value,
                matches_source,
            } => {
                let Some(StylesAndFormulasParagraphContent::StyledSourceText { value: rich }) =
                    source_content.get(composition_index)
                else {
                    return Err(PyRuntimeError::new_err(
                        "rich placeholder source disappeared",
                    ));
                };
                if !matches_source {
                    TranslationParagraphContent::TranslatedText {
                        value: TranslationStyledUnicodeText::new(
                            rich.characters()
                                .iter()
                                .find_map(|ch| ch.link_anchor_id().filter(|id| *id > 0)),
                            Some(*rich.style()),
                            value,
                        ),
                    }
                } else {
                    let chars = rich
                        .characters()
                        .iter()
                        .cloned()
                        .map(sf_char_to_tr_char)
                        .collect();
                    TranslationParagraphContent::StyledSourceText {
                        value: rich.clone().into_translation(chars),
                    }
                }
            }
        };
        compositions.push(composition);
    }
    Ok(compositions)
}
