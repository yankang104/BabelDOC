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
