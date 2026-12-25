use super::ordinary::{Job, PageFontMaps};
use babeldoc_ir::{
    PageNumber, StyleId, StylesAndFormulasIrDocument, StylesAndFormulasIrPage,
    StylesAndFormulasParagraph, StylesAndFormulasParagraphContent,
    StylesAndFormulasStyledSourceText,
};
use babeldoc_pipeline_stages::{
    font_mapper::{FontMapper, SourceFontStyle},
    shared::layout_helper::{default_line_spacing, is_cjk_target},
    translation::{
        ordinary::{InputPlaceholder, TranslateInput},
        pagination::{FragmentSpace, PaginationError, ProtectedSpan, paginate},
        passage::{AcceptedItem, PassageItem, has_translated_content},
    },
};
use std::{collections::HashMap, ops::Range};

struct Fragment<'doc> {
    page: &'doc StylesAndFormulasIrPage,
    paragraph: &'doc StylesAndFormulasParagraph,
    body_style: StyleId,
    input: &'doc TranslateInput,
}

pub(super) struct PassageMeasure<'doc> {
    mapper: &'doc FontMapper,
    fragments: Vec<Fragment<'doc>>,
    fonts: HashMap<PageNumber, PageFontMaps>,
    line_skip: f64,
}

impl<'doc> PassageMeasure<'doc> {
    pub(super) fn new(
        document: &'doc StylesAndFormulasIrDocument,
        mapper: &'doc FontMapper,
        jobs: &'doc [Job],
        lang: &str,
    ) -> Self {
        let mut fonts = HashMap::new();
        let fragments = jobs
            .iter()
            .map(|job| {
                let page = &document.pages()[job.page];
                let paragraph = &page.paragraphs()[job.paragraph];
                fonts
                    .entry(*page.page_number())
                    .or_insert_with(|| PageFontMaps::new(page, document.fonts()));
                Fragment {
                    page,
                    paragraph,
                    input: job.input.as_ref().expect("planned passage input"),
                    body_style: paragraph.style().expect("passage prose has a body style"),
                }
            })
            .collect();
        Self {
            mapper,
            fragments,
            fonts,
            line_skip: default_line_spacing(is_cjk_target(lang)),
        }
    }

    fn context_width(
        &self,
        items: &[PassageItem],
        accepted: &[Option<AcceptedItem>],
        fragment: usize,
        ids: Range<usize>,
    ) -> f64 {
        let mut width = 0.;
        for id in ids {
            let item = &items[id];
            let Some(owner) = item
                .sources
                .iter()
                .position(|source| source.fragment == fragment)
            else {
                continue;
            };
            let glyphs = |text: &str| {
                text.chars()
                    .map(|character| self.glyph(fragment, character))
                    .sum::<f64>()
            };
            if let Some(accepted) = &accepted[id]
                && !accepted.pieces.is_empty()
            {
                let range = &accepted.pieces[owner];
                let mut cursor = range.start;
                for (span, index) in &accepted.markers {
                    if !range.contains(&span.start) {
                        continue;
                    }
                    width += glyphs(&accepted.text[cursor..span.start]);
                    width += self.marker(
                        item.sources[item.owner(*index)].fragment,
                        &item.input.placeholders[*index],
                        &accepted.text[span.clone()],
                    );
                    cursor = span.end;
                }
                width += glyphs(&accepted.text[cursor..range.end]);
            } else {
                let input = item.source_input(owner, self.fragments[fragment].input);
                width += glyphs(&input.unmarked_text(&input.text));
                for marker in &input.placeholders {
                    if let InputPlaceholder::Formula(formula) = marker {
                        width += self.marker(fragment, marker, &formula.token);
                    }
                }
            }
        }
        width
    }

    pub(super) fn paginate(
        &self,
        items: &[PassageItem],
        accepted: &[Option<AcceptedItem>],
        id: usize,
        can_move: impl Fn(usize, usize) -> bool,
    ) -> Result<Vec<Range<usize>>, PaginationError> {
        let item = &items[id];
        let reply = accepted[id].as_ref().expect("accepted passage");
        let spans = reply
            .markers
            .iter()
            .map(|(range, index)| {
                let owner = item.owner(*index);
                let fragment = item.sources[owner].fragment;
                ProtectedSpan {
                    ends_paragraph: item.input.placeholders[*index].is_display(),
                    translated: has_translated_content(
                        &item.input.placeholders[*index],
                        &reply.text[range.clone()],
                    ),
                    range: range.clone(),
                    owner,
                    width: self.marker(
                        fragment,
                        &item.input.placeholders[*index],
                        &reply.text[range.clone()],
                    ),
                }
            })
            .collect::<Vec<_>>();
        let spaces = item
            .sources
            .iter()
            .enumerate()
            .map(|(owner, source)| {
                let fragment = source.fragment;
                let original = item.source_input(owner, self.fragments[fragment].input);
                let weight = original
                    .unmarked_text(&original.text)
                    .trim()
                    .chars()
                    .count()
                    + source.markers.len();
                let prefix = self.context_width(items, accepted, fragment, 0..id);
                let suffix = self.context_width(items, accepted, fragment, id + 1..items.len());
                let requires_text = source.covers_paragraph(self.fragments[fragment].input);
                self.space(fragment, weight as f64, prefix, suffix, requires_text)
            })
            .collect::<Vec<_>>();
        let measure = |owner: usize, character| {
            self.glyph(item.sources[owner].fragment, character)
        };
        let original = paginate(&reply.text, &spaces, &spans, measure);
        // The two-fragment recovery below may move inline objects between
        // pages, but never across an intervening displayed equation.
        if original.is_ok() || spaces.len() != 2
            || spans.iter().any(|span| span.owner == 0 && span.ends_paragraph)
        {
            return original;
        }
        let mut boundaries = (0..=spans.len()).collect::<Vec<_>>();
        boundaries.sort_by_key(|&boundary| {
            spans.iter().enumerate().filter(|(position, span)| {
                span.owner != usize::from(*position >= boundary)
            }).count()
        });
        for boundary in boundaries {
            let mut assigned = spans.clone();
            let compatible = assigned.iter_mut().enumerate().all(|(position, span)| {
                let target = usize::from(position >= boundary);
                if target == span.owner {
                    return true;
                }
                span.owner = target;
                can_move(reply.markers[position].1, target)
            });
            if compatible && let Ok(pieces) = paginate(&reply.text, &spaces, &assigned, measure) {
                return Ok(pieces);
            }
        }
        original
    }

    fn space(
        &self,
        fragment: usize,
        source_weight: f64,
        prefix_width: f64,
        suffix_width: f64,
        requires_text: bool,
    ) -> FragmentSpace {
        let source = &self.fragments[fragment];
        let area = source
            .paragraph
            .bounding_box()
            .expect("passage paragraph has a layout box");
        let size = source
            .page
            .styles()
            .get(source.body_style)
            .font_size
            .expect("body font size");
        let line_height = size * self.line_skip;
        let indent = if *source.paragraph.first_line_indent() {
            self.mapper.base_font().char_lengths("你", size)[0] * 2.
        } else {
            0.
        };
        FragmentSpace {
            requires_text,
            width: area.x2 - area.x,
            height: area.y2 - area.y + line_height - size,
            line_height,
            source_weight,
            prefix_width: prefix_width + indent,
            suffix_width,
        }
    }

    fn font(&self, source: &Fragment<'doc>, style: StyleId) -> (SourceFontStyle, f64) {
        let fonts = self.fonts[source.page.page_number()].for_scope(source.paragraph.scope());
        let style = source.page.styles().get(style);
        let key = style
            .font_key
            .as_deref()
            .expect("passage text has a source font");
        (fonts[key], style.font_size.expect("passage font size"))
    }

    fn width(&self, font: SourceFontStyle, size: f64, character: char) -> f64 {
        if character == '\n' {
            return 0.;
        }
        self.mapper.map(font, character).map_or(0., |face| {
            face.char_lengths(character.encode_utf8(&mut [0; 4]), size)[0]
        })
    }

    fn glyph(&self, fragment: usize, character: char) -> f64 {
        let source = &self.fragments[fragment];
        let (font, size) = self.font(source, source.body_style);
        self.width(font, size, character)
    }

    fn marker(&self, fragment: usize, placeholder: &InputPlaceholder, marked_text: &str) -> f64 {
        let source = &self.fragments[fragment];
        let content = source.paragraph.content();
        match placeholder {
            InputPlaceholder::Formula(marker) => content[marker.composition_range.clone()].iter()
                .map(|part| match part {
                    StylesAndFormulasParagraphContent::Formula { id } => {
                        let formula = source.page.formulas().get(*id);
                        formula.bounding_box.x2 - formula.bounding_box.x + formula.x_offset.max(0.)
                    }
                    StylesAndFormulasParagraphContent::StyledSourceText { value } => source_width(value),
                }).sum(),
            InputPlaceholder::Rich(marker) => {
                let StylesAndFormulasParagraphContent::StyledSourceText { value } =
                    &content[marker.composition_index]
                else {
                    unreachable!("rich text refers to a styled source run");
                };
                let text = &marked_text[marker.left.len()..marked_text.len() - marker.right.len()];
                if marker.matches_source(text) {
                    return source_width(value);
                }
                let (font, size) = self.font(source, *value.style());
                text.chars()
                    .map(|character| self.width(font, size, character))
                    .sum()
            }
        }
    }
}

fn source_width(value: &StylesAndFormulasStyledSourceText) -> f64 {
    value
        .characters()
        .iter()
        .map(|character| {
            let bounds = character.bounding_box();
            bounds.x2 - bounds.x
        })
        .sum()
}
