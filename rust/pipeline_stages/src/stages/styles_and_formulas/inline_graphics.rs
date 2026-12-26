use super::{LocalComposition, LocalFormula, LocalParagraph, make_local_comp, union_boxes};
use crate::StageError;
use crate::shared::layout_helper::{is_fixed_artwork_layout, is_stencil_image, CharacterLike};
use babeldoc_ir::{
    BoundingBox, CurveKind, ParagraphFinderCharacter, ParagraphFinderCurve,
    ParagraphFinderFormInstance, ParagraphFinderIrPage, ParagraphOcrState, ParagraphOrigin,
    ParagraphSourceArtwork, RenderOrder, RenderScope, UnicodeDecodeStatus,
};
use std::collections::BTreeMap;

fn order(value: &RenderOrder) -> Option<i64> {
    match value {
        RenderOrder::Original { order, .. } => Some(*order),
        RenderOrder::OcrForeground { .. } => None,
    }
}

// Some captions draw one subscript as a small mask between the original
// Type 3 glyphs of a single quantity. Only take an uninterrupted sequence
// from the same line, with both geometric and paint-order evidence.
fn caption_script_range(
    glyphs: &[ParagraphFinderCharacter], scope: &RenderScope, mask: BoundingBox, paint: i64,
) -> Option<std::ops::Range<usize>> {
    let matches_cid = |ch: &ParagraphFinderCharacter, at| {
        !*ch.vertical() && order(ch.render_order()) == Some(at) && matches!(ch.payload(),
            babeldoc_ir::ParagraphFinderCharacterPayload::SourceGlyph {
                decode: UnicodeDecodeStatus::FallbackCid { .. }, scope: local, ..
            } if local == scope)
    };
    let base = glyphs.iter().position(|ch| matches_cid(ch, paint - 1))?;
    let b = glyphs[base].bounding_box();
    let em = b.y2 - b.y;
    if em <= 0. || mask.y2 <= mask.y || mask.y2 - mask.y > 0.55 * em
        || !(-0.1 * em..=0.25 * em).contains(&(mask.x - b.x2))
        || !(b.y - 0.4 * em..=b.y + 0.35 * em).contains(&mask.y)
    { return None; }
    let adjacent = |ch: &ParagraphFinderCharacter, at, gap: f64| {
        matches_cid(ch, at) && (ch.bounding_box().y - b.y).abs() < 0.25 * em
            && (-0.15 * em..=0.3 * em).contains(&gap)
    };
    let mut start = base;
    while start > 0 && adjacent(&glyphs[start - 1], paint - 2 - (base - start) as i64,
        glyphs[start].bounding_box().x - glyphs[start - 1].bounding_box().x2) {
        start -= 1;
    }
    let mut end = base + 1;
    let mut edge = mask.x2;
    let mut expected = paint + 1;
    for (i, ch) in glyphs.iter().enumerate().skip(end) {
        if ch.is_synthetic_space() { continue; }
        if !adjacent(ch, expected, ch.bounding_box().x - edge) { break; }
        end = i + 1;
        expected += 1;
        edge = ch.bounding_box().x2;
    }
    Some(start..end)
}

fn within(bounds: &BoundingBox, x: f64, y: f64) -> bool {
    (bounds.x..=bounds.x2).contains(&x) && (bounds.y..=bounds.y2).contains(&y)
}

fn fixed_regions(page: &ParagraphFinderIrPage) -> Vec<&BoundingBox> {
    page.layouts().iter().filter(|region| is_fixed_artwork_layout(region.class_name()))
        .map(|region| region.bounding_box()).collect()
}

fn owns_center(regions: &[&BoundingBox], bounds: &BoundingBox) -> bool {
    let (x, y) = ((bounds.x + bounds.x2) / 2., (bounds.y + bounds.y2) / 2.);
    regions.iter().any(|region| within(region, x, y))
}

pub(super) struct SourceRows {
    scope: RenderScope,
    lines: Vec<SourceLine>,
}

struct SourceLine {
    bounds: BoundingBox,
    glyphs: Vec<BoundingBox>,
}

fn can_anchor_inline(paragraph: &LocalParagraph) -> bool {
    *paragraph.source.ocr_state() == ParagraphOcrState::VisibleVector && !*paragraph.source.vertical()
        && matches!(paragraph.source.origin(), ParagraphOrigin::DocumentText { raw_layout_label, .. }
            if !crate::translation::llm_only::preserve_source_layout(Some(raw_layout_label)))
}

pub(super) fn source_rows(paragraphs: &[LocalParagraph]) -> Vec<SourceRows> {
    paragraphs.iter().map(|paragraph| {
        let lines = if can_anchor_inline(paragraph) {
            paragraph.compositions.iter().filter_map(|line| {
                let LocalComposition::Line { bounding_box, characters } = line else { return None; };
                let mut glyphs = characters.iter().filter(|glyph| {
                    !glyph.is_synthetic_space()
                        && !glyph.char_unicode_cow().is_some_and(|text| text.trim().is_empty())
                }).map(|glyph| *glyph.bounding_box()).collect::<Vec<_>>();
                glyphs.sort_by(|a, b| a.x.total_cmp(&b.x));
                (glyphs.len() >= 2).then_some(SourceLine { bounds: *bounding_box, glyphs })
            }).collect()
        } else {
            Vec::new()
        };
        SourceRows { scope: paragraph.source.scope().clone(), lines }
    }).collect()
}

/// Geometry can show a graphic filling a gap in the source text even when
/// the paint order cannot identify exactly what belongs to the inline object.
fn fills_source_gap(bounds: &BoundingBox, line: &SourceLine) -> bool {
    if bounds.x2 < line.bounds.x || bounds.x > line.bounds.x2
        || bounds.y2 < line.bounds.y || bounds.y > line.bounds.y2
    {
        return false;
    }
    line.glyphs.windows(2).any(|pair| {
        let (left, right) = (&pair[0], &pair[1]);
        let em = (left.y2 - left.y).min(right.y2 - right.y);
        let baseline = (left.y + right.y) / 2.;
        let width = bounds.x2 - bounds.x;
        let left_gap = bounds.x - left.x2;
        let right_gap = right.x - bounds.x2;
        em > 0. && (left.y - right.y).abs() < 0.4 * em
            && (0.12 * em..=12. * em).contains(&width)
            && bounds.y >= baseline - 0.65 * em && bounds.y2 <= baseline + 1.65 * em
            && bounds.y2 > baseline + 0.08 * em && bounds.y < baseline + 0.75 * em
            && left_gap >= -0.15 * em && right_gap >= -0.15 * em
    })
}

pub(super) fn unowned_inline_artwork(
    page: &ParagraphFinderIrPage,
    source: &[SourceRows],
    forms: &[ParagraphFinderFormInstance],
    curves: &[ParagraphFinderCurve],
) -> Vec<Option<ParagraphSourceArtwork>> {
    let fixed = fixed_regions(page);
    let drawings = forms.iter().map(|form| (form.bounding_box(), form.scope()))
        .chain(curves.iter().filter(|curve| {
            // Thin rules can underline prose or mark a column. A glyph-like
            // outline in a text gap requires the same safeguard as a bitmap.
            let bounds = curve.bounding_box();
            matches!(curve.kind(), CurveKind::Path { .. }) && bounds.y2 - bounds.y >= 1.5
        }).map(|curve| (curve.bounding_box(), curve.scope())))
        .filter(|(bounds, _)| !owns_center(&fixed, bounds))
        .collect::<Vec<_>>();
    source.iter().map(|rows| {
        drawings.iter().any(|(bounds, scope)| {
            **scope == rows.scope && rows.lines.iter().any(|line| fills_source_gap(bounds, line))
        }).then_some(ParagraphSourceArtwork::AmbiguousInline)
    }).collect()
}

enum Graphic<'page> {
    Stencil(usize, &'page ParagraphFinderFormInstance),
    Rule(usize, &'page ParagraphFinderCurve),
}

impl Graphic<'_> {
    fn parts(&self) -> (&BoundingBox, &RenderScope, &RenderOrder) {
        match self {
            Self::Stencil(_, form) => (form.bounding_box(), form.scope(), form.render_order()),
            Self::Rule(_, curve) => (curve.bounding_box(), curve.scope(), curve.render_order()),
        }
    }
}

fn insertion(
    glyphs: &[ParagraphFinderCharacter],
    leading: &BoundingBox,
    trailing: &BoundingBox,
    first: i64,
    last: i64,
) -> Option<(usize, f64)> {
    for (index, glyph) in glyphs.iter().enumerate() {
        let bounds = glyph.bounding_box();
        let (image, gap, position) = match order(glyph.render_order()) {
            Some(at) if at == first - 1 => (leading, leading.x - bounds.x2, index + 1),
            Some(at) if at == last + 1 => (trailing, bounds.x - trailing.x2, index),
            _ => continue,
        };
        let em = bounds.y2 - bounds.y;
        let baseline = bounds.y;
        if em > 0. && (-0.3 * em..=em).contains(&gap)
            && image.y >= baseline - 0.8 * em && image.y2 <= baseline + 1.65 * em
            && image.y2 >= baseline + 0.12 * em && image.y <= baseline + 0.72 * em
        {
            return Some((position, gap.abs() + (image.y - baseline).abs()));
        }
    }
    None
}

/// Reuse the original stencil drawings when a PDF paints inline math as images.
pub(super) fn assign(
    page: &ParagraphFinderIrPage,
    paragraphs: &mut [LocalParagraph],
    forms: &mut Vec<ParagraphFinderFormInstance>,
    curves: &mut Vec<ParagraphFinderCurve>,
) -> Result<(), StageError> {
    let fixed = fixed_regions(page);
    let stencils = forms.iter().enumerate().filter(|(_, form)| {
        is_stencil_image(form.payload()) && form.clip().is_none() && form.text_clip().is_none()
    }).map(|(index, form)| Graphic::Stencil(index, form));
    let rules = curves.iter().enumerate().filter(|(_, curve)| {
        let b = curve.bounding_box();
        curve.clip().is_none() && (0.0..=1.).contains(&(b.y2 - b.y)) && b.x2 - b.x <= 60.
    }).map(|(index, curve)| Graphic::Rule(index, curve));
    let mut graphics = stencils.chain(rules).filter_map(|graphic| {
        let (b, _, paint_order) = graphic.parts();
        let paint_order = order(paint_order)?;
        (b.x2 > b.x && !owns_center(&fixed, b))
            .then_some((paint_order, graphic))
    }).collect::<Vec<_>>();
    graphics.sort_by_key(|(order, _)| *order);
    let mut placements = BTreeMap::<(usize, usize), Vec<(std::ops::Range<usize>, LocalFormula)>>::new();
    let mut claimed_forms = vec![false; forms.len()];
    let mut claimed_curves = vec![false; curves.len()];
    for run in graphics.chunk_by(|left, right| left.0 + 1 == right.0 && left.1.parts().1 == right.1.parts().1) {
        if !run.iter().any(|(_, graphic)| matches!(graphic, Graphic::Stencil(..))) { continue; }
        let (first, first_graphic) = &run[0];
        let (_, scope, _) = first_graphic.parts();
        let last = run[run.len() - 1].0;
        let boxes = run.iter().map(|(_, graphic)| *graphic.parts().0).collect::<Vec<_>>();
        let image = union_boxes(&boxes)?;
        let lines = boxes.chunk_by(|left, right| {
            let height = (left.y2 - left.y).max(right.y2 - right.y);
            right.x2 >= left.x - 2. * height || right.y2 >= left.y2 - 0.6 * height
        }).collect::<Vec<_>>();
        let leading = union_boxes(lines[0])?;
        let trailing = union_boxes(lines[lines.len() - 1])?;
        let best = paragraphs.iter().enumerate()
            .filter(|(_, p)| p.source.scope() == scope && can_anchor_inline(p))
            .flat_map(|(paragraph, p)| p.compositions.iter().enumerate().filter_map(move |(row, line)| {
                let LocalComposition::Line { bounding_box, characters } = line else { return None; };
                if image.y2 < bounding_box.y || image.y > bounding_box.y2 { return None; }
                let (index, score) = insertion(characters, &leading, &trailing, *first, last)?;
                Some((paragraph, row, index, score))
            }))
            .min_by(|a, b| a.3.total_cmp(&b.3));
        let Some((paragraph, row, index, _)) = best else { continue; };
        let mut span = index..index;
        let mut attached = Vec::new();
        if run.len() == 1 && matches!(paragraphs[paragraph].source.origin(),
            ParagraphOrigin::DocumentText { raw_layout_label, .. } if raw_layout_label == "figure_caption")
            && let LocalComposition::Line { characters, .. } = &paragraphs[paragraph].compositions[row]
            && let Some(range) = caption_script_range(characters, scope, image, *first)
            && (range.start..=range.end + 1).contains(&index)
        {
            attached.extend(characters[range.clone()].iter().filter(|ch| !ch.is_synthetic_space()).cloned());
            span = range;
        }
        let mut offset = 0;
        let insertion = placements.entry((paragraph, row)).or_default();
        for (row, boxes) in lines.into_iter().enumerate() {
            let end = offset + boxes.len();
            let mut images = Vec::new();
            let mut strokes = Vec::new();
            for (_, graphic) in &run[offset..end] {
                match graphic {
                    Graphic::Stencil(i, form) => {
                        claimed_forms[*i] = true;
                        images.push((*form).clone());
                    }
                    Graphic::Rule(i, curve) => {
                        claimed_curves[*i] = true;
                        strokes.push((*curve).clone());
                    }
                }
            }
            let mut bounds = boxes.to_vec();
            bounds.extend(attached.iter().map(|ch| *ch.bounding_box()));
            insertion.push((span.clone(), LocalFormula {
                bounding_box: union_boxes(&bounds)?,
                characters: std::mem::take(&mut attached),
                curves: strokes,
                forms: images,
                x_offset: 0.,
                y_offset: 0.,
                x_advance: 0.,
                line_id: None,
                continues_graphic: row > 0,
                is_corner_mark: false,
                protection_reasons: Vec::new(),
            }));
            offset = end;
        }
    }
    if placements.is_empty() { return Ok(()); }
    for (paragraph, p) in paragraphs.iter_mut().enumerate() {
        let mut output = Vec::new();
        for (row, line) in std::mem::take(&mut p.compositions).into_iter().enumerate() {
            let Some(mut inserts) = placements.remove(&(paragraph, row)) else {
                output.push(line);
                continue;
            };
            let LocalComposition::Line { characters, .. } = line else { unreachable!() };
            inserts.sort_by_key(|(span, _)| span.start);
            let mut start = 0;
            for (span, formula) in inserts {
                if start < span.start {
                    output.push(make_local_comp(characters[start..span.start].to_vec(), false, None, false, vec![])?);
                }
                output.push(LocalComposition::Formula(formula));
                start = start.max(span.end);
            }
            if start < characters.len() {
                output.push(make_local_comp(characters[start..].to_vec(), false, None, false, vec![])?);
            }
        }
        p.compositions = output;
    }
    let mut form_claims = claimed_forms.into_iter();
    forms.retain(|_| !form_claims.next().unwrap());
    let mut curve_claims = claimed_curves.into_iter();
    curves.retain(|_| !curve_claims.next().unwrap());
    Ok(())
}
