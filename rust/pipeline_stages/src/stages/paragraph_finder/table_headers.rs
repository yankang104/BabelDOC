//! Resolve a separately detected first row of a preserved table from PDF rules and ink.
use super::{
    CharacterLike, ParagraphFinderCharacter, ParagraphFinderLayoutRegion, is_body_layout_label,
    is_cid_character, is_table_region, visible_source_ink,
};
use crate::shared::layout_helper::matching_rules;
use babeldoc_ir::{BoundingBox, LayoutId, LayoutParserCurve, LayoutParserIrPage, RenderScope};
use std::collections::{HashMap, HashSet};

// A single detection covering the entire visible page provides no localization.
// Require a ruled frame in that case. A localized cell can qualify on its own.
pub(super) fn has_readable_table(
    layouts: &[ParagraphFinderLayoutRegion],
    page: &LayoutParserIrPage,
    crop: Option<&[f64; 4]>,
    characters: &[ParagraphFinderCharacter],
    skipped: &HashSet<usize>,
) -> bool {
    // original_crops already intersects the original CropBox with the MediaBox.
    let view = crop.map_or(*page.cropbox(), |&[x, y, x2, y2]| BoundingBox { x, y, x2, y2 });
    layouts.iter().filter(|l| is_table_region(l.class_name())).any(|region| {
        let b = region.bounding_box();
        // LayoutParser clips model boxes to the last pixel on each axis.
        let scope = if b.x <= view.x && b.y <= view.y
            && b.x2 >= view.x2.ceil() - 1. && b.y2 >= view.y2.ceil() - 1.
        {
            let paths = page.curves().iter().filter(|c| {
                let rule = c.bounding_box();
                rule.y2 >= view.y && rule.y <= view.y2
            }).map(|c| (c.bounding_box(), c.kind(), c.scope()));
            let Some((scope, _, _)) = matching_rules(paths, &view,
                (view.x2 - view.x) * 0.05, (view.y2 - view.y) * 0.05) else { return false; };
            Some(scope)
        } else {
            None
        };
        characters.iter().enumerate().any(|(i, glyph)| {
            if skipped.contains(&i) { return false; }
            let Some((ink, source)) = visible_source_ink(glyph) else { return false; };
            scope.is_none_or(|s| s == source)
                && ink.x < b.x2.min(view.x2) && ink.x2 > b.x.max(view.x)
                && ink.y < b.y2.min(view.y2) && ink.y2 > b.y.max(view.y)
                && !is_cid_character(glyph)
                && glyph.char_unicode_cow().is_some_and(|text| !text.trim().is_empty())
        })
    })
}

// A caption normally sits outside the top rule. To extend a table beyond its
// detected bounds, require an additional row sharing the body's upper rule.
fn header_frame<'a>(
    row: &BoundingBox,
    table: &BoundingBox,
    curves: &'a [LayoutParserCurve],
) -> Option<(&'a RenderScope, BoundingBox)> {
    let tolerance = (row.y2 - row.y) / 3.;
    if tolerance <= 0. || (row.y - table.y2).abs() > tolerance
        || row.x < table.x - tolerance || row.x2 > table.x2 + tolerance
    {
        return None;
    }
    // The detector can trim blank space at the ends of a rule. Once the body
    // is located, use the PDF divider's actual endpoints for the row above it.
    let paths = curves.iter().map(|c| (c.bounding_box(), c.kind(), c.scope()));
    let margin = (table.x2 - table.x) * 0.05;
    let (scope, divider, _) = matching_rules(paths.clone(), table, margin, tolerance)?;
    let area = BoundingBox { y2: row.y2, ..*divider };
    let (_, top, _) = matching_rules(paths.filter(|(_, _, s)| *s == scope), &area, 1., tolerance)?;
    Some((scope, BoundingBox {
        x: divider.x.max(top.x), x2: divider.x2.min(top.x2), y: divider.y2, y2: top.y,
    }))
}

fn has_table_ink(
    row: &BoundingBox,
    table: &BoundingBox,
    frame: &BoundingBox,
    scope: &RenderScope,
    characters: &[ParagraphFinderCharacter],
    skipped: &HashSet<usize>,
) -> bool {
    let mut header_ink = false;
    let mut body_ink = false;
    for (i, ch) in characters.iter().enumerate() {
        let Some((ink, source)) = visible_source_ink(ch) else { continue; };
        if ink.y2 <= table.y || ink.y >= row.y2 || skipped.contains(&i)
            || ch.char_unicode_cow().is_none_or(|s| s.trim().is_empty())
        {
            continue;
        }
        let (x, y) = ((ink.x + ink.x2) * 0.5, (ink.y + ink.y2) * 0.5);
        // Layout assignment accepts partial intersections, including raised ink
        // whose center is outside the row. Check the same glyphs here.
        if ink.x < row.x2 && ink.x2 > row.x && ink.y2 > row.y {
            // The font box can cross a rule. Ink must fit as a whole, including
            // ascenders and superscripts, or the entire row stays translatable.
            if source != scope || *ch.vertical() || ink.x < frame.x || ink.x2 > frame.x2
                || ink.y < frame.y || ink.y2 > frame.y2
            {
                return false;
            }
            header_ink = true;
        } else if source == scope && (table.x..=table.x2).contains(&x)
            && (table.y..=table.y2.min(frame.y)).contains(&y)
        {
            body_ink = true;
        }
    }
    header_ink && body_ink
}

pub(super) fn preserved_rows(
    layouts: &[ParagraphFinderLayoutRegion],
    tables: &[BoundingBox],
    curves: &[LayoutParserCurve],
    characters: &[ParagraphFinderCharacter],
    skipped: &HashSet<usize>,
) -> HashMap<LayoutId, RenderScope> {
    let mut result = HashMap::new();
    for region in layouts {
        let label = region.class_name().as_str();
        // Do not reclassify explicit captions, notes, or running page furniture.
        if !is_body_layout_label(label) && !matches!(label,
            "title" | "title_hybrid" | "paragraph_title" | "paragraph" | "fallback_line"
            | "table_text" | "table_cell" | "table_cell_hybrid" | "wired_table_cell" | "wireless_table_cell")
        {
            continue;
        }
        let row = region.bounding_box();
        for table in tables {
            if let Some((scope, frame)) = header_frame(row, table, curves)
                && has_table_ink(row, table, &frame, scope, characters, skipped)
            {
                result.insert(*region.id(), scope.clone());
                break;
            }
        }
    }
    result
}
