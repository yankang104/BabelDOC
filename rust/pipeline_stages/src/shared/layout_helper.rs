//! Pure Rust port of the 0.6.4 document IL layout helpers.
//!
//! `LayoutIndex` uses the libspatialindex 2.1.0 R*-tree compatibility port so
//! candidate order matches 0.6.4 for the shared layout-helper queries.

use std::borrow::Cow;
use std::sync::LazyLock;

use babeldoc_font_core::FontFace;
use babeldoc_ir::{
    BoundingBox, CharacterStyle, FormulaPool, GraphicOp, GraphicOpError, GraphicOpPool, GraphicState,
    CurveKind, GraphicStatePool, LayoutId, RenderScope,
    LayoutParserLayoutRegion, ParagraphFinderCharacter, ParagraphFinderCharacterPayload,
    ParagraphFinderLayoutRegion, ParagraphFinderParagraph, ParagraphFinderParagraphContent,
    StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload, StylesAndFormulasLayoutRegion,
    StylesAndFormulasParagraph, StylesAndFormulasParagraphContent, TranslationCharacter,
    TranslationCharacterPayload, TranslationParagraph, TranslationParagraphContent,
    UnicodeDecodeStatus, collect_effective_ops, graphic_states_equivalent,
};
use regex::Regex;
use rtree_compat::{RTree, Rect};

#[path = "unicode.rs"]
pub(crate) mod unicode;
#[path = "unicode_data.rs"]
pub(super) mod unicode_data;

pub fn is_cjk_target(language: &str) -> bool {
    let language = language.to_uppercase();
    ["ZH", "JA", "JP", "KR", "CN", "HK", "TW"]
        .iter()
        .any(|tag| language.contains(tag))
}

pub fn default_line_spacing(is_cjk: bool) -> f64 {
    if is_cjk { 1.5 } else { 1.3 }
}

pub const HEIGHT_NOT_USFUL_CHAR_IN_CHAR: &[Option<&str>] = &[None];
pub const LEFT_BRACKET: &[&str] = &["(cid:8)", "(", "(cid:16)", "{", "[", "(cid:104)", "(cid:2)"];
pub const RIGHT_BRACKET: &[&str] = &["(cid:9)", ")", "(cid:17)", "}", "]", "(cid:105)", "(cid:3)"];

const BULLET_PATTERN: &str =
    r"^[■•⚫⬤◆◇○●◦‣⁃▪▫∗†‡¹²³⁴⁵⁶⁷⁸⁹⁰₁₂₃₄₅₆₇₈₉₀ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ¶※⁑⁂⁕⁎⁜❧☙⁋‖‽·]";
pub static BULLET_POINT_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(BULLET_PATTERN).expect("literal bullet regex"));
pub static SPACE_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s+").expect("literal whitespace regex"));

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayoutHelperError {
    GraphicState(GraphicOpError),
    MissingCoordinate(&'static str),
    EmptyFontMetricResult,
    DirectCharacterNotSubscriptable,
    DirectCharacterHasNoLen,
}

impl std::fmt::Display for LayoutHelperError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GraphicState(error) => error.fmt(f),
            Self::MissingCoordinate(name) => write!(f, "layout helper input is missing {name}"),
            Self::EmptyFontMetricResult => f.write_str("font char_lengths returned no widths"),
            Self::DirectCharacterNotSubscriptable => {
                f.write_str("'PdfCharacter' object is not subscriptable")
            }
            Self::DirectCharacterHasNoLen => {
                f.write_str("object of type 'PdfCharacter' has no len()")
            }
        }
    }
}

impl std::error::Error for LayoutHelperError {}

pub fn decode_status_text(decode: &UnicodeDecodeStatus) -> Cow<'_, str> {
    match decode {
        UnicodeDecodeStatus::Decoded { text } => Cow::Borrowed(text.as_str()),
        UnicodeDecodeStatus::FallbackCid { cid } => Cow::Owned(format!("(cid:{cid})")),
    }
}

pub trait LayoutRegionLike {
    fn layout_id(&self) -> LayoutId;
    fn layout_class_name(&self) -> &str;
    fn layout_bounding_box(&self) -> Option<BoundingBox>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayoutRegionEntry {
    pub id: LayoutId,
    pub class_name: String,
    pub bounding_box: Option<BoundingBox>,
}

impl LayoutRegionLike for LayoutRegionEntry {
    fn layout_id(&self) -> LayoutId {
        self.id
    }
    fn layout_class_name(&self) -> &str {
        &self.class_name
    }
    fn layout_bounding_box(&self) -> Option<BoundingBox> {
        self.bounding_box
    }
}

impl LayoutRegionLike for LayoutParserLayoutRegion {
    fn layout_id(&self) -> LayoutId {
        *self.id()
    }
    fn layout_class_name(&self) -> &str {
        self.class_name()
    }
    fn layout_bounding_box(&self) -> Option<BoundingBox> {
        Some(*self.bounding_box())
    }
}

impl LayoutRegionLike for ParagraphFinderLayoutRegion {
    fn layout_id(&self) -> LayoutId {
        *self.id()
    }
    fn layout_class_name(&self) -> &str {
        self.class_name()
    }
    fn layout_bounding_box(&self) -> Option<BoundingBox> {
        Some(*self.bounding_box())
    }
}

impl LayoutRegionLike for StylesAndFormulasLayoutRegion {
    fn layout_id(&self) -> LayoutId {
        *self.id()
    }
    fn layout_class_name(&self) -> &str {
        self.class_name()
    }
    fn layout_bounding_box(&self) -> Option<BoundingBox> {
        Some(*self.bounding_box())
    }
}

pub trait CharacterLike {
    fn char_bounding_box(&self) -> Option<BoundingBox>;
    fn char_visual_bbox(&self) -> Option<BoundingBox>;
    fn char_unicode_cow(&self) -> Option<Cow<'_, str>>;
    fn is_synthetic_space(&self) -> bool;
}

#[derive(Clone, Debug)]
pub struct CharacterInput {
    pub bounding_box: Option<BoundingBox>,
    pub visual_bbox: Option<BoundingBox>,
    pub char_unicode: Option<String>,
    pub is_synthetic_space: bool,
}

impl CharacterLike for CharacterInput {
    fn char_bounding_box(&self) -> Option<BoundingBox> {
        self.bounding_box
    }
    fn char_visual_bbox(&self) -> Option<BoundingBox> {
        self.visual_bbox
    }
    fn char_unicode_cow(&self) -> Option<Cow<'_, str>> {
        self.char_unicode.as_deref().map(Cow::Borrowed)
    }
    fn is_synthetic_space(&self) -> bool {
        self.is_synthetic_space
    }
}

impl CharacterLike for ParagraphFinderCharacter {
    fn char_bounding_box(&self) -> Option<BoundingBox> {
        Some(*self.bounding_box())
    }
    fn char_visual_bbox(&self) -> Option<BoundingBox> {
        Some(match self.payload() {
            ParagraphFinderCharacterPayload::SourceGlyph { visual_bbox, .. }
            | ParagraphFinderCharacterPayload::SyntheticSpace { visual_bbox } => *visual_bbox,
        })
    }
    fn char_unicode_cow(&self) -> Option<Cow<'_, str>> {
        Some(match self.payload() {
            ParagraphFinderCharacterPayload::SourceGlyph { decode, .. } => {
                decode_status_text(decode)
            }
            ParagraphFinderCharacterPayload::SyntheticSpace { .. } => Cow::Borrowed(" "),
        })
    }
    fn is_synthetic_space(&self) -> bool {
        matches!(
            self.payload(),
            ParagraphFinderCharacterPayload::SyntheticSpace { .. }
        )
    }
}

impl CharacterLike for StylesAndFormulasCharacter {
    fn char_bounding_box(&self) -> Option<BoundingBox> {
        Some(*self.bounding_box())
    }
    fn char_visual_bbox(&self) -> Option<BoundingBox> {
        Some(match self.payload() {
            StylesAndFormulasCharacterPayload::SourceGlyph { visual_bbox, .. }
            | StylesAndFormulasCharacterPayload::SyntheticSpace { visual_bbox } => *visual_bbox,
        })
    }
    fn char_unicode_cow(&self) -> Option<Cow<'_, str>> {
        Some(match self.payload() {
            StylesAndFormulasCharacterPayload::SourceGlyph { decode, .. } => {
                decode_status_text(decode)
            }
            StylesAndFormulasCharacterPayload::SyntheticSpace { .. } => Cow::Borrowed(" "),
        })
    }
    fn is_synthetic_space(&self) -> bool {
        matches!(
            self.payload(),
            StylesAndFormulasCharacterPayload::SyntheticSpace { .. }
        )
    }
}

impl CharacterLike for TranslationCharacter {
    fn char_bounding_box(&self) -> Option<BoundingBox> {
        Some(*self.bounding_box())
    }
    fn char_visual_bbox(&self) -> Option<BoundingBox> {
        Some(match self.payload() {
            TranslationCharacterPayload::SourceGlyph { visual_bbox, .. }
            | TranslationCharacterPayload::SyntheticSpace { visual_bbox } => *visual_bbox,
        })
    }
    fn char_unicode_cow(&self) -> Option<Cow<'_, str>> {
        Some(match self.payload() {
            TranslationCharacterPayload::SourceGlyph { decode, .. } => decode_status_text(decode),
            TranslationCharacterPayload::SyntheticSpace { .. } => Cow::Borrowed(" "),
        })
    }
    fn is_synthetic_space(&self) -> bool {
        matches!(
            self.payload(),
            TranslationCharacterPayload::SyntheticSpace { .. }
        )
    }
}

pub fn is_bullet_point(character: &impl CharacterLike) -> bool {
    let text = character.char_unicode_cow();
    BULLET_POINT_PATTERN.is_match(text.as_deref().unwrap_or_default())
}

pub fn calculate_box_iou(
    box1: Option<&BoundingBox>,
    box2: Option<&BoundingBox>,
) -> Result<f64, LayoutHelperError> {
    let (Some(a), Some(b)) = (box1, box2) else {
        return Ok(0.0);
    };
    let left = a.x.max(b.x);
    let top = a.y.max(b.y);
    let right = a.x2.min(b.x2);
    let bottom = a.y2.min(b.y2);
    if left >= right || top >= bottom {
        return Ok(0.0);
    }
    let intersection = (right - left) * (bottom - top);
    let area1 = (a.x2 - a.x) * (a.y2 - a.y);
    let area2 = (b.x2 - b.x) * (b.y2 - b.y);
    let union = area1 + area2 - intersection;
    Ok(if union <= 0.0 {
        0.0
    } else {
        intersection / union
    })
}

pub fn formular_height_ignore_char(character: &impl CharacterLike) -> bool {
    character.is_synthetic_space()
        || HEIGHT_NOT_USFUL_CHAR_IN_CHAR
            .iter()
            .any(|value| value.is_some_and(|text| character.char_unicode_cow().as_deref() == Some(text)))
}

pub fn box_to_tuple(box_: Option<&BoundingBox>) -> Result<(f64, f64, f64, f64), LayoutHelperError> {
    match box_ {
        None => Ok((0.0, 0.0, 0.0, 0.0)),
        Some(box_) => Ok((box_.x, box_.y, box_.x2, box_.y2)),
    }
}

#[inline]
fn coords(box_: &BoundingBox) -> (f64, f64, f64, f64) {
    (box_.x, box_.y, box_.x2, box_.y2)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub id: LayoutId,
    pub name: String,
}

impl Layout {
    pub fn new(id: LayoutId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
        }
    }

    pub fn is_newline(previous: Option<&impl CharacterLike>, current: &impl CharacterLike) -> bool {
        let Some(previous) = previous else {
            return false;
        };
        let Some(prev_box) = previous.char_bounding_box() else {
            return false;
        };
        let Some(curr_box) = current.char_bounding_box() else {
            return false;
        };
        let prev = coords(&prev_box);
        let curr = coords(&curr_box);
        let char_height = (curr.3 - curr.1).max(prev.3 - prev.1);
        let char_width = (curr.2 - curr.0).max(prev.2 - prev.0);
        let should_new_line = curr.3 < prev.1 || curr.2 < prev.0 - char_width * 10.0;
        if should_new_line
            && (formular_height_ignore_char(current) || formular_height_ignore_char(previous))
        {
            return false;
        }
        let _ = char_height; // retained because Python computes it before the predicate.
        should_new_line
    }
}

#[derive(Clone, Debug)]
pub struct LayoutIndex {
    tree: RTree,
    indexed_indices: Vec<usize>,
}

impl LayoutIndex {
    pub fn build<L: LayoutRegionLike>(
        layouts: &[L],
    ) -> Result<(Self, Vec<Option<LayoutRegionEntry>>), LayoutHelperError> {
        let mut tree = RTree::new();
        let mut indexed_indices = Vec::new();
        let mut layout_map = Vec::with_capacity(layouts.len());
        for (index, layout) in layouts.iter().enumerate() {
            let entry = LayoutRegionEntry {
                id: layout.layout_id(),
                class_name: layout.layout_class_name().to_owned(),
                bounding_box: layout.layout_bounding_box(),
            };
            if let Some(box_) = entry.bounding_box {
                let tree_id = indexed_indices.len() as i64;
                tree.insert(tree_id, Rect::new(box_.x, box_.y, box_.x2, box_.y2));
                indexed_indices.push(index);
            }
            layout_map.push(Some(entry));
        }
        Ok((
            Self {
                tree,
                indexed_indices,
            },
            layout_map,
        ))
    }

    pub fn intersection(
        &self,
        query: (f64, f64, f64, f64),
    ) -> Result<Vec<usize>, LayoutHelperError> {
        Ok(self
            .tree
            .intersection(Rect::new(query.0, query.1, query.2, query.3))
            .into_iter()
            .map(|tree_id| self.indexed_indices[tree_id as usize])
            .collect())
    }

    pub fn len(&self) -> usize {
        self.indexed_indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.indexed_indices.is_empty()
    }
}

pub fn calculate_iou_for_boxes(
    box1: &BoundingBox,
    box2: &BoundingBox,
) -> Result<f64, LayoutHelperError> {
    let a = coords(box1);
    let b = coords(box2);
    let left = a.0.max(b.0);
    let bottom = a.1.max(b.1);
    let right = a.2.min(b.2);
    let top = a.3.min(b.3);
    if right <= left || top <= bottom {
        return Ok(0.0);
    }
    let area = (right - left) * (top - bottom);
    let first_area = (a.2 - a.0) * (a.3 - a.1);
    Ok(if first_area <= 0.0 {
        0.0
    } else {
        area / first_area
    })
}

pub const MAX_MATH_RULE_HEIGHT: f64 = 0.75;

pub fn flat_curve_overlaps_box(curve_box: &BoundingBox, bounds: &BoundingBox) -> bool {
    let height = curve_box.y2 - curve_box.y;
    let width = curve_box.x2 - curve_box.x;
    let bounds_width = bounds.x2 - bounds.x;
    if !(0.0..=MAX_MATH_RULE_HEIGHT).contains(&height)
        || width < 1.0
        || bounds_width <= 0.0
        || width > bounds_width + 4.0
    {
        return false;
    }
    let overlap = (curve_box.x2.min(bounds.x2) - curve_box.x.max(bounds.x)).max(0.0);
    let middle = (curve_box.y + curve_box.y2) / 2.0;
    overlap / width >= 0.85 && middle >= bounds.y - 2.0 && middle <= bounds.y2 + 2.0
}

/// Find visible horizontal strokes at opposite edges of a layout. Detector
/// bounds may be imprecise, but the two PDF paths must agree on both ends.
/// Returns the common render scope, upper rule and lower rule, in that order.
pub(crate) fn matching_rules<'a>(
    curves: impl Iterator<Item = (&'a BoundingBox, &'a CurveKind, &'a RenderScope)> + Clone,
    area: &BoundingBox,
    x_tolerance: f64,
    y_tolerance: f64,
) -> Option<(&'a RenderScope, &'a BoundingBox, &'a BoundingBox)> {
    if area.x2 <= area.x || area.y2 - area.y <= 2. * y_tolerance {
        return None;
    }
    let rules = curves.filter(|(b, kind, _)| {
        matches!(kind, CurveKind::Path { stroke_path: true, render_in_normal_mode: true, .. })
            && (0.0..=0.5).contains(&(b.y2 - b.y)) && b.x2 > b.x
            && (b.x - area.x).abs() <= x_tolerance && (b.x2 - area.x2).abs() <= x_tolerance
    });
    for (top, _, scope) in rules.clone().filter(|(b, _, _)| (b.y - area.y2).abs() <= y_tolerance) {
        if let Some((bottom, _, _)) = rules.clone().find(|(b, _, s)| {
            *s == scope && b.y2 < top.y && (b.y - area.y).abs() <= y_tolerance
                && (b.x - top.x).abs() <= 1. && (b.x2 - top.x2).abs() <= 1.
        }) {
            return Some((scope, top, bottom));
        }
    }
    None
}

pub fn calculate_y_iou_for_boxes(
    box1: &BoundingBox,
    box2: &BoundingBox,
) -> Result<f64, LayoutHelperError> {
    let a = coords(box1);
    let b = coords(box2);
    let bottom = a.1.max(b.1);
    let top = a.3.min(b.3);
    if top <= bottom {
        return Ok(0.0);
    }
    let height = a.3 - a.1;
    Ok(if height <= 0.0 {
        0.0
    } else {
        (top - bottom) / height
    })
}

pub fn calculate_y_true_iou_for_boxes(
    box1: &BoundingBox,
    box2: &BoundingBox,
) -> Result<f64, LayoutHelperError> {
    let a = coords(box1);
    let b = coords(box2);
    let bottom = a.1.max(b.1);
    let top = a.3.min(b.3);
    if top <= bottom {
        return Ok(0.0);
    }
    let first_height = a.3 - a.1;
    let second_height = b.3 - b.1;
    let min_height = first_height.min(second_height);
    Ok(if first_height <= 0.0 {
        0.0
    } else {
        (top - bottom) / min_height
    })
}

pub fn table_owns_caption_edge_glyph(glyph: &BoundingBox, caption: &BoundingBox, table: &BoundingBox) -> bool {
    let center = (glyph.y + glyph.y2) / 2.;
    !(caption.y..=caption.y2).contains(&center)
        && table.x <= glyph.x && glyph.x2 <= table.x2
        && table.y <= glyph.y && glyph.y2 <= table.y2
}

const DEFAULT_LAYOUT_PRIORITY: &[&str] = &[
    "number",
    "reference",
    "reference_content",
    "algorithm",
    "formula_caption",
    "isolate_formula",
    "table_footnote",
    "table_caption",
    "figure_caption",
    "figure_title",
    "chart_title",
    "table_title",
    "table_cell_hybrid",
    "table_text",
    "wireless_table_cell",
    "wired_table_cell",
    "abandon",
    "title",
    "abstract",
    "paragraph_title",
    "content",
    "doc_title",
    "footnote",
    "header",
    "footer",
    "seal",
    "plain text",
    "tiny text",
    "author_info_hybrid",
    "list_item_hybrid",
    "text",
    "paragraph_hybrid",
    "paragraph",
    "table_cell",
    "figure_text",
    "list_item",
    "title",
    "caption",
    "footnote_hybrid",
    "footnote",
    "formula",
    "formula_hybrid",
    "page_header",
    "page_footer",
    "reference_hybrid",
    "document_hybrid",
    "academic_paper_hybrid",
    "form_or_table_hybrid",
    "presentation_slide_hybrid",
    "webpage_screenshot_hybrid",
    "manga_or_comic_hybrid",
    "advertisement_hybrid",
    "magazine_or_newspaper_hybrid",
    "other_hybrid",
    "table_cell_hybrid",
    "figure_text_hybrid",
    "title_hybrid",
    "caption_hybrid",
    "code_algo_hybrid",
    "line_number_hybrid",
    "page_header_hybrid",
    "page_footer_hybrid",
    "page_number_hybrid",
    "unknown_hybrid",
    "fallback_line",
    "table",
    "figure",
    "image",
];

/// A physical row stays independent for layout and sentence planning, even
/// though its paragraph and request both carry the normal plain-text label.
pub const ALGORITHM_ROW: &str = "algorithm_row";

pub fn is_algorithm_row(origin: &babeldoc_ir::ParagraphOrigin) -> bool {
    matches!(origin, babeldoc_ir::ParagraphOrigin::DocumentText {
        layout_role: babeldoc_ir::ParagraphLayoutRole::OtherText { label }, ..
    } if label == ALGORITHM_ROW)
}

pub fn is_list_item(label: Option<&str>) -> bool {
    matches!(label, Some("list_item" | "list_item_hybrid"))
}

pub fn reference_entry_label(label: Option<&str>) -> Option<(u64, u64)> {
    let (entry, fragment) = label?.strip_prefix("reference_entry:")?.split_once(':')?;
    Some((entry.parse().ok()?, fragment.parse().ok()?))
}

pub fn get_character_layout(
    character: &impl CharacterLike,
    index: &LayoutIndex,
    layout_map: &[Option<LayoutRegionEntry>],
) -> Result<Option<Layout>, LayoutHelperError> {
    get_character_layout_with_options(character, index, layout_map, None, BboxMode::Auto)
}

pub fn get_character_layout_with_options(
    character: &impl CharacterLike,
    index: &LayoutIndex,
    layout_map: &[Option<LayoutRegionEntry>],
    layout_priority: Option<&[&str]>,
    _bbox_mode: BboxMode,
) -> Result<Option<Layout>, LayoutHelperError> {
    let priority = layout_priority.unwrap_or(DEFAULT_LAYOUT_PRIORITY);
    let visual_box = character
        .char_visual_bbox()
        .ok_or(LayoutHelperError::MissingCoordinate(
            "character.visual_bbox.box",
        ))?;
    let char_box = coords(&visual_box);
    let candidate_ids = index.intersection(char_box)?;
    let mut matching: Vec<(usize, f64, Layout)> = Vec::new();
    for candidate_id in candidate_ids {
        let Some(Some(layout)) = layout_map.get(candidate_id) else {
            continue;
        };
        let Some(layout_box) = layout.bounding_box else {
            continue;
        };
        let layout_coords = coords(&layout_box);
        let intersection = (0.0_f64
            .max(char_box.2.min(layout_coords.2) - char_box.0.max(layout_coords.0)))
            * (0.0_f64.max(char_box.3.min(layout_coords.3) - char_box.1.max(layout_coords.1)));
        let area = (char_box.2 - char_box.0) * (char_box.3 - char_box.1);
        if area > 0.0 {
            let iou = intersection / area;
            if iou > 0.0 {
                let name = layout.class_name.as_str();
                let priority_index = if reference_entry_label(Some(name)).is_some() {
                    0
                } else {
                    1 + priority.iter().position(|entry| *entry == name).unwrap_or(priority.len())
                };
                matching.push((
                    priority_index,
                    iou,
                    Layout::new(layout.id, layout.class_name.clone()),
                ));
            }
        }
    }
    matching.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    if let Some((0, coverage, _)) = matching.first()
        && *coverage < 0.5
        && let Some(i) = matching.iter().position(|(_, overlap, layout)| {
            *overlap >= 0.8 && matches!(layout.name.as_str(),
                "title" | "paragraph_title" | "doc_title" | "title_hybrid")
        })
    {
        return Ok(Some(matching.swap_remove(i).2));
    }
    Ok(matching.into_iter().next().map(|entry| entry.2))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BboxMode {
    #[default]
    Auto,
    Visual,
    Box,
}

pub fn is_text_layout(layout: Option<&Layout>) -> bool {
    const TEXT: &[&str] = &[
        "plain text",
        "tiny text",
        "title",
        "abandon",
        "figure_caption",
        "table_caption",
        "table_text",
        "table_footnote",
        "title",
        "paragraph_title",
        "abstract",
        "content",
        "figure_title",
        "table_title",
        "doc_title",
        "footnote",
        "header",
        "footer",
        "seal",
        "text",
        "chart_title",
        "paragraph",
        "table_cell",
        "figure_text",
        "list_item",
        "title",
        "caption",
        "footnote",
        "page_header",
        "page_footer",
        "wired_table_cell",
        "wireless_table_cell",
        "paragraph_hybrid",
        "table_cell_hybrid",
        "caption_hybrid",
        "unknown_hybrid",
        "figure_text_hybrid",
        "list_item_hybrid",
        "title_hybrid",
        "fallback_line",
        "author_info_hybrid",
        "page_header_hybrid",
        "page_footer_hybrid",
        "footnote_hybrid",
    ];
    layout.is_some_and(|layout| TEXT.contains(&layout.name.as_str()) || reference_entry_label(Some(&layout.name)).is_some())
}

pub fn is_stencil_image(payload: &babeldoc_ir::FormPayload) -> bool {
    use babeldoc_ir::{FormPayload, InlineImageValue};
    match payload {
        FormPayload::StencilRef { .. } => true,
        FormPayload::XobjRef { .. } => false,
        FormPayload::InlineImage { params, .. } => params.iter().any(|(key, value)| {
            matches!(key.as_str(), "IM" | "ImageMask")
                && matches!(value, InlineImageValue::Keyword(keyword) if keyword == "true")
        }),
    }
}

pub fn is_image(payload: &babeldoc_ir::FormPayload) -> bool {
    use babeldoc_ir::FormPayload;
    matches!(payload, FormPayload::StencilRef { .. } | FormPayload::InlineImage { .. }
        | FormPayload::XobjRef { target_xobj_id: None, .. })
}

pub fn is_fixed_artwork_layout(label: &str) -> bool {
    matches!(label, "isolate_formula" | "formula_caption" | "figure" | "image" | "table")
}

pub fn is_character_in_formula_layout(
    character: &impl CharacterLike,
    index: &LayoutIndex,
    layout_map: &[Option<LayoutRegionEntry>],
) -> Result<Option<LayoutId>, LayoutHelperError> {
    let visual = character
        .char_visual_bbox()
        .ok_or(LayoutHelperError::MissingCoordinate(
            "character.visual_bbox.box",
        ))?;
    let char_box = character
        .char_bounding_box()
        .ok_or(LayoutHelperError::MissingCoordinate("character.box"))?;
    let selected = if calculate_iou_for_boxes(&visual, &char_box)? < 0.2 {
        char_box
    } else {
        visual
    };
    for candidate_id in index.intersection(coords(&selected))? {
        let Some(Some(layout)) = layout_map.get(candidate_id) else {
            continue;
        };
        if layout.class_name == "formula" {
            if let Some(layout_box) = layout.bounding_box {
                if calculate_iou_for_boxes(&selected, &layout_box)? > 0.4 {
                    return Ok(Some(layout.id));
                }
            }
        }
    }
    Ok(None)
}

pub fn is_curve_in_figure_table_layout(
    curve_box: Option<&BoundingBox>,
    index: &LayoutIndex,
    layout_map: &[Option<LayoutRegionEntry>],
) -> Result<bool, LayoutHelperError> {
    is_curve_in_figure_table_layout_with_threshold(curve_box, index, layout_map, 0.3)
}

pub fn is_curve_in_figure_table_layout_with_threshold(
    curve_box: Option<&BoundingBox>,
    index: &LayoutIndex,
    layout_map: &[Option<LayoutRegionEntry>],
    protection_threshold: f64,
) -> Result<bool, LayoutHelperError> {
    let Some(curve_box) = curve_box else {
        return Ok(false);
    };
    const LABELS: &[&str] = &[
        "isolate_formula",
        "figure",
        "table",
        "figure_text",
        "table_text",
        "figure_caption",
        "table_caption",
        "figure_title",
        "table_title",
        "chart_title",
        "table_cell",
        "table_cell_hybrid",
        "wired_table_cell",
        "wireless_table_cell",
        "table_footnote",
        "algorithm",
        "code_algo",
        "code_algo_hybrid",
    ];
    let (x, y, x2, y2) = coords(curve_box);
    let query = if y2 - y <= MAX_MATH_RULE_HEIGHT {
        (x, y - 2.0, x2, y2 + 2.0)
    } else {
        (x, y, x2, y2)
    };
    for candidate_id in index.intersection(query)? {
        let Some(Some(layout)) = layout_map.get(candidate_id) else {
            continue;
        };
        if LABELS.contains(&layout.class_name.as_str()) {
            if let Some(layout_box) = layout.bounding_box {
                if calculate_iou_for_boxes(curve_box, &layout_box)? > protection_threshold
                    || flat_curve_overlaps_box(curve_box, &layout_box)
                {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

pub fn is_curve_overlapping_with_paragraphs(
    curve_box: Option<&BoundingBox>,
    paragraphs: &[ParagraphFinderParagraph],
) -> Result<bool, LayoutHelperError> {
    is_curve_overlapping_with_paragraphs_with_threshold(curve_box, paragraphs, 0.2)
}

pub fn is_curve_overlapping_with_paragraphs_with_threshold(
    curve_box: Option<&BoundingBox>,
    paragraphs: &[ParagraphFinderParagraph],
    overlap_threshold: f64,
) -> Result<bool, LayoutHelperError> {
    let Some(curve_box) = curve_box else {
        return Ok(false);
    };
    for paragraph in paragraphs {
        if let Some(bounds) = get_paragraph_bounding_box(paragraph)? {
            if calculate_iou_for_boxes(curve_box, &bounds)? > overlap_threshold {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

pub fn get_paragraph_bounding_box(
    paragraph: &ParagraphFinderParagraph,
) -> Result<Option<BoundingBox>, LayoutHelperError> {
    if paragraph.content().is_empty() {
        return Ok(None);
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut found = false;
    for composition in paragraph.content() {
        let ParagraphFinderParagraphContent::Line { value } = composition;
        let b = value.bounding_box();
        min_x = min_x.min(b.x);
        min_y = min_y.min(b.y);
        max_x = max_x.max(b.x2);
        max_y = max_y.max(b.y2);
        found = true;
    }
    Ok(found.then_some(BoundingBox {
        x: min_x,
        y: min_y,
        x2: max_x,
        y2: max_y,
    }))
}

pub fn get_sf_paragraph_bounding_box(
    paragraph: &StylesAndFormulasParagraph,
    formulas: &FormulaPool,
) -> Result<Option<BoundingBox>, LayoutHelperError> {
    if paragraph.content().is_empty() {
        return Ok(None);
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut found = false;
    for composition in paragraph.content() {
        let b = match composition {
            StylesAndFormulasParagraphContent::Formula { id } => {
                formulas.try_get(*id).map(|f| f.bounding_box)
            }
            StylesAndFormulasParagraphContent::StyledSourceText { value } => {
                Some(*value.bounding_box())
            }
        };
        if let Some(b) = b {
            min_x = min_x.min(b.x);
            min_y = min_y.min(b.y);
            max_x = max_x.max(b.x2);
            max_y = max_y.max(b.y2);
            found = true;
        }
    }
    Ok(found.then_some(BoundingBox {
        x: min_x,
        y: min_y,
        x2: max_x,
        y2: max_y,
    }))
}

fn collapse_nfkc_spaces(text: &str) -> String {
    let normalized = unicode::nfkc(text);
    let mut output = String::new();
    let mut in_space = false;
    for ch in normalized.chars() {
        if unicode::is_whitespace(ch) {
            if !in_space {
                output.push(' ');
            }
            in_space = true;
        } else {
            output.push(ch);
            in_space = false;
        }
    }
    output
}

fn trim_python_whitespace(text: String) -> String {
    let output = text;
    let trimmed = output
        .trim_start_matches(unicode::is_python_strip_whitespace)
        .trim_end_matches(unicode::is_python_strip_whitespace);
    trimmed.to_owned()
}

pub fn normalize_unicode_nfkc(text: &str) -> String {
    unicode::nfkc(text)
}

pub enum UnicodePart<'a, C: CharacterLike> {
    Character(&'a C),
    Text(&'a str),
}

/// Only used at a physical line break. Keep in-line hyphens, minus signs and identifiers.
pub fn split_word_at_line_end(left: &str, mark: &str, right: &str) -> bool {
    matches!(mark, "-" | "\u{ad}")
        && left.ends_with(|c: char| c.is_ascii_lowercase())
        && right.starts_with(|c: char| c.is_ascii_lowercase())
}

/// A visible hyphen is part of the source text. Only a soft hyphen is a
/// discretionary line-break marker that should disappear when joining a word.
pub fn is_discretionary_hyphen(mark: &str) -> bool {
    mark == "\u{ad}"
}

#[test]
fn only_join_lowercase_hyphenated_line_ends() {
    assert!(split_word_at_line_end("bench", "-", "marking"));
    assert!(!split_word_at_line_end("T", "-", "cell"));
    assert!(!split_word_at_line_end("10", "-", "20"));
    assert!(!split_word_at_line_end("x", "−", "y"));
}

/// A sunken initial spans the baseline below the first word. Keep its original
/// glyph for source replay, but ignore the decorative gap when reading the word.
pub(crate) fn drop_cap_pair<C: CharacterLike>(initial: &C, next: &C) -> bool {
    let (Some(a), Some(b)) = (initial.char_bounding_box(), next.char_bounding_box()) else {
        return false;
    };
    let em = b.y2 - b.y;
    em > 0.0 && a.y2 - a.y >= 1.65 * em && b.y - a.y >= 0.55 * em
        && (-0.2 * em..=0.45 * em).contains(&(b.x - a.x2))
        && initial.char_visual_bbox().is_some_and(|v| v.y2 > b.y + 0.25 * em)
        && initial.char_unicode_cow().is_some_and(|s| s.chars().count() == 1 && s.starts_with(char::is_uppercase))
        && next.char_unicode_cow().is_some_and(|s| s.starts_with(char::is_alphabetic))
}

pub fn get_char_unicode_string<C: CharacterLike>(
    parts: &[UnicodePart<'_, C>],
) -> Result<String, LayoutHelperError> {
    let mut distances = Vec::new();
    for pair in parts.windows(2) {
        if let [
            UnicodePart::Character(first),
            UnicodePart::Character(second),
        ] = pair
        {
            let first_box = first
                .char_bounding_box()
                .ok_or(LayoutHelperError::MissingCoordinate("character.box"))?;
            let second_box = second
                .char_bounding_box()
                .ok_or(LayoutHelperError::MissingCoordinate("character.box"))?;
            let distance = second_box.x - first_box.x2;
            if distance > 1.0 {
                distances.push(distance);
            }
        }
    }
    distances.sort_by(f64::total_cmp);
    distances.dedup_by(|a, b| a == b);
    let median = match distances.as_slice() {
        [] => 1.0,
        [one] => *one,
        many => many[1],
    };
    let mut pieces = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        let UnicodePart::Character(character) = part else {
            if let UnicodePart::Text(text) = part {
                pieces.push((*text).to_owned());
            }
            continue;
        };
        let text = character.char_unicode_cow();
        let text_str = text.as_deref().unwrap_or_default();
        pieces.push(collapse_nfkc_spaces(text_str));
        if text_str == " " {
            continue;
        }
        if let Some(UnicodePart::Character(next)) = parts.get(index + 1) {
            let current_box = character
                .char_bounding_box()
                .ok_or(LayoutHelperError::MissingCoordinate("character.box"))?;
            let next_box = next
                .char_bounding_box()
                .ok_or(LayoutHelperError::MissingCoordinate("character.box"))?;
            let distance = next_box.x - current_box.x2;
            let newline = Layout::is_newline(Some(*character), *next);
            if newline && pieces.len() >= 2 && split_word_at_line_end(
                &pieces[pieces.len() - 2], text_str, next.char_unicode_cow().as_deref().unwrap_or_default(),
            ) {
                if is_discretionary_hyphen(text_str) {
                    pieces.pop();
                }
            } else if (distance >= median || newline) && !(index == 0 && drop_cap_pair(*character, *next)) {
                pieces.push(" ".to_owned());
            }
        }
    }
    Ok(trim_python_whitespace(collapse_nfkc_spaces(
        &pieces.concat(),
    )))
}

pub fn get_paragraph_unicode(
    paragraph: &ParagraphFinderParagraph,
) -> Result<String, LayoutHelperError> {
    let mut parts = Vec::new();
    for composition in paragraph.content() {
        let ParagraphFinderParagraphContent::Line { value } = composition;
        parts.extend(value.characters().iter().map(UnicodePart::Character));
    }
    get_char_unicode_string(&parts)
}

pub fn get_translation_paragraph_unicode(
    paragraph: &TranslationParagraph,
    formulas: &FormulaPool,
) -> Result<String, LayoutHelperError> {
    enum OwnedPart<'a> {
        Sf(&'a StylesAndFormulasCharacter),
        Tr(&'a TranslationCharacter),
        Text(&'a str),
    }
    impl CharacterLike for OwnedPart<'_> {
        fn char_bounding_box(&self) -> Option<BoundingBox> {
            match self {
                Self::Sf(c) => c.char_bounding_box(),
                Self::Tr(c) => c.char_bounding_box(),
                Self::Text(_) => None,
            }
        }
        fn char_visual_bbox(&self) -> Option<BoundingBox> {
            match self {
                Self::Sf(c) => c.char_visual_bbox(),
                Self::Tr(c) => c.char_visual_bbox(),
                Self::Text(_) => None,
            }
        }
        fn char_unicode_cow(&self) -> Option<Cow<'_, str>> {
            match self {
                Self::Sf(c) => c.char_unicode_cow(),
                Self::Tr(c) => c.char_unicode_cow(),
                Self::Text(t) => Some(Cow::Borrowed(*t)),
            }
        }
        fn is_synthetic_space(&self) -> bool {
            match self {
                Self::Sf(c) => c.is_synthetic_space(),
                Self::Tr(c) => c.is_synthetic_space(),
                Self::Text(_) => false,
            }
        }
    }
    let mut storage = Vec::new();
    for comp in paragraph.content() {
        match comp {
            TranslationParagraphContent::Formula { id } => {
                if let Some(f) = formulas.try_get(*id) {
                    storage.extend(f.characters.iter().map(OwnedPart::Sf));
                }
            }
            TranslationParagraphContent::StyledSourceText { value } => {
                storage.extend(value.characters().iter().map(OwnedPart::Tr));
            }
            TranslationParagraphContent::TranslatedText { value } => {
                storage.push(OwnedPart::Text(value.unicode()));
            }
        }
    }
    let parts: Vec<UnicodePart<'_, OwnedPart<'_>>> = storage
        .iter()
        .map(|item| match item {
            OwnedPart::Text(t) => UnicodePart::Text(t),
            other => UnicodePart::Character(other),
        })
        .collect();
    get_char_unicode_string(&parts)
}

pub fn get_paragraph_max_height(
    paragraph: &TranslationParagraph,
    formulas: &FormulaPool,
    styles: &babeldoc_ir::StylePool,
) -> Result<f64, LayoutHelperError> {
    let mut max_height: f64 = 0.0;
    for composition in paragraph.content() {
        match composition {
            TranslationParagraphContent::StyledSourceText { value } => {
                for character in value.characters() {
                    let b = character.bounding_box();
                    max_height = max_height.max(b.y2 - b.y);
                }
            }
            TranslationParagraphContent::TranslatedText { value } => {
                let size = value
                    .style()
                    .and_then(|id| styles.get(id).font_size)
                    .unwrap_or_default();
                max_height = max_height.max(size);
            }
            TranslationParagraphContent::Formula { id } => {
                if let Some(formula) = formulas.try_get(*id) {
                    let c = formula.bounding_box;
                    max_height = max_height.max(c.y2 - c.y);
                }
            }
        }
    }
    Ok(max_height)
}

pub fn get_paragraph_length_except(
    paragraph: &TranslationParagraph,
    formulas: &FormulaPool,
    styles: &babeldoc_ir::StylePool,
    except_chars: &str,
    font: &impl FontMetrics,
) -> Result<f64, LayoutHelperError> {
    let mut length = 0.0;
    for composition in paragraph.content() {
        match composition {
            TranslationParagraphContent::StyledSourceText { value } => {
                for character in value.characters() {
                    let text = character.char_unicode_cow();
                    if except_chars.contains(text.as_deref().unwrap_or_default()) {
                        continue;
                    }
                    let b = character.bounding_box();
                    length += b.x2 - b.x;
                }
            }
            TranslationParagraphContent::TranslatedText { value } => {
                let size = value
                    .style()
                    .and_then(|id| styles.get(id).font_size)
                    .unwrap_or_default();
                for ch in value.unicode().chars() {
                    let text = ch.to_string();
                    if except_chars.contains(&text) {
                        continue;
                    }
                    length += font
                        .char_length(&text, size)
                        .ok_or(LayoutHelperError::EmptyFontMetricResult)?;
                }
            }
            TranslationParagraphContent::Formula { id } => {
                if let Some(formula) = formulas.try_get(*id) {
                    let c = formula.bounding_box;
                    length += c.x2 - c.x;
                }
            }
        }
    }
    Ok(length)
}

pub trait FontMetrics {
    fn char_length(&self, text: &str, font_size: f64) -> Option<f64>;
}

impl FontMetrics for FontFace {
    fn char_length(&self, text: &str, font_size: f64) -> Option<f64> {
        self.char_lengths(text, font_size).first().copied()
    }
}

pub fn is_same_style(
    style1: Option<&CharacterStyle>,
    style2: Option<&CharacterStyle>,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<bool, LayoutHelperError> {
    let (Some(one), Some(two)) = (style1, style2) else {
        return Ok(style1.is_none() && style2.is_none());
    };
    if one.font_key != two.font_key
        || (one.font_size.unwrap_or_default() - two.font_size.unwrap_or_default()).abs() >= 0.02
    {
        return Ok(false);
    }
    is_same_graphic_state(one, two, graphic_states, graphic_ops)
}

pub fn is_same_style_except_size(
    style1: Option<&CharacterStyle>,
    style2: Option<&CharacterStyle>,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<bool, LayoutHelperError> {
    let (Some(one), Some(two)) = (style1, style2) else {
        return Ok(style1.is_none() && style2.is_none());
    };
    let size2 = two.font_size.unwrap_or_default();
    if one.font_key != two.font_key
        || !(0.7 < (one.font_size.unwrap_or_default() / size2).abs()
            && (one.font_size.unwrap_or_default() / size2).abs() < 1.3)
    {
        return Ok(false);
    }
    is_same_graphic_state(one, two, graphic_states, graphic_ops)
}

pub fn is_same_style_except_font(
    style1: Option<&CharacterStyle>,
    style2: Option<&CharacterStyle>,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<bool, LayoutHelperError> {
    let (Some(one), Some(two)) = (style1, style2) else {
        return Ok(style1.is_none() && style2.is_none());
    };
    if (one.font_size.unwrap_or_default() - two.font_size.unwrap_or_default()).abs() >= 0.02 {
        return Ok(false);
    }
    if is_same_graphic_state(one, two, graphic_states, graphic_ops)? {
        return Ok(true);
    }
    let (GraphicState::Chain { tail: left, target_ctm: left_transform },
         GraphicState::Chain { tail: right, target_ctm: right_transform }) =
        (graphic_states.get(one.graphic_state), graphic_states.get(two.graphic_state))
    else {
        return Ok(false);
    };
    if left_transform != right_transform {
        return Ok(false);
    }
    let mut left_ops = collect_effective_ops(*left, graphic_ops).map_err(LayoutHelperError::GraphicState)?;
    let mut right_ops = collect_effective_ops(*right, graphic_ops).map_err(LayoutHelperError::GraphicState)?;
    retain_final_text_fill(&mut left_ops);
    retain_final_text_fill(&mut right_ops);
    Ok(left_ops == right_ops)
}

fn retain_final_text_fill(operations: &mut Vec<&GraphicOp>) {
    if operations.iter().any(|op| matches!(op, GraphicOp::Passthrough(_))) {
        return;
    }
    let mut color_space = None;
    let mut color_value = None;
    operations.retain(|&op| {
        match op {
            GraphicOp::FillColorSpace(_) | GraphicOp::FillGray(_) | GraphicOp::FillRgb { .. }
            | GraphicOp::FillCmyk { .. } => {
                color_space = Some(op);
                color_value = None;
            }
            GraphicOp::FillSc(_) | GraphicOp::FillScn(_) => color_value = Some(op),
            _ => return true,
        }
        false
    });
    operations.extend(color_space);
    operations.extend(color_value);
}

pub fn is_same_graphic_state(
    one: &CharacterStyle,
    two: &CharacterStyle,
    graphic_states: &GraphicStatePool,
    graphic_ops: &GraphicOpPool,
) -> Result<bool, LayoutHelperError> {
    if one.graphic_state == two.graphic_state {
        return Ok(true);
    }
    let left = graphic_states.get(one.graphic_state);
    let right = graphic_states.get(two.graphic_state);
    if graphic_states_equivalent(left, right, graphic_ops).map_err(LayoutHelperError::GraphicState)? {
        return Ok(true);
    }
    Ok(is_plain_black_fill(left, graphic_ops)? && is_plain_black_fill(right, graphic_ops)?)
}

fn is_plain_black_fill(state: &GraphicState, ops: &GraphicOpPool) -> Result<bool, LayoutHelperError> {
    let GraphicState::Chain { tail, .. } = state else {
        return Ok(false);
    };
    let mut black_fill = false;
    let mut black_stroke = true;
    for op in collect_effective_ops(*tail, ops).map_err(LayoutHelperError::GraphicState)? {
        match op {
            GraphicOp::FillGray(gray) => black_fill = *gray == 0.0,
            GraphicOp::FillRgb { r, g, b } => black_fill = (*r, *g, *b) == (0.0, 0.0, 0.0),
            GraphicOp::StrokeGray(gray) => black_stroke = *gray == 0.0,
            GraphicOp::StrokeRgb { r, g, b } => black_stroke = (*r, *g, *b) == (0.0, 0.0, 0.0),
            _ => return Ok(false),
        }
    }
    Ok(black_fill && black_stroke)
}

#[cfg(test)]
#[test]
fn translation_styles_compare_the_active_fill_without_losing_other_graphics() {
    use babeldoc_ir::{ColorArg, PdfMatrix, push_graphic_ops, GraphicOp::*};
    let mut ops = GraphicOpPool::new();
    let mut states = GraphicStatePool::new();
    let mut style = |sequence| CharacterStyle {
        graphic_state: push_graphic_ops(&mut ops, &mut states, sequence),
        font_key: Some("Body".into()),
        font_size: Some(10.0),
    };
    let graphics = |name: &str| ExtGState {
        name: name.into(),
        ctm: PdfMatrix { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: 0.0, f: 0.0 },
    };
    let ordinary = style(vec![graphics("opaque"), LineWidth(1.0), FillGray(0.0)]);
    let restored = style(vec![graphics("opaque"), LineWidth(1.0),
        FillRgb { r: 1.0, g: 0.0, b: 0.0 }, FillCmyk { c: 0.0, m: 1.0, y: 0.0, k: 0.0 }, FillGray(0.0)]);
    let translucent = style(vec![graphics("translucent"), LineWidth(1.0), FillGray(0.0)]);
    let colored = style(vec![graphics("opaque"), LineWidth(1.0), FillGray(0.4)]);
    let outlined = style(vec![graphics("opaque"), LineWidth(1.0), FillGray(0.0), TextRenderingMode(2)]);
    let profile = |name: &str| FillColorSpace(name.into());
    let value = FillScn(vec![ColorArg::Number(0.0); 3]);
    let profiled = style(vec![profile("rgb"), value.clone(), StrokeGray(0.5), graphics("opaque")]);
    let switched = style(vec![StrokeGray(0.5), FillGray(0.0), profile("rgb"), value.clone(), graphics("opaque")]);
    let other_profile = style(vec![StrokeGray(0.5), profile("lab"), value, graphics("opaque")]);
    let equivalent = |left, right| is_same_style_except_font(Some(left), Some(right), &states, &ops).unwrap();
    assert!(equivalent(&ordinary, &restored));
    assert!(equivalent(&profiled, &switched));
    assert!(!equivalent(&profiled, &other_profile));
    for distinct in [&translucent, &colored, &outlined] {
        assert!(!equivalent(&ordinary, distinct));
    }
}

#[cfg(test)]
#[test]
fn a_caption_edge_glyph_inside_a_table_belongs_to_the_table() {
    let table = BoundingBox { x: 10., y: 40., x2: 90., y2: 80. };
    let caption = BoundingBox { x: 8., y: 24., x2: 95., y2: 42. };
    let denominator = BoundingBox { x: 36., y: 41.8, x2: 38., y2: 45. };
    let punctuation = BoundingBox { x: 36., y: 36., x2: 38., y2: 43. };
    let shared = BoundingBox { x: 36., y: 40., x2: 38., y2: 42. };
    assert!(table_owns_caption_edge_glyph(&denominator, &caption, &table));
    assert!(!table_owns_caption_edge_glyph(&punctuation, &caption, &table));
    assert!(!table_owns_caption_edge_glyph(&shared, &caption, &table));
    let above = BoundingBox { y: 79., y2: 95., ..caption };
    let numerator = BoundingBox { y: 76., y2: 79.1, ..denominator };
    assert!(table_owns_caption_edge_glyph(&numerator, &above, &table));
    let outside_column = BoundingBox { x: 91., x2: 93., ..denominator };
    assert!(!table_owns_caption_edge_glyph(&outside_column, &caption, &table));
}

#[cfg(test)]
#[test]
fn text_returns_to_black_after_a_colored_link() {
    use babeldoc_ir::{push_graphic_ops, GraphicOp::*};
    let mut ops = GraphicOpPool::new();
    let mut states = GraphicStatePool::new();
    let mut style = |sequence| CharacterStyle {
        graphic_state: push_graphic_ops(&mut ops, &mut states, sequence),
        font_key: Some("Body".into()),
        font_size: Some(10.0),
    };
    let link_fill = FillRgb { r: 0.0, g: 0.4, b: 0.7 };
    let link_stroke = StrokeRgb { r: 0.0, g: 0.4, b: 0.7 };
    let body = style(vec![FillGray(0.0), StrokeGray(0.0)]);
    let restored = style(vec![link_fill.clone(), link_stroke.clone(), FillGray(0.0), StrokeGray(0.0)]);
    let link = style(vec![FillGray(0.0), StrokeGray(0.0), link_fill, link_stroke.clone()]);
    let outline = style(vec![FillGray(0.0), link_stroke]);
    let stroke_only = style(vec![StrokeGray(0.0)]);
    let outlined = style(vec![FillGray(0.0), StrokeGray(0.0), TextRenderingMode(2)]);
    assert!(is_same_graphic_state(&body, &restored, &states, &ops).unwrap());
    for distinct in [link, outline, stroke_only, outlined] {
        assert!(!is_same_graphic_state(&body, &distinct, &states, &ops).unwrap());
    }
}

#[cfg(test)]
#[test]
fn reference_fragment_regions_have_a_single_translatable_owner() {
    let broad=LayoutRegionEntry{id:LayoutId(1),class_name:"reference".into(),bounding_box:Some(BoundingBox{x:0.,y:0.,x2:100.,y2:100.})};
    let fragment=LayoutRegionEntry{id:LayoutId(2),class_name:"reference_entry:9:0".into(),bounding_box:Some(BoundingBox{x:5.,y:5.,x2:95.,y2:95.})};
    let (index,map)=LayoutIndex::build(&[broad,fragment]).unwrap();
    let glyph=CharacterInput{bounding_box:Some(BoundingBox{x:20.,y:20.,x2:25.,y2:30.}),visual_bbox:Some(BoundingBox{x:20.,y:20.,x2:25.,y2:30.}),char_unicode:Some("A".into()),is_synthetic_space:false};
    let selected=get_character_layout(&glyph,&index,&map).unwrap().unwrap();
    assert_eq!(selected.id,LayoutId(2));
    assert!(is_text_layout(Some(&selected)));
    assert!(!is_text_layout(Some(&Layout::new(LayoutId(1),"reference"))));
}

#[cfg(test)]
#[test]
fn reference_edge_does_not_capture_glyphs_inside_a_heading() {
    let region = |id, label: &str, x2, y, y2| LayoutRegionEntry {
        id: LayoutId(id), class_name: label.into(),
        bounding_box: Some(BoundingBox { x: 0., x2, y, y2 }),
    };
    let (index, map) = LayoutIndex::build(&[
        region(1, "reference", 100., 0., 80.),
        region(2, "reference_entry:3:0", 100., 40., 60.),
        region(3, "paragraph_title", 50., 56., 75.),
        region(4, "fallback_line", 100., 58., 70.),
    ]).unwrap();
    for (x, y, expected) in [(12., 59.9, 3), (12., 54., 2), (67., 59.9, 2)] {
        let bounds = BoundingBox { x, y, x2: x + 4., y2: y + 8. };
        let glyph = CharacterInput {
            bounding_box: Some(bounds), visual_bbox: Some(bounds),
            char_unicode: Some("g".into()), is_synthetic_space: false,
        };
        assert_eq!(get_character_layout(&glyph, &index, &map).unwrap().unwrap().id, LayoutId(expected));
    }
}

#[cfg(test)]
#[test]
fn thin_filled_rules_and_hairlines_share_the_formula_boundary() {
    let formula = BoundingBox { x: 10., y: 20., x2: 45., y2: 40. };
    for height in [0., 0.4, 0.6, 0.75] {
        let rule = BoundingBox { x: 12., y: 29., x2: 43., y2: 29. + height };
        assert!(flat_curve_overlaps_box(&rule, &formula));
    }
    let block = BoundingBox { x: 12., y: 29., x2: 43., y2: 31. };
    assert!(!flat_curve_overlaps_box(&block, &formula));
}

#[cfg(test)]
#[test]
fn display_rules_at_the_layout_edge_are_distinct_from_text_underlines() {
    let formula = BoundingBox { x: 12., y: 10., x2: 100., y2: 38. };
    let body = BoundingBox { x: 4., y: 37., x2: 125., y2: 70. };
    let (index, map) = LayoutIndex::build(&[
        LayoutRegionEntry {
            id: LayoutId(1), class_name: "isolate_formula".into(), bounding_box: Some(formula),
        },
        LayoutRegionEntry {
            id: LayoutId(2), class_name: "plain text".into(), bounding_box: Some(body),
        },
    ]).unwrap();
    for (left, right, baseline, protected) in [
        (30., 85., 38.5, true),
        (20., 80., 23., true),
        (30., 85., 42., false),
        (102., 118., 38.5, false),
        (4., 125., 38.5, false),
    ] {
        let rule = BoundingBox { x: left, y: baseline, x2: right, y2: baseline };
        assert_eq!(is_curve_in_figure_table_layout_with_threshold(
            Some(&rule), &index, &map, 0.9,
        ).unwrap(), protected, "{rule:?}");
    }
}

#[cfg(test)]
#[test]
fn zero_height_rules_are_protected_inside_table_and_code_regions() {
    let curve = BoundingBox {
        x: 20.0,
        y: 50.0,
        x2: 70.0,
        y2: 50.0,
    };
    for class_name in ["table", "code_algo_hybrid"] {
        let layout = LayoutRegionEntry {
            id: LayoutId(1),
            class_name: class_name.to_owned(),
            bounding_box: Some(BoundingBox {
                x: 10.0,
                y: 40.0,
                x2: 90.0,
                y2: 60.0,
            }),
        };
        let (index, map) = LayoutIndex::build(&[layout]).unwrap();
        assert!(
            is_curve_in_figure_table_layout_with_threshold(
                Some(&curve),
                &index,
                &map,
                0.9,
            )
            .unwrap(),
            "{class_name}"
        );
    }
}
