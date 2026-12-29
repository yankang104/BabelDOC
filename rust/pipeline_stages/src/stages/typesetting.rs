//! Paragraph drafts and document-wide typesetting over `babeldoc-ir`.
use crate::shared::layout_helper::{CharacterLike, Layout, decode_status_text, default_line_spacing, is_cjk_target, reference_entry_label};
use crate::translation::glossary::abbreviations;
use crate::translation::ordinary::{skip_translation_to_add_debug_information, tr_content_to_adi_content};
use crate::translation::python_semantics::python_strip;
use crate::{StageContext, StageError};
use babeldoc_font_core::{FontFace, FontMapper, SourceFontStyle};
use babeldoc_ir::{
    AddDebugInformationIrDocument, AddDebugInformationParagraph,
    AddDebugInformationParagraphContent, BoundingBox, CharacterStyle, DebugRectangleGeometry,
    FontPool, FormulaPool, GraphicOp, GraphicState, GraphicStateId, ParagraphId, ParagraphOrigin,
    ParagraphTranslationOutcome, ParagraphTypesettingOutcome, RenderOrder, RenderScope, StyleId,
    StylePool, StylesAndFormulasCharacter, StylesAndFormulasCharacterPayload,
    StylesAndFormulasCurve, StylesAndFormulasFormInstance, StylesAndFormulasIrDocument,
    TranslationIrDocument, TranslationParagraph, TypesettingCharacter, TypesettingCharacterPayload, TypesettingCurve,
    TypesettingFormInstance, TypesettingIrDocument, TypesettingIrPage, TypesettingParagraph,
    TypesettingParagraphContent, push_graphic_op_chain,
};
use log::{error, warn};
use regex::Regex;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

mod typography;
use typography::{Alignment, ParagraphPlan, Role, RoleStyle, page_plans};

const LOG_TARGET: &str = "babeldoc.format.pdf.document_il.midend.typesetting";
const REFERENCE_SCALES: [f64; 4] = [1.0, 0.95, 0.90, 0.85];

#[derive(Clone, Copy)]
struct ReferenceColumn {
    left: f64,
    bottom: f64,
    right: f64,
    top: f64,
}

#[derive(Clone, Copy)]
enum LineIndent {
    None,
    FirstLine,
    Hanging { body_start: usize, width: f64 },
}

fn need<T>(v: Option<T>, s: &str) -> Result<T, StageError> {
    v.ok_or_else(|| StageError::failed(s))
}

#[derive(Clone)]
struct LocalStyle {
    font_key: Option<String>,
    font_size: Option<f64>,
    graphic_state: GraphicStateId,
}

#[derive(Clone)]
enum LocalCharSource {
    Source {
        original_style: StyleId,
        cid: i64,
        decode: babeldoc_ir::UnicodeDecodeStatus,
        visual_bbox: BoundingBox,
        scope: RenderScope,
        render_mode: babeldoc_ir::SourceRenderMode,
        visibility: babeldoc_ir::SourceVisibilitySignals,
    },
    Synthetic {
        original_style: StyleId,
        visual_bbox: BoundingBox,
    },
}

#[derive(Clone)]
struct LocalCharacter {
    source: LocalCharSource,
    link_anchor_id: Option<i64>,
    horizontal_aspect: Option<f64>,
    r#box: BoundingBox,
    visual_bbox: Option<BoundingBox>,
    pdf_style: LocalStyle,
    char_unicode: Option<String>,
    scale: Option<f64>,
    vertical: bool,
    advance: f64,
    is_debug_overlay: bool,
    is_passthrough_unit: bool,
}

impl CharacterLike for LocalCharacter {
    fn char_bounding_box(&self) -> Option<BoundingBox> { Some(self.r#box) }
    fn char_visual_bbox(&self) -> Option<BoundingBox> { self.visual_bbox }
    fn char_unicode_cow(&self) -> Option<std::borrow::Cow<'_, str>> {
        self.char_unicode.as_deref().map(std::borrow::Cow::Borrowed)
    }
    fn is_synthetic_space(&self) -> bool {
        matches!(self.source, LocalCharSource::Synthetic { .. })
    }
}

#[derive(Clone)]
struct LocalFormula {
    r#box: BoundingBox,
    pdf_character: Vec<LocalCharacter>,
    pdf_curve: Vec<LocalCurve>,
    pdf_form: Vec<LocalForm>,
    x_offset: f64,
    y_offset: f64,
    x_advance: f64,
}

impl LocalFormula {
    fn avoid_translated_glyph(&mut self, previous: &TypesettingUnit) -> Result<(), StageError> {
        if self.x_offset >= 0. || previous.unicode.is_none() || previous.calc_is_space() {
            return Ok(());
        }
        let placement = previous.calc_box_value()?;
        let ink = previous.glyph_ink(placement);
        let right = ink.x2 - placement.x2;
        let baseline = self.r#box.y - self.y_offset;
        for glyph in &self.pdf_character {
            if glyph.is_synthetic_space() || glyph.char_unicode.as_deref().is_some_and(|text| text.trim().is_empty()) {
                continue;
            }
            let bounds = need(glyph.visual_bbox, "formula character has no visual box")?;
            if bounds.y2 - baseline > ink.y && bounds.y - baseline < ink.y2
                && bounds.x - self.r#box.x + self.x_offset < right
            {
                let left = bounds.x.min(glyph.r#box.x);
                self.x_offset = self.x_offset.max(self.r#box.x - left + right.max(0.));
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct LocalCurve {
    source: StylesAndFormulasCurve,
    r#box: BoundingBox,
    relocation_transform: Option<[f64; 6]>,
}

#[derive(Clone)]
struct LocalForm {
    source: StylesAndFormulasFormInstance,
    r#box: BoundingBox,
    relocation_transform: Option<[f64; 6]>,
}

fn read_sf_character(
    c: &StylesAndFormulasCharacter,
    styles: &StylePool,
    is_debug_overlay: bool,
) -> LocalCharacter {
    let style = styles.get(*c.style());
    let local_style = LocalStyle {
        font_key: style.font_key.clone(),
        font_size: style.font_size,
        graphic_state: style.graphic_state,
    };
    let (source, visual_bbox, char_unicode) = match c.payload() {
        StylesAndFormulasCharacterPayload::SourceGlyph {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
        } => (
            LocalCharSource::Source {
                original_style: *c.style(),
                cid: *cid,
                decode: decode.clone(),
                visual_bbox: *visual_bbox,
                scope: scope.clone(),
                render_mode: *render_mode,
                visibility: *visibility,
            },
            Some(*visual_bbox),
            Some(decode_status_text(decode).into_owned()),
        ),
        StylesAndFormulasCharacterPayload::SyntheticSpace { visual_bbox } => (
            LocalCharSource::Synthetic {
                original_style: *c.style(),
                visual_bbox: *visual_bbox,
            },
            Some(*visual_bbox),
            Some(" ".into()),
        ),
    };
    LocalCharacter {
        source,
        link_anchor_id: *c.link_anchor_id(),
        horizontal_aspect: *c.horizontal_aspect(),
        r#box: *c.bounding_box(),
        visual_bbox,
        pdf_style: local_style,
        char_unicode,
        scale: *c.scale(),
        vertical: *c.vertical(),
        advance: *c.advance(),
        is_debug_overlay,
        is_passthrough_unit: true,
    }
}

fn read_formula(f: &babeldoc_ir::Formula, styles: &StylePool) -> LocalFormula {
    let characters = f
        .characters
        .iter()
        .map(|c| read_sf_character(c, styles, false))
        .collect();
    let curves = f
        .curves
        .iter()
        .map(|c| LocalCurve {
            r#box: *c.bounding_box(),
            relocation_transform: None,
            source: c.clone(),
        })
        .collect();
    let forms = f
        .forms
        .iter()
        .map(|form| LocalForm {
            r#box: *form.bounding_box(),
            relocation_transform: None,
            source: form.clone(),
        })
        .collect();
    LocalFormula {
        r#box: f.bounding_box,
        pdf_character: characters,
        pdf_curve: curves,
        pdf_form: forms,
        x_offset: f.x_offset,
        y_offset: f.y_offset,
        x_advance: f.x_advance,
    }
}

fn update_formula_data(f: &mut LocalFormula) -> Result<(), StageError> {
    let ignored = |c: &LocalCharacter| {
        matches!(c.source, LocalCharSource::Synthetic { .. })
            || crate::shared::layout_helper::HEIGHT_NOT_USFUL_CHAR_IN_CHAR
                .iter()
                .any(|s| s.is_some_and(|s| c.char_unicode.as_deref() == Some(s)))
    };
    if f.pdf_character.is_empty() {
        let (x, y, x2, y2) = bounds(f.pdf_form.iter().map(|form| &form.r#box)
            .chain(f.pdf_curve.iter().map(|curve| &curve.r#box)))?;
        f.r#box = BoundingBox { x, y, x2, y2 };
        return Ok(());
    }
    let eligible = f.pdf_character.iter().any(|c| !ignored(c));
    let (mut x, mut y, mut x2, mut y2) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    for c in &f.pdf_character {
        let vb = need(c.visual_bbox, "formula character has no visual box")?;
        x = x.min(vb.x);
        x2 = x2.max(vb.x2);
        if !eligible || !ignored(c) {
            y = y.min(vb.y);
            y2 = y2.max(vb.y2);
        }
    }
    f.r#box = BoundingBox { x, y, x2, y2 };
    Ok(())
}

// Note `'-·` spans ASCII/Latin codepoints 0x27..=0xb7 (`F4-regex`).
const LINE_BREAK_PATTERN: &str = r"^[a-zA-Z0-9\x{00c0}-\x{00ff}\x{0100}-\x{017f}\x{0180}-\x{024f}\x{1e00}-\x{1eff}\x{2c60}-\x{2c7f}\x{a720}-\x{a7ff}\x{ab30}-\x{ab6f}\x{0250}-\x{02a0}\x{0400}-\x{04ff}\x{0300}-\x{036f}\x{0500}-\x{052f}\x{0370}-\x{03ff}\x{2de0}-\x{2dff}\x{a650}-\x{a69f}\x{1200}-\x{137f}\x{1380}-\x{139f}\x{2d80}-\x{2ddf}\x{ab00}-\x{ab2f}\x{1e7e0}-\x{1e7ff}\x{0e80}-\x{0eff}\x{0d00}-\x{0d7f}\x{0a80}-\x{0aff}\x{0e00}-\x{0e7f}\x{1000}-\x{109f}\x{aa60}-\x{aa7f}\x{a9e0}-\x{a9ff}\x{116d0}-\x{116ff}\x{0b80}-\x{0bff}\x{0c00}-\x{0c7f}\x{0b00}-\x{0b7f}\x{0530}-\x{058f}\x{10a0}-\x{10ff}\x{1c90}-\x{1cbf}\x{2d00}-\x{2d2f}\x{1780}-\x{17ff}\x{19e0}-\x{19ff}\x{10b00}-\x{10b3f}\x{1d00}-\x{1d7f}\x{1400}-\x{167f}\x{0b00}-\x{0b7f}\x{0780}-\x{07bf}\x{1e900}-\x{1e95f}\x{1c80}-\x{1c8f}\x{1e030}-\x{1e08f}\x{a000}-\x{a48f}\x{a490}-\x{a4cf}'-·ʻ]+$";

#[derive(Clone)]
struct TypesettingUnit {
    baseline_offset: f64,
    pub character: Option<LocalCharacter>,
    link_anchor_id: Option<i64>,
    pub formula: Option<LocalFormula>,
    pub unicode: Option<String>,
    pub font: Option<Arc<FontFace>>,
    pub font_size: Option<f64>,
    pub style: Option<LocalStyle>,
    pub scope: RenderScope,
    pub debug_info: bool,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub scale: Option<f64>,
    box_cache: Option<BoundingBox>,
    width_cache: Option<f64>,
    height_cache: Option<f64>,
    can_break_line_cache: Option<bool>,
    is_cjk_char_cache: Option<bool>,
    mixed_character_blacklist_cache: Option<bool>,
    is_space_cache: Option<bool>,
    is_hung_punctuation_cache: Option<bool>,
    cannot_end_cache: Option<bool>,
    continues_formula: bool,
    keep_together_end: Option<usize>,
    can_passthrough_cache: Option<bool>,
}

impl TypesettingUnit {
    pub fn from_character(character: LocalCharacter, scope: RenderScope, debug_info: bool) -> Self {
        let link_anchor_id = character.link_anchor_id;
        let mut unit = Self::empty(
            Some(character),
            None,
            None,
            None,
            None,
            None,
            scope,
            debug_info,
        );
        unit.link_anchor_id = link_anchor_id;
        unit
    }

    pub fn from_formula(formula: LocalFormula, scope: RenderScope) -> Self {
        Self::empty(None, Some(formula), None, None, None, None, scope, false)
    }

    fn from_unicode(
        unicode: String,
        font: Arc<FontFace>,
        font_size: f64,
        style: LocalStyle,
        scope: RenderScope,
        debug_info: bool,
    ) -> Self {
        Self::empty(
            None,
            None,
            Some(unicode),
            Some(font),
            Some(font_size),
            Some(style),
            scope,
            debug_info,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn empty(
        character: Option<LocalCharacter>,
        formula: Option<LocalFormula>,
        unicode: Option<String>,
        font: Option<Arc<FontFace>>,
        font_size: Option<f64>,
        style: Option<LocalStyle>,
        scope: RenderScope,
        debug_info: bool,
    ) -> Self {
        Self {
            baseline_offset: 0.,
            character,
            link_anchor_id: None,
            formula,
            unicode,
            font,
            font_size,
            style,
            scope,
            debug_info,
            x: None,
            y: None,
            scale: None,
            box_cache: None,
            width_cache: None,
            height_cache: None,
            can_break_line_cache: None,
            is_cjk_char_cache: None,
            mixed_character_blacklist_cache: None,
            is_space_cache: None,
            is_hung_punctuation_cache: None,
            cannot_end_cache: None,
            continues_formula: false,
            keep_together_end: None,
            can_passthrough_cache: None,
        }
    }

    pub fn try_get_unicode(&self) -> Option<&str> {
        if let Some(ch) = &self.character {
            ch.char_unicode.as_deref()
        } else if self.formula.is_some() {
            None
        } else {
            self.unicode.as_deref()
        }
    }

    fn cached<T: Copy>(cache: &mut Option<T>, value: impl FnOnce() -> T) -> T {
        *cache.get_or_insert_with(value)
    }

    pub fn calc_mixed_character_blacklist(&self) -> bool {
        matches!(
            self.try_get_unicode(),
            Some("。" | "，" | "：" | "？" | "！")
        )
    }

    pub fn mixed_character_blacklist(&mut self) -> bool {
        let value = self.calc_mixed_character_blacklist();
        Self::cached(&mut self.mixed_character_blacklist_cache, || value)
    }

    pub fn calc_can_break_line(&self) -> bool {
        babeldoc_ir::known_wrong!(
            id = "F4-regex",
            stage = "Typesetting",
            summary = "Uses unescaped character range `'-·` (U+0027..=U+00B7) in LINE_BREAK_PATTERN, misclassifying punctuation/digits as Latin word continuations",
            stage2_note = "Escape hyphen in LINE_BREAK_PATTERN character class in M4",
        );
        let Some(text) = self.try_get_unicode() else {
            return true;
        };
        static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        !RE.get_or_init(|| Regex::new(LINE_BREAK_PATTERN).expect("literal line-break regex"))
            .is_match(text)
    }

    pub fn can_break_line(&mut self) -> bool {
        let value = self.calc_can_break_line();
        Self::cached(&mut self.can_break_line_cache, || value)
    }

    pub fn calc_is_cjk_char(&self) -> bool {
        self.try_get_unicode().is_some_and(Self::is_cjk_text)
    }

    fn is_cjk_text(text: &str) -> bool {
        if text.contains("(cid") || text.chars().count() != 1 {
            return false;
        }
        let ch = text.chars().next().unwrap();
        if "（）【】《》〔〕〈〉〖〗「」『』、。：？！，".contains(ch) {
            return true;
        }
        let cp = ch as u32;
        (0x3000..=0x303f).contains(&cp)
            || (0x3040..=0x309f).contains(&cp)
            || (0x30a0..=0x30ff).contains(&cp)
            || (0x3100..=0x312f).contains(&cp)
            || (0xac00..=0xd7af).contains(&cp)
            || (0x1100..=0x11ff).contains(&cp)
            || (0x3130..=0x318f).contains(&cp)
            || (0xa960..=0xa97f).contains(&cp)
            || (0xd7b0..=0xd7ff).contains(&cp)
            || (0x3190..=0x319f).contains(&cp)
            || (0x3200..=0x32ff).contains(&cp)
            || (0x3300..=0x33ff).contains(&cp)
            || (0x3400..=0x4dbf).contains(&cp)
            || (0x4e00..=0x9fff).contains(&cp)
            || (0x20000..=0x2a6df).contains(&cp)
            || (0x2a700..=0x2b73f).contains(&cp)
            || (0x2b740..=0x2b81f).contains(&cp)
            || (0x2b820..=0x2ceaf).contains(&cp)
            || (0x2ceb0..=0x2ebef).contains(&cp)
            || (0x2ebf0..=0x2ee5f).contains(&cp)
            || (0x30000..=0x3134f).contains(&cp)
            || (0x31350..=0x323af).contains(&cp)
            || (0xff01..=0xff60).contains(&cp)
            || (0xffe0..=0xffe6).contains(&cp)
            || (0x2e80..=0x2eff).contains(&cp)
            || (0x31c0..=0x31ef).contains(&cp)
            || (0x2f00..=0x2fdf).contains(&cp)
            || (0xfe10..=0xfe1f).contains(&cp)
            || (0xfe30..=0xfe4f).contains(&cp)
    }

    pub fn is_cjk_char(&mut self) -> bool {
        let value = self.calc_is_cjk_char();
        Self::cached(&mut self.is_cjk_char_cache, || value)
    }

    pub fn calc_is_space(&self) -> bool {
        self.formula.is_none() && self.try_get_unicode() == Some(" ")
    }

    pub fn is_space(&mut self) -> bool {
        let value = self.calc_is_space();
        Self::cached(&mut self.is_space_cache, || value)
    }

    pub fn calc_is_hung_punctuation(&self) -> bool {
        self.formula.is_none()
            && self.try_get_unicode().is_some_and(|s| {
                matches!(
                    s,
                    "," | "."
                        | ":"
                        | ";"
                        | "?"
                        | "!"
                        | "，"
                        | "。"
                        | "．"
                        | "、"
                        | "："
                        | "；"
                        | "！"
                        | "‼"
                        | "？"
                        | "⁇"
                        | "”"
                        | "’"
                        | "」"
                        | "』"
                        | ")"
                        | "]"
                        | "}"
                        | "）"
                        | "〕"
                        | "〉"
                        | "】"
                        | "〗"
                        | "］"
                        | "｝"
                        | "》"
                        | "～"
                        | "-"
                        | "–"
                        | "—"
                        | "·"
                        | "・"
                        | "‧"
                        | "/"
                        | "／"
                        | "⁄"
                )
            })
    }

    pub fn is_hung_punctuation(&mut self) -> bool {
        let value = self.calc_is_hung_punctuation();
        Self::cached(&mut self.is_hung_punctuation_cache, || value)
    }

    pub fn calc_is_cannot_appear_in_line_end_punctuation(&self) -> bool {
        self.formula.is_none()
            && self.try_get_unicode().is_some_and(|s| {
                matches!(
                    s,
                    "“" | "‘"
                        | "「"
                        | "『"
                        | "("
                        | "["
                        | "{"
                        | "（"
                        | "〔"
                        | "〈"
                        | "《"
                        | "〖"
                        | "〘"
                        | "〚"
                )
            })
    }

    pub fn is_cannot_appear_in_line_end_punctuation(&mut self) -> bool {
        let value = self.calc_is_cannot_appear_in_line_end_punctuation();
        Self::cached(&mut self.cannot_end_cache, || value)
    }

    pub fn box_value(&mut self) -> Result<BoundingBox, StageError> {
        if let Some(b) = self.box_cache {
            return Ok(b);
        }
        let placement = self.calc_box_value()?;
        self.box_cache = Some(placement);
        Ok(placement)
    }

    fn calc_box_value(&self) -> Result<BoundingBox, StageError> {
        let placement = if let Some(ch) = &self.character {
            let mut b = ch.r#box;
            if let Some(v) = ch.visual_bbox {
                b.y = v.y;
                b.y2 = v.y2;
            }
            b
        } else if let Some(f) = &self.formula {
            f.r#box
        } else {
            let width = self
                .font
                .as_ref()
                .and_then(|f| {
                    f.char_lengths(
                        self.unicode.as_deref().unwrap_or_default(),
                        self.font_size.unwrap_or_default(),
                    )
                    .first()
                    .copied()
                })
                .ok_or_else(|| StageError::Failed("font char_lengths returned no widths".into()))?;
            if self.x.is_none() || self.y.is_none() || self.scale.is_none() {
                BoundingBox {
                    x: 0.0,
                    y: 0.0,
                    x2: width,
                    y2: self.font_size.unwrap_or_default(),
                }
            } else {
                let x = self.x.expect("checked");
                let y = self.y.expect("checked");
                BoundingBox {
                    x,
                    y,
                    x2: x + width,
                    y2: y + self.font_size.unwrap_or_default(),
                }
            }
        };
        Ok(placement)
    }

    fn glyph_ink(&self, placement: BoundingBox) -> BoundingBox {
        let (Some(font), Some(text), Some(size)) = (&self.font, &self.unicode, self.font_size) else {
            return placement;
        };
        let Some([left, bottom, right, top]) = text.chars().next().and_then(|glyph| font.glyph_bounds(glyph, size)) else {
            return placement;
        };
        BoundingBox {
            x: placement.x + left, x2: placement.x + right,
            y: placement.y + bottom, y2: placement.y + top,
        }
    }

    fn visible_box(&mut self) -> Result<BoundingBox, StageError> {
        let placement = self.box_value()?;
        let ink = self.glyph_ink(placement);
        Ok(BoundingBox {
            x: placement.x.min(ink.x), x2: placement.x2.max(ink.x2),
            y: placement.y.min(ink.y), y2: placement.y2.max(ink.y2),
        })
    }

    fn collect_ink(&mut self, ink: &mut Vec<BoundingBox>) -> Result<(), StageError> {
        if let Some(formula) = &self.formula {
            for glyph in &formula.pdf_character {
                if !glyph.is_synthetic_space() && !glyph.char_unicode.as_deref().is_some_and(|text| !text.is_empty() && text.trim().is_empty()) {
                    ink.push(glyph.visual_bbox.unwrap_or(glyph.r#box));
                }
            }
            ink.extend(formula.pdf_curve.iter().map(|curve| curve.r#box));
            ink.extend(formula.pdf_form.iter().map(|form| form.r#box));
        } else if !self.is_space() {
            let placement = self.box_value()?;
            ink.push(self.glyph_ink(placement));
        }
        Ok(())
    }

    pub fn width(&mut self) -> Result<f64, StageError> {
        if let Some(v) = self.width_cache {
            return Ok(v);
        }
        let b = self.box_value()?;
        let v = b.x2 - b.x;
        self.width_cache = Some(v);
        Ok(v)
    }

    fn layout_width(&mut self) -> Result<f64, StageError> {
        if let Some(formula) = &self.formula && formula.x_advance > 0. {
            return Ok(formula.x_advance);
        }
        let gap = self.formula.as_ref().map_or(0., |formula| formula.x_offset.max(0.));
        Ok(self.width()? + gap)
    }

    pub fn height(&mut self) -> Result<f64, StageError> {
        if let Some(v) = self.height_cache {
            return Ok(v);
        }
        let b = self.box_value()?;
        let v = b.y2 - b.y;
        self.height_cache = Some(v);
        Ok(v)
    }

    pub fn try_resue_cache(&mut self, old: &TypesettingUnit) {
        self.is_cjk_char_cache = old.is_cjk_char_cache;
        self.can_break_line_cache = old.can_break_line_cache;
        self.is_space_cache = old.is_space_cache;
        self.is_hung_punctuation_cache = old.is_hung_punctuation_cache;
        self.cannot_end_cache = old.cannot_end_cache;
        self.can_passthrough_cache = old.can_passthrough_cache;
        self.mixed_character_blacklist_cache = old.mixed_character_blacklist_cache;
    }

    pub fn passthrough(&self) -> (Vec<LocalCharacter>, Vec<LocalCurve>, Vec<LocalForm>) {
        if let Some(c) = &self.character {
            (vec![c.clone()], vec![], vec![])
        } else if let Some(f) = &self.formula {
            (
                f.pdf_character.clone(),
                f.pdf_curve.clone(),
                f.pdf_form.clone(),
            )
        } else {
            error!(target: LOG_TARGET, "Cannot passthrough unicode. TypesettingUnit: {self}. ");
            error!(target: LOG_TARGET, "Cannot passthrough unicode. TypesettingUnit: {self}. ");
            (vec![], vec![], vec![])
        }
    }

    pub fn relocate(
        &mut self,
        x: f64,
        y: f64,
        scale: f64,
        debug_info: bool,
    ) -> Result<TypesettingUnit, StageError> {
        let y = y + self.baseline_offset * scale;
        if self.character.is_some() {
            let width = self.width()?;
            let height = self.height()?;
            let ch = self.character.as_ref().unwrap();
            let source_size = ch.pdf_style.font_size.ok_or_else(|| {
                StageError::Failed(
                    "unsupported operand type(s) for *: 'NoneType' and 'float'".into(),
                )
            })?;
            let new = LocalCharacter {
                source: ch.source.clone(),
                link_anchor_id: ch.link_anchor_id,
                horizontal_aspect: ch.horizontal_aspect,
                r#box: BoundingBox {
                    x,
                    y,
                    x2: x + width * scale,
                    y2: y + height * scale,
                },
                visual_bbox: None,
                pdf_style: LocalStyle {
                    font_key: ch.pdf_style.font_key.clone(),
                    font_size: Some(source_size * scale),
                    graphic_state: ch.pdf_style.graphic_state,
                },
                char_unicode: ch.char_unicode.clone(),
                scale: Some(scale),
                vertical: ch.vertical,
                advance: if ch.advance != 0.0 {
                    ch.advance * scale
                } else {
                    0.0
                },
                is_debug_overlay: debug_info,
                is_passthrough_unit: false,
            };
            let mut u = TypesettingUnit::from_character(new, self.scope.clone(), debug_info);
            u.try_resue_cache(self);
            Ok(u)
        } else if let Some(f) = &self.formula {
            let fx = f.r#box.x;
            let fy = f.r#box.y;
            let xo = f.x_offset;
            let yo = f.y_offset;
            let x_advance = f.x_advance;
            let mut chars = Vec::new();
            for ch in &f.pdf_character {
                let b = ch.r#box;
                let vb = need(ch.visual_bbox, "formula character has no visual box")?;
                let source_size = ch.pdf_style.font_size.ok_or_else(|| {
                    StageError::Failed(
                        "unsupported operand type(s) for *: 'NoneType' and 'float'".into(),
                    )
                })?;
                let relocated_box = BoundingBox {
                    x: x + (b.x - fx + xo) * scale,
                    y: y + (b.y - fy + yo) * scale,
                    x2: x + (b.x - fx + (b.x2 - b.x) + xo) * scale,
                    y2: y + (b.y - fy + (b.y2 - b.y) + yo) * scale,
                };
                let visual_box = BoundingBox {
                    x: x + (vb.x - fx + xo) * scale,
                    y: y + (vb.y - fy + yo) * scale,
                    x2: x + (vb.x - fx + (vb.x2 - vb.x) + xo) * scale,
                    y2: y + (vb.y - fy + (vb.y2 - vb.y) + yo) * scale,
                };
                let new_source = match &ch.source {
                    LocalCharSource::Source {
                        original_style,
                        cid,
                        decode,
                        scope,
                        render_mode,
                        visibility,
                        ..
                    } => LocalCharSource::Source {
                        original_style: *original_style,
                        cid: *cid,
                        decode: decode.clone(),
                        visual_bbox: visual_box,
                        scope: scope.clone(),
                        render_mode: *render_mode,
                        visibility: *visibility,
                    },
                    LocalCharSource::Synthetic { original_style, .. } => {
                        LocalCharSource::Synthetic {
                            original_style: *original_style,
                            visual_bbox: visual_box,
                        }
                    }
                };
                chars.push(LocalCharacter {
                    source: new_source,
                    link_anchor_id: ch.link_anchor_id,
                    horizontal_aspect: ch.horizontal_aspect,
                    r#box: relocated_box,
                    visual_bbox: Some(visual_box),
                    pdf_style: LocalStyle {
                        font_key: ch.pdf_style.font_key.clone(),
                        font_size: Some(source_size * scale),
                        graphic_state: ch.pdf_style.graphic_state,
                    },
                    char_unicode: ch.char_unicode.clone(),
                    scale: Some(scale),
                    vertical: ch.vertical,
                    advance: if ch.advance != 0.0 {
                        ch.advance * scale
                    } else {
                        0.0
                    },
                    is_debug_overlay: ch.is_debug_overlay,
                    is_passthrough_unit: false,
                });
            }
            let mut nf = LocalFormula {
                r#box: f.r#box,
                pdf_character: chars,
                pdf_curve: Vec::new(),
                pdf_form: Vec::new(),
                x_offset: xo * scale,
                y_offset: yo * scale,
                x_advance: x_advance * scale,
            };
            for curve in &f.pdf_curve {
                nf.pdf_curve
                    .push(relocate_curve(curve, fx, fy, x, y, scale, xo, yo));
            }
            for form in &f.pdf_form {
                nf.pdf_form
                    .push(relocate_form(form, fx, fy, x, y, scale, xo, yo));
            }
            update_formula_data(&mut nf)?;
            let mut u = TypesettingUnit::from_formula(nf, self.scope.clone());
            u.try_resue_cache(self);
            Ok(u)
        } else {
            let mut u = TypesettingUnit::from_unicode(
                self.unicode.clone().unwrap_or_default(),
                self.font
                    .clone()
                    .ok_or_else(|| StageError::Failed("unicode unit has no mapped font".into()))?,
                self.font_size.unwrap_or_default() * scale,
                self.style
                    .clone()
                    .ok_or_else(|| StageError::Failed("unicode unit has no style".into()))?,
                self.scope.clone(),
                self.debug_info,
            );
            u.x = Some(x);
            u.y = Some(y);
            u.scale = Some(scale);
            u.link_anchor_id = self.link_anchor_id;
            u.try_resue_cache(self);
            Ok(u)
        }
    }

    pub fn render(
        &mut self,
        styles: &mut StylePool,
    ) -> Result<(Vec<TypesettingCharacter>, Vec<LocalCurve>, Vec<LocalForm>), StageError> {
        if self.unicode.is_none() {
            let (cs, curves, forms) = self.passthrough();
            let rendered = cs
                .into_iter()
                .map(|c| materialize_local_char(&c, styles))
                .collect();
            return Ok((rendered, curves, forms));
        }
        let x = self.x.ok_or_else(|| {
            StageError::Failed("x position must be set, should be set by relocate".into())
        })?;
        let y = self.y.ok_or_else(|| {
            StageError::Failed("y position must be set, should be set by relocate".into())
        })?;
        let scale = self.scale.ok_or_else(|| {
            StageError::Failed("scale must be set, should be set by relocate".into())
        })?;
        let width = self.width()?;
        let size = self.font_size.unwrap_or_default();
        let font = self
            .font
            .as_ref()
            .ok_or_else(|| StageError::Failed("unicode unit has no mapped font".into()))?;
        let text = self.unicode.clone().unwrap_or_default();
        let gid = font.has_glyph(text.chars().next().unwrap_or('\0') as u32) as i64;
        let gs = self
            .style
            .as_ref()
            .ok_or_else(|| StageError::Failed("unicode unit has no style".into()))?
            .graphic_state;
        let style_id = styles.push(CharacterStyle {
            graphic_state: gs,
            font_key: Some(font.id().to_owned()),
            font_size: Some(size),
        });
        let mut ch = TypesettingCharacter::new(
            self.link_anchor_id,
            None,
            style_id,
            BoundingBox {
                x,
                y,
                x2: x + width,
                y2: y + size,
            },
            // Match 0.7.1 `sub_render_order: None -> LAST`: rendered OCR glyphs sort after `ocr_masks` `(LAST, i)`.
            RenderOrder::OcrForeground { sub: i64::MAX },
            width,
            false,
            Some(scale),
            self.debug_info,
            TypesettingCharacterPayload::RenderedGlyph {
                gid,
                char_unicode: text,
                scope: self.scope.clone(),
            },
        );
        ch.set_link_anchor_id(self.link_anchor_id);
        Ok((vec![ch], vec![], vec![]))
    }
}

impl std::fmt::Display for TypesettingUnit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.try_get_unicode().unwrap_or_default())
    }
}

fn materialize_local_char(c: &LocalCharacter, styles: &mut StylePool) -> TypesettingCharacter {
    let style_id = if c.is_passthrough_unit {
        match c.source {
            LocalCharSource::Source { original_style, .. }
            | LocalCharSource::Synthetic { original_style, .. } => original_style,
        }
    } else {
        styles.push(CharacterStyle {
            graphic_state: c.pdf_style.graphic_state,
            font_key: c.pdf_style.font_key.clone(),
            font_size: c.pdf_style.font_size,
        })
    };
    let payload = match &c.source {
        LocalCharSource::Source {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
            ..
        } => TypesettingCharacterPayload::SourceGlyph {
            cid: *cid,
            decode: decode.clone(),
            visual_bbox: *visual_bbox,
            scope: scope.clone(),
            render_mode: *render_mode,
            visibility: *visibility,
        },
        LocalCharSource::Synthetic { visual_bbox, .. } => {
            TypesettingCharacterPayload::SyntheticSpace {
                visual_bbox: *visual_bbox,
            }
        }
    };
    let mut character = TypesettingCharacter::new(
        c.link_anchor_id,
        c.horizontal_aspect,
        style_id,
        c.r#box,
        // Match 0.7.1 relocated `PdfCharacter::default()` (`sub_render_order: None -> LAST`).
        RenderOrder::OcrForeground { sub: i64::MAX },
        c.advance,
        c.vertical,
        c.scale,
        c.is_debug_overlay,
        payload,
    );
    character.set_link_anchor_id(c.link_anchor_id);
    character.set_horizontal_aspect(c.horizontal_aspect);
    character
}

fn bounds<'a>(
    boxes: impl Iterator<Item = &'a BoundingBox>,
) -> Result<(f64, f64, f64, f64), StageError> {
    let mut b = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    let mut n = 0;
    for x in boxes {
        b.0 = b.0.min(x.x);
        b.1 = b.1.min(x.y);
        b.2 = b.2.max(x.x2);
        b.3 = b.3.max(x.y2);
        n += 1;
    }
    if n == 0 {
        Err(StageError::Failed("min() arg is an empty sequence".into()))
    } else {
        Ok(b)
    }
}

fn fixed_source(outcome: &ParagraphTranslationOutcome) -> bool {
    matches!(outcome, ParagraphTranslationOutcome::Passthrough { .. })
}

fn reference_entry(origin: &ParagraphOrigin, outcome: &ParagraphTranslationOutcome) -> Option<(u64, u64)> {
    if fixed_source(outcome) { return None; }
    match origin {
        ParagraphOrigin::DocumentText { raw_layout_label, .. } => reference_entry_label(Some(raw_layout_label)),
        ParagraphOrigin::ContentFilterHint { .. } => None,
    }
}

fn is_reference(p: &TypesettingParagraph) -> bool {
    reference_entry(p.origin(), p.translation_outcome()).is_some()
}

fn reference_marker_end(units: &[TypesettingUnit]) -> Option<usize> {
    static NUMBER: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
        Regex::new(r"^\s*(?:\[\s*[0-9]{1,4}\s*\]|\(\s*[0-9]{1,4}\s*\)|[0-9]{1,4}[.)])\s*$").unwrap()
    });
    let mut prefix = String::new();
    for (index, unit) in units.iter().enumerate() {
        if let Some(formula) = &unit.formula {
            for character in &formula.pdf_character {
                prefix.push_str(character.char_unicode.as_deref()?);
            }
        } else {
            prefix.push_str(unit.try_get_unicode()?);
        }
        if NUMBER.is_match(&prefix) {
            let mut end = index + 1;
            while units.get(end).is_some_and(TypesettingUnit::calc_is_space) { end += 1; }
            return Some(end);
        }
        if !prefix.chars().all(|c| c.is_ascii_digit() || c.is_whitespace() || matches!(c, '[' | '(')) {
            break;
        }
    }
    None
}

fn same_box(left: &BoundingBox, right: &BoundingBox) -> bool {
    left.x == right.x && left.y == right.y && left.x2 == right.x2 && left.y2 == right.y2
}

fn relocate_curve(
    c: &LocalCurve,
    fx: f64,
    fy: f64,
    x: f64,
    y: f64,
    s: f64,
    xo: f64,
    yo: f64,
) -> LocalCurve {
    let b = c.r#box;
    let relocated_box = BoundingBox {
        x: x + (b.x - fx + xo) * s,
        y: y + (b.y - fy + yo) * s,
        x2: x + (b.x - fx + (b.x2 - b.x) + xo) * s,
        y2: y + (b.y - fy + (b.y2 - b.y) + yo) * s,
    };
    let tx = x + xo * s - fx * s;
    let ty = y + yo * s - fy * s;
    LocalCurve {
        source: c.source.clone(),
        r#box: relocated_box,
        relocation_transform: Some([s, 0.0, 0.0, s, tx, ty]),
    }
}

fn relocate_form(
    f: &LocalForm,
    fx: f64,
    fy: f64,
    x: f64,
    y: f64,
    s: f64,
    xo: f64,
    yo: f64,
) -> LocalForm {
    let b = f.r#box;
    let relocated_box = BoundingBox {
        x: x + (b.x - fx + xo) * s,
        y: y + (b.y - fy + yo) * s,
        x2: x + (b.x - fx + (b.x2 - b.x) + xo) * s,
        y2: y + (b.y - fy + (b.y2 - b.y) + yo) * s,
    };
    let tx = x + xo * s - fx * s;
    let ty = y + yo * s - fy * s;
    LocalForm {
        source: f.source.clone(),
        r#box: relocated_box,
        relocation_transform: Some([s, 0.0, 0.0, s, tx, ty]),
    }
}

fn into_typesetting_curve(c: LocalCurve) -> TypesettingCurve {
    let s = c.source;
    TypesettingCurve::new(
        c.r#box,
        *s.graphic_state(),
        *s.clip(),
        s.scope().clone(),
        s.render_order().clone(),
        *s.ctm(),
        c.relocation_transform,
        s.kind().clone(),
    )
}

fn into_typesetting_form(f: LocalForm) -> TypesettingFormInstance {
    let s = f.source;
    TypesettingFormInstance::new(
        f.r#box,
        *s.graphic_state(),
        *s.clip(),
        s.text_clip().clone(),
        *s.matrix(),
        s.payload().clone(),
        s.scope().clone(),
        s.render_order().clone(),
        f.relocation_transform,
    )
}

pub(crate) fn font_flag(value: Option<bool>) -> bool {
    value.unwrap_or(false)
}

#[derive(Default)]
struct FontTable {
    fonts: HashMap<(Option<u32>, String), SourceFontStyle>,
    xobjects: HashSet<u32>,
}

// ParagraphFinder allocates paragraph IDs independently on each page.
type Drafts = HashMap<(babeldoc_ir::PageNumber, ParagraphId), (ParagraphPlan, PreparedParagraphUnits)>;

pub struct DraftContext {
    pages: Vec<(TypesettingIrPage, FontTable, Vec<ParagraphPlan>)>,
    prepared: Drafts,
}

pub struct Typesetting {
    mapper: Arc<FontMapper>,
    is_cjk: bool,
    report_progress: bool,
    font_source_styles: HashMap<String, SourceFontStyle>,
    typography: HashMap<Role, RoleStyle>,
    page_offset: u64,
    original_crops: HashMap<u32, [f64; 4]>,
    drafts: Drafts,
}

#[derive(Clone, Copy)]
enum SourceFallback {
    MissingStyle,
    MissingGlyph,
}

#[derive(Default)]
struct PreparedParagraphUnits {
    units: Vec<TypesettingUnit>,
    fallback_source_content: Vec<AddDebugInformationParagraphContent>,
    fallback: Option<SourceFallback>,
    is_non_retryable: bool,
    trial: Option<(f64, bool)>,
    trial_expanded: bool,
}

impl PreparedParagraphUnits {
    fn fitted_outcome(&self, scale: f64, expanded_box: bool) -> ParagraphTypesettingOutcome {
        match self.fallback {
            Some(SourceFallback::MissingStyle) => ParagraphTypesettingOutcome::MissingStyleSkipped,
            Some(SourceFallback::MissingGlyph) => ParagraphTypesettingOutcome::PartialRenderFailed { scale },
            None => ParagraphTypesettingOutcome::Fitted { scale, expanded_box },
        }
    }
}

impl Typesetting {
    pub fn new(
        lang: &str,
        mapper: Arc<FontMapper>,
        report_progress: bool,
        font_source_styles: HashMap<String, SourceFontStyle>,
    ) -> Self {
        Self {
            mapper,
            is_cjk: is_cjk_target(lang),
            report_progress,
            font_source_styles,
            typography: HashMap::new(),
            page_offset: 0,
            original_crops: HashMap::new(),
            drafts: HashMap::new(),
        }
    }

    pub fn with_typography(mut self, value: Option<&serde_json::Value>) -> Result<Self, StageError> {
        self.typography = typography::styles(value)?;
        Ok(self)
    }

    pub fn with_page_offset(mut self, page_offset: u64) -> Self {
        self.page_offset = page_offset;
        self
    }

    pub fn with_original_crops(mut self, crops: HashMap<u32, [f64; 4]>) -> Self {
        self.original_crops = crops;
        self
    }

    pub fn draft_context(&self, doc: &StylesAndFormulasIrDocument) -> DraftContext {
        // Trials need the original obstacles and font/formula pools, but no copy of the body glyphs.
        let pages = doc.pages().iter().map(|source| {
            let paragraphs = source.paragraphs().iter().map(|p| TypesettingParagraph::new(
                vec![], *p.id(), p.origin().clone(), *p.bounding_box(), *p.bounding_box(), *p.style(),
                vec![], p.scope().clone(), None, None, *p.vertical(), *p.first_line_indent(),
                *p.render_order(), *p.ocr_state(), *p.bg_rgb(),
                crate::translation::ordinary::build_skipped_translation_outcome(
                    &[], babeldoc_ir::SkipTranslationReason::SkipTranslationFlag),
                ParagraphTypesettingOutcome::PassthroughPreserved,
            )).collect();
            let page = TypesettingIrPage::new(
                *source.page_number(), *source.page_object_id(), *source.cropbox(), *source.ocr_signals(),
                source.xobjects().iter().cloned().map(|x| x.into_typesetting()).collect(),
                source.fonts().clone(), source.styles().clone(), source.formulas().clone(),
                source.layouts().iter().cloned().map(|l| l.into_typesetting()).collect(), vec![],
                source.debug_labels().iter().cloned().map(|l| l.into_typesetting(None, vec![])).collect(),
                paragraphs, source.ungrouped_characters().iter().cloned().map(|ch| {
                    let payload = ch.payload().clone().into_typesetting();
                    ch.into_typesetting(payload)
                }).collect(), vec![], source.forms().iter()
                    .filter(|form| crate::shared::layout_helper::is_image(form.payload()))
                    .cloned()
                    .map(|form| form.into_typesetting(None))
                    .collect(),
            );
            let fonts = self.font_map(&page, doc.fonts());
            let plans = page_plans(&page, self.visible_bounds(&page), self.page_offset, &self.typography);
            (page, fonts, plans)
        }).collect();
        DraftContext { pages, prepared: HashMap::new() }
    }

    pub fn draft_paragraph(&self, context: &mut DraftContext, page: usize, index: usize,
        mut paragraph: TranslationParagraph) -> Result<bool, StageError> {
        // Both translation paths send only accepted text. References flow together at final layout.
        if reference_entry(paragraph.origin(), paragraph.translation_outcome()).is_some() {
            return Ok(false);
        }
        let (page, fonts, plans) = &mut context.pages[page];
        let plan = plans[index];
        if self.needs_abbreviation_fonts(plan, *paragraph.ocr_state(), paragraph.unicode().as_deref()) {
            return Ok(false);
        }
        let content = tr_content_to_adi_content(std::mem::take(paragraph.content_mut()));
        let paragraph = paragraph.into_add_debug_information(content, vec![]);
        let mut prepared = self.prepare_paragraph_units(&paragraph, page.formulas(), page.styles(), fonts, plan)?;
        let measured = has_translated_unicode_unit(&prepared.units);
        if measured {
            prepared.trial = Some(self.measure_paragraph(page, index, &mut prepared, plan)?);
        }
        context.prepared.insert((*page.page_number(), *paragraph.id()), (plan, prepared));
        Ok(measured)
    }

    pub fn with_drafts(mut self, context: DraftContext) -> Self {
        self.drafts = context.prepared;
        self
    }

    // The writer uses the normalized IR cropbox as its coordinate origin.
    // Only layout should use the clip that will be restored after writing.
    fn original_crop(&self, page: &TypesettingIrPage) -> Option<BoundingBox> {
        self.original_crops.get(&page.page_number().0)
            .map(|&[x, y, x2, y2]| BoundingBox { x, y, x2, y2 })
    }

    fn visible_bounds(&self, page: &TypesettingIrPage) -> BoundingBox {
        self.original_crop(page).unwrap_or(*page.cropbox())
    }

    fn style_for(&self, role: Option<Role>) -> RoleStyle {
        role.and_then(|r| self.typography.get(&r)).copied().unwrap_or_default()
    }

    fn needs_abbreviation_fonts(&self, plan: ParagraphPlan, ocr: babeldoc_ir::ParagraphOcrState, text: Option<&str>) -> bool {
        plan.role == Some(Role::Body) && ocr == babeldoc_ir::ParagraphOcrState::VisibleVector
            && self.style_for(plan.role).uses_original_latin_font()
            && text.is_some_and(|text| abbreviations(text).next().is_some())
    }

    fn font_map(&self, page: &TypesettingIrPage, pool: &FontPool) -> FontTable {
        let read = |f: &babeldoc_ir::FontResource| SourceFontStyle {
            bold: font_flag(f.style_flags.bold),
            italic: font_flag(f.style_flags.italic),
            monospaced: font_flag(f.style_flags.monospace),
            serif: font_flag(f.style_flags.serif),
        };
        let mut out = FontTable::default();
        let mut fonts = Vec::new();
        for &fid in page.fonts() {
            if let Some(f) = pool.try_get(fid) {
                fonts.push((f.source_key.clone(), read(f)));
            }
        }
        for (id, s) in &fonts {
            out.fonts.insert((None, id.clone()), *s);
        }
        for obj in page.xobjects() {
            let xid = obj.xobj_id().0;
            out.xobjects.insert(xid);
            for (fid, s) in &fonts {
                out.fonts.insert((Some(xid), fid.clone()), *s);
            }
            for &fid in obj.fonts() {
                if let Some(f) = pool.try_get(fid) {
                    out.fonts.insert((Some(xid), f.source_key.clone()), read(f));
                }
            }
        }
        out
    }

    fn map_unicode_units(
        &self,
        unicode: &str,
        style_id: StyleId,
        scope: &RenderScope,
        styles: &StylePool,
        fonts: &FontTable,
        debug_info: bool,
        role: Option<Role>,
        link_anchor_id: Option<i64>,
    ) -> Result<(Vec<TypesettingUnit>, bool), StageError> {
        let style = styles.get(style_id);
        let Some(font_key) = style.font_key.clone() else {
            return Ok((Vec::new(), false));
        };
        let xobj_u32 = match scope {
            RenderScope::PageMainStream => None,
            RenderScope::FormXobject { xobj_id } => Some(xobj_id.0),
        };
        let asset = xobj_u32
            .is_none_or(|id| !fonts.xobjects.contains(&id))
            .then(|| self.mapper.font_by_id(&font_key))
            .flatten();
        let sf = if let Some(face) = asset {
            let t = face.traits();
            self.font_source_styles
                .get(&font_key)
                .or_else(|| self.font_source_styles.get(face.id()))
                .copied()
                .unwrap_or_else(|| {
                    let lower_id = font_key.to_lowercase();
                    SourceFontStyle {
                        bold: t.bold,
                        italic: t.italic,
                        monospaced: t.monospaced,
                        serif: lower_id.contains("serif") && !lower_id.contains("sans"),
                    }
                })
        } else {
            *fonts
                .fonts
                .get(&(
                    xobj_u32.filter(|id| fonts.xobjects.contains(id)),
                    font_key.clone(),
                ))
                .ok_or_else(|| StageError::failed(format!("font id {font_key:?} not found")))?
        };
        let size = style.font_size.unwrap_or_default();
        if size == 0. {
            return Err(StageError::failed(
                "Font size must be provided when unicode is provided",
            ));
        }
        let cached = LocalStyle {
            font_key: Some(font_key),
            font_size: Some(size),
            graphic_state: style.graphic_state,
        };
        let mut out = Vec::new();
        let mut missing_glyph = false;
        for ch in unicode.chars().filter(|c| *c != '\n') {
            let font = match self.style_for(role).family_for(ch) {
                Some(family) => self.mapper.map_with_family(sf, ch, family),
                None => self.mapper.map(sf, ch),
            };
            if let Some(font) = font {
                let mut unit = TypesettingUnit::from_unicode(
                    ch.to_string(),
                    font,
                    size,
                    cached.clone(),
                    scope.clone(),
                    debug_info,
                );
                unit.link_anchor_id = link_anchor_id;
                out.push(unit);
            } else if !ch.is_whitespace() {
                missing_glyph = true;
            }
        }
        Ok((out, missing_glyph))
    }

    fn map_paragraph_content(
        &self,
        p: &AddDebugInformationParagraph,
        content: &[AddDebugInformationParagraphContent],
        formulas: &FormulaPool,
        styles: &StylePool,
        fonts: &FontTable,
        plan: ParagraphPlan,
        reference: bool,
    ) -> Result<(Vec<TypesettingUnit>, Option<SourceFallback>), StageError> {
        let is_debug_overlay = matches!(p.origin(), ParagraphOrigin::ContentFilterHint { .. });
        let mut out = Vec::new();
        // Rich-text superscripts are ordinary glyphs. Preserve their source rise
        // relative to the closest full-size character on the same physical line.
        // The paragraph's most frequent *style* may be the marker style when
        // every superscript has its own link. Use the size of the name spans.
        let main_size = if plan.byline {
            p.source_content().iter().filter_map(|part| match part {
                AddDebugInformationParagraphContent::StyledSourceText { value } => {
                    styles.get(*value.style()).font_size
                }
                _ => None,
            }).fold(0., f64::max)
        } else { 0. };
        let mut baselines = Vec::new();
        if plan.byline && main_size > 0. {
            for part in p.source_content() {
                if let AddDebugInformationParagraphContent::StyledSourceText { value } = part {
                    baselines.extend(value.characters().iter().filter(|c| {
                        styles.get(*c.style()).font_size.is_some_and(|s| s >= 0.9 * main_size)
                    }).map(|c| *c.bounding_box()));
                }
            }
        }
        let mut consumed_prefix = 0;
        for (index, comp) in content.iter().enumerate() {
            match comp {
                AddDebugInformationParagraphContent::StyledSourceText { value } => {
                    let chars = value.characters();
                    let mut skip_base = false;
                    for (i, ch) in chars.iter().enumerate() {
                        if std::mem::take(&mut skip_base) { continue; }
                        let sf_ch = to_sf_from_add_debug_char(ch);
                        if reference && let Some((base, base_first)) =
                            Self::reference_accent_base(&sf_ch, &chars[..i], &chars[i + 1..])
                        {
                            if base_first { out.pop(); } else { skip_base = true; }
                            out.push(Self::reference_accent_unit(&sf_ch, &base, base_first, styles, p.scope())?);
                            continue;
                        }
                        let mut unit = TypesettingUnit::from_character(
                            read_sf_character(&sf_ch, styles, is_debug_overlay),
                            p.scope().clone(),
                            is_debug_overlay,
                        );
                        if plan.byline && styles.get(*ch.style()).font_size.is_some_and(|s| s < 0.85 * main_size) {
                            let b = ch.bounding_box();
                            let distance = |r: &BoundingBox| (r.x2 - b.x).abs() + 3. * (r.y - b.y).abs();
                            if let Some(r) = baselines.iter().filter(|r| (r.y - b.y).abs() < main_size * 0.8)
                                .min_by(|a, b| distance(a).total_cmp(&distance(b))) {
                                unit.baseline_offset = (b.y - r.y).max(0.);
                            }
                        }
                        out.push(unit);
                    }
                }
                AddDebugInformationParagraphContent::TranslatedText { value } => {
                    let Some(style_id) = value.style().filter(|id| styles.get(*id).font_key.is_some()) else {
                        return Ok((Vec::new(), Some(SourceFallback::MissingStyle)));
                    };
                    let text = &value.unicode()[std::mem::take(&mut consumed_prefix)..];
                    let append = |s: &str, out: &mut Vec<TypesettingUnit>| -> Result<bool, StageError> {
                        let (units, missing) = self.map_unicode_units(
                            s, style_id, p.scope(), styles, fonts, is_debug_overlay, plan.role, *value.link_anchor_id(),
                        )?;
                        out.extend(units);
                        Ok(missing)
                    };
                    let mut start = 0;
                    if reference {
                        for (range, unit) in Self::reference_inline_accents(p, text, *value.link_anchor_id(), styles)? {
                            if append(&text[start..range.start], &mut out)? {
                                return Ok((Vec::new(), Some(SourceFallback::MissingGlyph)));
                            }
                            out.push(unit);
                            start = range.end;
                        }
                    }
                    if append(&text[start..], &mut out)? {
                        return Ok((Vec::new(), Some(SourceFallback::MissingGlyph)));
                    }
                }
                AddDebugInformationParagraphContent::Formula { id } => {
                    let f = formulas
                        .try_get(*id)
                        .ok_or_else(|| StageError::failed("formula missing in FormulaPool"))?;
                    if reference && let Some((mark, base, base_first, remove, skip)) =
                        Self::reference_formula_accent(p, *id, f, &out, content.get(index + 1))
                    {
                        out.truncate(out.len() - remove);
                        consumed_prefix = skip;
                        out.push(Self::reference_accent_unit(mark, &base, base_first, styles, p.scope())?);
                        continue;
                    }
                    let mut formula = read_formula(f, styles);
                    if let Some(previous) = out.last() {
                        formula.avoid_translated_glyph(previous)?;
                    }
                    formula.x_advance = 0.;
                    let mut unit = TypesettingUnit::from_formula(formula, p.scope().clone());
                    // StylesAndFormulas appends adjacent fragments consecutively to the page pool.
                    // Drafts omit source_content, but reordering preserves these source IDs.
                    unit.continues_formula = f.continues_previous && index > 0
                        && matches!(&content[index - 1], AddDebugInformationParagraphContent::Formula { id: left }
                            if left.0 + 1 == id.0);
                    out.push(unit);
                    mark_subscript_base(&mut out, f);
                }
            }
        }
        Ok((out, None))
    }

    fn reference_diacritics() -> &'static Regex {
        static DIACRITICS: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
            Regex::new(r"[\p{Diacritic}\p{M}]").unwrap()
        });
        &DIACRITICS
    }

    fn reference_accent_base(
        mark: &StylesAndFormulasCharacter,
        left: &[babeldoc_ir::AddDebugInformationCharacter],
        right: &[babeldoc_ir::AddDebugInformationCharacter],
    ) -> Option<(StylesAndFormulasCharacter, bool)> {
        use std::sync::LazyLock;
        static SPACING: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"^[\p{Diacritic}&&[\p{Sk}\p{Lm}]--[\p{Math}\p{Cased}]]$").unwrap()
        });
        let text = mark.char_unicode_cow()?;
        if !SPACING.is_match(&text) || *mark.vertical() {
            return None;
        }
        let StylesAndFormulasCharacterPayload::SourceGlyph { scope, .. } = mark.payload() else { return None };
        let candidate = |ch: &babeldoc_ir::AddDebugInformationCharacter| {
            let base = to_sf_from_add_debug_char(ch);
            let StylesAndFormulasCharacterPayload::SourceGlyph { scope: base_scope, .. } = base.payload() else { return None };
            (base_scope == scope && !*base.vertical() && !Self::reference_diacritics().is_match(&base.char_unicode_cow()?)
                && super::styles_and_formulas::accent_above_letter(mark, &base)).then_some(base)
        };
        let (base, base_first) = match (left.last().and_then(candidate), right.first().and_then(candidate)) {
            (Some(base), None) => (base, true),
            (None, Some(base)) => (base, false),
            _ => return None,
        };
        let (RenderOrder::Original { order: a, .. }, RenderOrder::Original { order: b, .. }) =
            (mark.render_order(), base.render_order()) else { return None };
        if a.abs_diff(*b) != 1 {
            return None;
        }
        let neighbors = left.iter().rev().skip(usize::from(base_first)).take(1)
            .chain(right.iter().skip(usize::from(!base_first)).take(1));
        let mut in_word = false;
        for ch in neighbors {
            let glyph = to_sf_from_add_debug_char(ch);
            let text = glyph.char_unicode_cow()?;
            if Self::reference_diacritics().is_match(&text) { return None; }
            in_word |= text.starts_with(char::is_alphabetic);
        }
        in_word.then_some((base, base_first))
    }

    fn reference_word(
        left: &[babeldoc_ir::AddDebugInformationCharacter],
        right: &[babeldoc_ir::AddDebugInformationCharacter],
    ) -> (String, String) {
        let letter = |ch: &babeldoc_ir::AddDebugInformationCharacter| {
            let babeldoc_ir::AddDebugInformationCharacterPayload::SourceGlyph { decode, .. } = ch.payload() else {
                return None;
            };
            let text = decode_status_text(decode);
            text.chars().next().filter(|c| c.is_alphabetic() && c.len_utf8() == text.len())
        };
        let prefix = left.iter().rev().map_while(letter).collect::<Vec<_>>();
        (prefix.into_iter().rev().collect(), right.iter().map_while(letter).collect())
    }

    fn reference_accent_unit(
        mark: &StylesAndFormulasCharacter,
        base: &StylesAndFormulasCharacter,
        base_first: bool,
        styles: &StylePool,
        scope: &RenderScope,
    ) -> Result<TypesettingUnit, StageError> {
        let bounds = *base.bounding_box();
        let pair = if base_first { [base, mark] } else { [mark, base] };
        let mut formula = LocalFormula {
            r#box: bounds, pdf_character: pair.map(|ch| read_sf_character(ch, styles, false)).into(),
            pdf_curve: Vec::new(), pdf_form: Vec::new(), x_offset: 0., y_offset: 0.,
            x_advance: bounds.x2 - bounds.x,
        };
        update_formula_data(&mut formula)?;
        formula.x_offset = formula.r#box.x - bounds.x;
        formula.y_offset = formula.r#box.y - bounds.y;
        Ok(TypesettingUnit::from_formula(formula, scope.clone()))
    }

    fn reference_formula_accent<'a>(
        p: &AddDebugInformationParagraph,
        id: babeldoc_ir::FormulaId,
        formula: &'a babeldoc_ir::Formula,
        previous: &[TypesettingUnit],
        following: Option<&AddDebugInformationParagraphContent>,
    ) -> Option<(&'a StylesAndFormulasCharacter, StylesAndFormulasCharacter, bool, usize, usize)> {
        use AddDebugInformationParagraphContent as Part;
        let (mark, gap) = match formula.characters.as_slice() {
            [mark] => (mark, None),
            [mark, gap] if gap.is_synthetic_space() => (mark, Some((gap, false))),
            [gap, mark] if gap.is_synthetic_space() => (mark, Some((gap, true))),
            _ => return None,
        };
        if formula.continues_previous || !formula.curves.is_empty() || !formula.forms.is_empty()
            || !formula.protection_reasons.is_empty()
        {
            return None;
        }
        let source = p.source_content();
        let position = source.iter().position(|part| matches!(part, Part::Formula { id: source_id } if *source_id == id))?;
        fn adjacent(part: Option<&Part>) -> &[babeldoc_ir::AddDebugInformationCharacter] {
            match part {
                Some(Part::StyledSourceText { value }) => value.characters(),
                _ => &[],
            }
        }
        let left = adjacent(source[..position].last());
        let right = adjacent(source.get(position + 1));
        let (base, base_first) = Self::reference_accent_base(mark, left, right)?;
        let (next, next_link) = match following {
            Some(Part::TranslatedText { value }) => (value.unicode().as_str(), *value.link_anchor_id()),
            _ => ("", None),
        };
        let (prefix, suffix) = Self::reference_word(left, right);
        let mut head = previous;
        let mut tail = next;
        if let Some((gap, leading)) = gap {
            let space = gap.bounding_box();
            let bounds = base.bounding_box();
            if space.x < bounds.x || space.x2 > bounds.x2 || space.y >= bounds.y2 || space.y2 <= bounds.y {
                return None;
            }
            if leading {
                if let Some((unit, rest)) = previous.split_last() && unit.unicode.as_deref() == Some(" ") {
                    head = rest;
                }
            } else if let Some(rest) = next.strip_prefix(' ') {
                tail = rest;
            }
            if prefix.is_empty() || suffix.is_empty() {
                return None;
            }
        }
        let mut units = head.iter().rev();
        for letter in prefix.chars().rev() {
            if units.next()?.unicode.as_deref()?.chars().next()? != letter { return None; }
        }
        let after = tail.strip_prefix(&suffix)?;
        let extended_left = left.len() > prefix.chars().count()
            && units.next().and_then(|unit| unit.unicode.as_deref()).is_some_and(|s| s.ends_with(char::is_alphabetic));
        let extended_right = right.len() > suffix.chars().count() && after.starts_with(char::is_alphabetic);
        let link = if base_first { head.last()?.link_anchor_id } else { next_link };
        if extended_left || extended_right || link != *base.link_anchor_id() {
            return None;
        }
        let letter = base.char_unicode_cow()?;
        let remove = previous.len() - head.len() + usize::from(base_first);
        let skip = next.len() - tail.len() + if base_first { 0 } else { letter.len() };
        Some((mark, base, base_first, remove, skip))
    }

    fn reference_inline_accents(
        p: &AddDebugInformationParagraph,
        text: &str,
        link: Option<i64>,
        styles: &StylePool,
    ) -> Result<Vec<(std::ops::Range<usize>, TypesettingUnit)>, StageError> {
        use AddDebugInformationParagraphContent as Part;
        static WORD: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
            Regex::new(r"[\p{L}\p{M}\p{Diacritic}]+").unwrap()
        });
        let mut pairs = Vec::new();
        if !Self::reference_diacritics().is_match(text) { return Ok(pairs); }
        let mut runs = Vec::new();
        let mut run = Vec::new();
        for part in p.source_content() {
            match part {
                Part::StyledSourceText { value } => run.extend_from_slice(value.characters()),
                _ => runs.push(std::mem::take(&mut run)),
            }
        }
        runs.push(run);
        for word in WORD.find_iter(text) {
            let token = word.as_str();
            let Some(hit) = Self::reference_diacritics().find(token) else { continue };
            let mut matches = p.content().iter().filter_map(|part| match part {
                Part::TranslatedText { value } => Some(value.unicode()),
                _ => None,
            }).flat_map(|s| WORD.find_iter(s)).filter(|m| m.as_str() == token);
            if matches.nth(1).is_some() { continue; }
            let mut candidates = runs.iter().flat_map(|chars| chars.iter().enumerate().filter_map(move |(i, ch)| {
                let mark = to_sf_from_add_debug_char(ch);
                if mark.char_unicode_cow()?.as_ref() != hit.as_str() { return None; }
                let (base, base_first) = Self::reference_accent_base(&mark, &chars[..i], &chars[i + 1..])?;
                let (prefix, suffix) = Self::reference_word(&chars[..i], &chars[i + 1..]);
                if *base.link_anchor_id() != link || *mark.link_anchor_id() != link
                    || token[..hit.start()] != prefix || token[hit.end()..] != suffix
                {
                    return None;
                }
                let width = base.char_unicode_cow()?.len();
                let start = word.start() + hit.start();
                let end = word.start() + hit.end();
                let range = if base_first { start - width..end } else { start..end + width };
                Some((range, mark, base, base_first))
            }));
            if let Some((range, mark, base, base_first)) = candidates.next()
                && candidates.next().is_none()
            {
                pairs.push((range, Self::reference_accent_unit(&mark, &base, base_first, styles, p.scope())?));
            }
        }
        Ok(pairs)
    }

    // Original line breaks are geometry, not glyphs. When the bibliography
    // flows into new columns, preserve word boundaries between whole units.
    fn reference_line_space(&self, left: &TypesettingUnit, right: &TypesettingUnit) -> Option<TypesettingUnit> {
        let last = left.character.as_ref().or_else(|| left.formula.as_ref()?.pdf_character.last())?;
        let first = right.character.as_ref().or_else(|| right.formula.as_ref()?.pdf_character.first())?;
        if !Layout::is_newline(Some(last), first) {
            return None;
        }
        let before = last.char_unicode.as_deref()?;
        let after = first.char_unicode.as_deref()?;
        if before.ends_with(char::is_whitespace) || after.starts_with(char::is_whitespace)
            || before.ends_with(['-', '\u{ad}', '‐', '‑', '(', '[', '{'])
            || after.starts_with([',', '.', ';', ':', ')', ']', '}'])
            || TypesettingUnit::is_cjk_text(before) || TypesettingUnit::is_cjk_text(after)
        {
            return None;
        }
        Some(TypesettingUnit::from_unicode(
            " ".into(), self.mapper.base_font(), last.pdf_style.font_size?,
            last.pdf_style.clone(), left.scope.clone(), false,
        ))
    }

    fn prepare_paragraph_units(
        &self,
        p: &AddDebugInformationParagraph,
        formulas: &FormulaPool,
        styles: &StylePool,
        fonts: &FontTable,
        plan: ParagraphPlan,
    ) -> Result<PreparedParagraphUnits, StageError> {
        if fixed_source(p.translation_outcome()) { return Ok(PreparedParagraphUnits::default()); }
        let is_non_retryable = match p.origin() {
            ParagraphOrigin::DocumentText { debug_id, .. } => debug_id.0.is_empty(),
            ParagraphOrigin::ContentFilterHint { .. } => true,
        };
        let bibliography = reference_entry(p.origin(), p.translation_outcome()).is_some();
        let map = |content, reference| self.map_paragraph_content(p, content, formulas, styles, fonts, plan, reference);
        let (mut units, fallback) = map(p.content(), bibliography)?;
        // References flow together across columns. Measure and place the complete
        // source entry in that flow when its translation cannot be rendered.
        if self.needs_abbreviation_fonts(plan, *p.ocr_state(), p.unicode().as_deref()) {
            let (source, _) = map(p.source_content(), false)?;
            preserve_abbreviation_fonts(&source, &mut units);
        }
        if fallback.is_some() && bibliography {
            for unit in map(p.source_content(), false)?.0 {
                if !unit.continues_formula
                    && let Some(space) = units.last().and_then(|last| self.reference_line_space(last, &unit))
                {
                    units.push(space);
                }
                units.push(unit);
            }
        }
        if bibliography || plan.role.is_some() { mark_short_spans(&mut units, bibliography); }
        // Keep consecutive fragments of the same expression on a fresh line when they fit.
        let mut end = 0;
        for group in units.chunk_by_mut(|_, right| right.continues_formula) {
            end += group.len();
            if group.len() > 1 {
                for unit in group { unit.keep_together_end = Some(end); }
            }
        }
        if self.is_cjk && plan.role == Some(Role::Body) && !plan.single_line {
            mark_body_tail(&mut units);
        }
        Ok(PreparedParagraphUnits {
            units,
            fallback,
            is_non_retryable,
            ..Default::default()
        })
    }

    fn layout(
        &self,
        units: &mut [TypesettingUnit],
        b: &BoundingBox,
        clip: Option<BoundingBox>,
        scale: f64,
        line_skip: f64,
        indent: LineIndent,
        english: bool,
        alignment: Alignment,
        wrap: bool,
        compact_formulas: bool,
    ) -> Result<(Vec<TypesettingUnit>, bool), StageError> {
        let mut sizes = Vec::new();
        for u in units.iter() {
            if let Some(s) = u.font_size.filter(|x| *x != 0.0) {
                sizes.push(s);
            }
            if let Some(s) = u
                .character
                .as_ref()
                .and_then(|c| c.pdf_style.font_size)
                .filter(|x| *x != 0.0)
            {
                sizes.push(s);
            }
        }
        sizes.sort_by(f64::total_cmp);
        let dominant = mode(&sizes)?;
        let space = self
            .mapper
            .base_font()
            .char_lengths("你", dominant * scale)
            .first()
            .copied()
            .ok_or_else(|| StageError::Failed("font char_lengths returned no widths".into()))?
            * 0.5;
        sizes.clear();
        for u in units.iter_mut() {
            sizes.push(u.height()?);
        }
        let avg = if sizes.is_empty() {
            0.0
        } else {
            mode(&sizes).unwrap_or_else(|_| sizes.iter().sum::<f64>() / sizes.len() as f64) * scale
        };
        let (bx, by, right, top) = (b.x, b.y, b.x2, b.y2);
        let mut line_left = bx;
        let continuation_left = match indent {
            LineIndent::Hanging { width, .. } => bx + width * scale,
            _ => bx,
        };
        let mut x = bx;
        let mut y = top - avg;
        let mut line_height: f64 = 0.;
        let mut line_heights = sizes;
        line_heights.clear();
        let mut out: Vec<TypesettingUnit> = Vec::new();
        let mut positions = Vec::new();
        if !compact_formulas && scale > 1. && y < by - 0.1 {
            return Ok((Vec::new(), false));
        }
        if matches!(indent, LineIndent::FirstLine) {
            x += space * 4.;
        }
        for i in 0..units.len() {
            let at_body_start = matches!(indent, LineIndent::Hanging { body_start, .. } if i == body_start);
            if at_body_start { x = x.max(continuation_left); }
            let w = units[i].layout_width()? * scale;
            let h = units[i].height()? * scale;
            if x == line_left && units[i].is_space() {
                continue;
            }
            if let Some(prev) = out.last_mut() {
                let cjk = prev.is_cjk_char() ^ units[i].is_cjk_char();
                let pb = prev.box_value()?;
                let same = if pb.y != 0.0 {
                    pb.y2 >= y - 0.1 && pb.y2 <= y + line_height + 0.1
                } else {
                    false
                };
                let blacklist =
                    prev.mixed_character_blacklist() || units[i].mixed_character_blacklist();
                if cjk
                    && same
                    && !blacklist
                    && x > line_left
                    && !at_body_start
                    && units[i].try_get_unicode() != Some(" ")
                    && prev.try_get_unicode() != Some(" ")
                    && !matches!(
                        prev.try_get_unicode(),
                        Some("。" | "！" | "？" | "；" | "：" | "，")
                    )
                {
                    x += space * 0.5;
                }
            }
            let before = if let Some(end) = units[i].keep_together_end {
                if i > 0 && units[i - 1].keep_together_end == Some(end) { 0. } else {
                    let mut width = 0.;
                    let mut previous = None;
                    for u in &mut units[i..end] {
                        let cjk = u.is_cjk_char();
                        if let Some(was_cjk) = previous && was_cjk != cjk && !u.is_space() { width += space * 0.5; }
                        previous = if u.is_space() { None } else { Some(cjk) };
                        width += u.layout_width()? * scale;
                    }
                    if width <= right - continuation_left { width } else { 0. }
                }
            } else if english {
                let width = width_before(&mut units[i..], scale)?;
                if width <= right - continuation_left { width } else { 0. }
            } else { 0. };
            // Leave room for a title's closing punctuation (e.g. ”，) before
            // wrapping. Hanging it across a gutter can obscure the next number.
            let numbered = matches!(indent, LineIndent::Hanging { .. });
            let hung = units[i].is_hung_punctuation();
            let mut required = w;
            if numbered && !hung && !units[i].is_space() {
                for next in &mut units[i + 1..] {
                    if !next.is_hung_punctuation() { break; }
                    required += next.width()? * scale;
                }
                if required > right - continuation_left { required = w; }
            }
            if (numbered || !hung || clip.is_some_and(|crop| x + w > crop.x2))
                && (x + required > right
                    || x + before > right
                    || (units[i].is_cannot_appear_in_line_end_punctuation() && x + w * 2. > right))
            {
                if !wrap || line_heights.is_empty() || w > right - continuation_left {
                    return Ok((Vec::new(), false));
                }
                line_left = continuation_left;
                x = line_left;
                let maxh = line_heights
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let modeh = mode(&line_heights)?;
                y -= (dominant * scale * line_skip)
                    .max(modeh * line_skip)
                    .max(maxh * 1.05);
                line_height = 0.;
                line_heights.clear();
                if !compact_formulas && y < by {
                    return Ok((Vec::new(), false));
                }
                if units[i].is_space() {
                    line_height = line_height.max(h);
                    continue;
                }
            }
            let debug_info = units[i].debug_info;
            let mut relocated = units[i].relocate(x, y, scale, debug_info)?;
            let previous_x = x;
            x = match &relocated.formula {
                Some(f) if f.x_advance > 0. => x + f.x_advance,
                _ => relocated.box_value()?.x2,
            };
            if previous_x > x {
                warn!(target: LOG_TARGET, "坐标回绕！！！TypesettingUnit: {}，", units[i]);
            }
            if !units[i].is_space() {
                line_heights.push(h);
            }
            if alignment != Alignment::Left || compact_formulas { positions.push((out.len(), i, previous_x, y, x)); }
            out.push(relocated);
        }
        let mut previous_ink: Vec<BoundingBox> = Vec::new();
        let mut ink = Vec::new();
        let mut gaps = Vec::new();
        let mut shifts = Vec::new();
        let mut baseline = top - avg;
        let mut lines = positions.chunk_by(|a, b| a.3 == b.3).peekable();
        while let Some(line) = lines.next() {
            let end = line.iter().rposition(|(_, i, ..)| !units[*i].is_space());
            if let Some(end) = end {
                let spare = (right - line[end].4).max(0.);
                let shift = match alignment {
                    Alignment::Center => spare / 2.,
                    Alignment::Right => spare,
                    Alignment::Left | Alignment::Justify => 0.,
                };
                shifts.clear();
                shifts.resize(line.len(), shift);
                if alignment == Alignment::Justify && lines.peek().is_some() && spare > 0. {
                    gaps.clear();
                    for (index, pair) in line[..=end].windows(2).enumerate() {
                        let (left, right) = (&units[pair[0].1], &units[pair[1].1]);
                        let protected = left.keep_together_end.is_some()
                            && left.keep_together_end == right.keep_together_end;
                        if !protected && !right.calc_is_space()
                            && (left.calc_is_space() || left.calc_is_cjk_char() || right.calc_is_cjk_char())
                        {
                            gaps.push(index + 1);
                        }
                    }
                    // A long indivisible expression can force an early wrap.
                    // Leave that line short if the words would be far apart.
                    if !gaps.is_empty() && spare <= 0.5 * dominant * scale * gaps.len() as f64 {
                        for (index, shift) in shifts.iter_mut().enumerate() {
                            *shift = spare * gaps.partition_point(|gap| *gap <= index) as f64 / gaps.len() as f64;
                        }
                    }
                }
                let original_y = line[0].3;
                if compact_formulas {
                    ink.clear();
                    for (&(out_idx, ..), &shift) in line.iter().zip(&shifts) {
                        let start = ink.len();
                        out[out_idx].collect_ink(&mut ink)?;
                        for r in &mut ink[start..] {
                            r.x += shift;
                            r.x2 += shift;
                        }
                    }
                    let em = dominant * scale;
                    if !previous_ink.is_empty() { baseline -= em * line_skip; }
                    for r in &mut ink {
                        r.y -= original_y;
                        r.y2 -= original_y;
                        baseline = baseline.min(top - r.y2);
                        for above in &previous_ink {
                            if above.x < r.x2 && above.x2 > r.x {
                                baseline = baseline.min(above.y - r.y2 - 0.1 * em);
                            }
                        }
                    }
                    for r in &mut ink { r.y += baseline; r.y2 += baseline; }
                    if baseline < by || ink.iter().any(|r| r.y < by) { return Ok((vec![], false)); }
                    std::mem::swap(&mut ink, &mut previous_ink);
                } else {
                    baseline = original_y;
                }
                for (&(out_idx, i, x, _, _), &shift) in line.iter().zip(&shifts) {
                    out[out_idx] = units[i].relocate(x + shift, baseline, scale, units[i].debug_info)?;
                }
            }
        }
        // Alignment, superscripts and hanging punctuation can move ink past
        // the nominal line box even when wrapping succeeded.
        if let Some(crop) = clip {
            for unit in &mut out {
                if unit.is_space() { continue; }
                let r = unit.visible_box()?;
                if r.x < crop.x || r.y < crop.y || r.x2 > crop.x2 || r.y2 > crop.y2 {
                    return Ok((Vec::new(), false));
                }
            }
        }
        Ok((out, true))
    }

    fn obstacles<'page>(bounds: &BoundingBox, page: &'page TypesettingIrPage, exclude_para_idx: usize)
        -> impl Iterator<Item = (BoundingBox, Option<usize>)> + 'page {
        let mut boxes = Vec::new();
        for (index, paragraph) in page.paragraphs().iter().enumerate() {
            if index == exclude_para_idx {
                continue;
            }
            if let Some(neighbor) = paragraph.bounding_box() && !same_box(neighbor, bounds) {
                boxes.push((*neighbor, Some(index)));
            }
        }
        for label in page.debug_labels() {
            let label_box = label.bounding_box();
            if !same_box(label_box, bounds) {
                boxes.push((*label_box, None));
            }
        }
        boxes.into_iter().chain(Self::fixed_obstacles(page).map(|area| (area, None)))
    }

    fn fixed_obstacles(page: &TypesettingIrPage) -> impl Iterator<Item = BoundingBox> + '_ {
        let characters = page.ungrouped_characters().iter().filter(|character| {
            !matches!(
                character.payload(),
                TypesettingCharacterPayload::SourceGlyph {
                    render_mode: babeldoc_ir::SourceRenderMode::Invisible,
                    ..
                }
                | TypesettingCharacterPayload::SourceGlyph {
                    visibility: babeldoc_ir::SourceVisibilitySignals { clipped: true, .. },
                    ..
                }
            )
        });
        let graphics = page.layouts().iter().filter(|layout| {
            matches!(layout.class_name().as_str(), "figure" | "table" | "isolate_formula")
        });
        characters.map(|character| *character.bounding_box())
            .chain(graphics.map(|layout| *layout.bounding_box()))
            .chain(page.curves().iter().map(|curve| *curve.bounding_box()))
            .chain(page.forms().iter().map(|form| *form.bounding_box()))
    }

    fn conflict(&self, b: &BoundingBox, page: &TypesettingIrPage, exclude_para_idx: usize, bottom: bool) -> f64 {
        let crop = self.visible_bounds(page);
        let mut limit = if bottom { crop.y } else { crop.x2 - (crop.x2 - crop.x) * 0.1 };
        let (cx, cy, cx2, cy2) = (b.x, b.y, b.x2, b.y2);
        for (candidate, _) in Self::obstacles(b, page, exclude_para_idx) {
            let (x, y, x2, y2) = (candidate.x, candidate.y, candidate.x2, candidate.y2);
            if bottom {
                if y <= cy && y2 < cy2 && x < cx2 && x2 > cx {
                    limit = limit.max(y2);
                }
            } else if x > cx && y < cy2 && y2 > cy {
                limit = limit.min(x);
            }
        }
        limit
    }

    // The source glyph box of a short step is not the width of the algorithm.
    // The same indentation can recur after arbitrarily many nested steps.
    // Only use space already occupied by a peer in the same block and scope.
    fn wider_step_line(&self, page: &TypesettingIrPage, index: usize, b: BoundingBox,
                       plan: ParagraphPlan) -> Option<BoundingBox> {
        use crate::shared::layout_helper::is_algorithm_row;
        let row = page.paragraphs().get(index)?;
        if !is_algorithm_row(row.origin()) || *row.vertical() || *row.first_line_indent() { return None; }
        let ParagraphOrigin::DocumentText { layout_id, .. } = row.origin() else { return None; };
        let size = page.styles().get((*row.style())?).font_size?;
        if !(0.8 * size..=1.4 * size).contains(&(b.y2 - b.y)) { return None; }
        let area = page.layouts().iter().find(|l| l.id() == layout_id)?.bounding_box();
        if b.x < area.x || b.x2 > area.x2 || b.y < area.y || b.y2 > area.y2 { return None; }
        let extent = page.paragraphs().iter().filter(|p| {
            is_algorithm_row(p.origin()) && p.scope() == row.scope() && !*p.vertical()
                && matches!(p.origin(), ParagraphOrigin::DocumentText { layout_id: id, .. } if id == layout_id)
        }).filter(|p| {
            p.style().and_then(|id| page.styles().get(id).font_size)
                .is_some_and(|peer_size| (peer_size - size).abs() <= 0.15 * size)
        }).filter_map(|p| *p.source_bounding_box()).filter(|peer| {
            (peer.y >= b.y2 || peer.y2 <= b.y) && (peer.x - b.x).abs() <= (0.5 * size).clamp(2., 6.)
                && peer.y >= area.y && peer.y2 <= area.y2
        }).map(|peer| peer.x2).max_by(f64::total_cmp)?;
        let x2 = extent.min(area.x2).min(plan.column_right.unwrap_or(area.x2))
            .min(self.conflict(&b, page, index, false) - 5.);
        (x2 > b.x2).then_some(BoundingBox { x2, ..b })
    }

    // Latin cap-height boxes can be much shorter than one translated CJK line.
    // Reserve space for the following line (including a raised bold run) and
    // limit upward movement to the nearest obstacle in the same column.
    fn short_line_limits(&self, page: &TypesettingIrPage, index: usize, b: &BoundingBox,
                      plan: ParagraphPlan, units: &[TypesettingUnit]) -> Option<(f64, f64, bool)> {
        if !self.is_cjk { return None; }
        let size = units.iter().filter_map(|u| u.font_size).max_by(f64::total_cmp)?;
        let paragraph = page.paragraphs().get(index);
        let list = paragraph.and_then(list_group);
        let required_height = match plan.role {
            Some(Role::Heading | Role::Title) => 1.6 * size,
            Some(Role::Body) if list.is_some() => 1.4 * size,
            Some(Role::Body) if !plan.byline => size - 0.1,
            _ => return None,
        };
        if b.y2 - b.y >= required_height { return None; }
        let crop = self.visible_bounds(page);
        let mut ceiling = crop.y2.min(b.y2 + size);
        let mut floor = crop.y;
        let mut shared_gap = false;
        let clearance = (0.25 * size).clamp(1.5, 3.);
        for (r, neighbor) in Self::obstacles(b, page, index) {
            if r.x >= b.x2 || r.x2 <= b.x { continue; }
            if let (Some(group), Some(row)) = (list, neighbor)
                && let ParagraphOrigin::DocumentText { layout_id, .. } = page.paragraphs()[row].origin()
                && *layout_id == group
            {
                let neighbor = &page.paragraphs()[row];
                let r = neighbor.source_bounding_box().unwrap();
                let share = if *neighbor.ocr_state() == babeldoc_ir::ParagraphOcrState::BackgroundOcr
                    && list_group(neighbor).is_none() { 0.75 } else { 0.5 };
                if r.y2 <= b.y + 0.1 {
                    floor = floor.max(b.y - (b.y - r.y2) * share + 0.025 * size);
                } else if r.y >= b.y2 - 0.1 {
                    ceiling = ceiling.min(b.y2 + (r.y - b.y2) * share - 0.025 * size);
                } else {
                    continue;
                }
                shared_gap = true;
                continue;
            }
            if r.y2 <= b.y + 0.1 {
                floor = floor.max(r.y2 + clearance);
            } else if r.y >= b.y2 - 0.1 {
                let ink_bottom = neighbor.filter(|_| list.is_some()).and_then(|row| {
                    let paragraph = &page.paragraphs()[row];
                    if !matches!(paragraph.typesetting_outcome(), ParagraphTypesettingOutcome::Fitted { .. }) {
                        return None;
                    }
                    paragraph.content().iter().filter_map(|part| {
                        let TypesettingParagraphContent::RenderedCharacter { value } = part else { return None; };
                        let ink = value.bounding_box();
                        (ink.x2 > b.x && ink.x < b.x2).then_some(ink.y)
                    }).min_by(f64::total_cmp)
                });
                let limit = ink_bottom.map_or(r.y - 2., |bottom| bottom - (0.05 * size).max(0.5));
                ceiling = ceiling.min(limit);
            }
        }
        if plan.role == Some(Role::Heading) && let Some(heading) = paragraph
            && let Some(source) = heading.source_bounding_box()
        {
            let paths = page.curves().iter().filter(|curve| {
                let r = curve.bounding_box();
                curve.scope() == heading.scope() && r.x <= source.x + 0.1 && r.x2 >= source.x2 - 0.1
                    && r.y < source.y2 - 0.1
            }).map(|curve| (curve.bounding_box(), curve.kind(), curve.scope()));
            if let Some((_, top, bottom)) = crate::shared::layout_helper::matching_rules(
                paths, source, crop.x2 - crop.x, clearance,
            ) {
                let inset = clearance * 0.5;
                return Some((floor.max(bottom.y2 + inset), ceiling.min(top.y - inset), true));
            }
        }
        (floor > b.y2 - 1.5 * size).then_some((floor, ceiling.max(b.y2), shared_gap))
    }

    // Small inline identity badges and their URI rectangles are fixed PDF
    // objects. End the preceding name at its badge and resume beyond it.
    fn byline_segments(page: &TypesettingIrPage, b: BoundingBox, units: &[TypesettingUnit])
        -> Vec<(usize, BoundingBox, Alignment)> {
        let mut badges = Vec::new();
        let height = b.y2 - b.y;
        for form in page.forms() {
            let icon = *form.bounding_box();
            let w = icon.x2 - icon.x;
            let h = icon.y2 - icon.y;
            if w < 2. || h < 2. || !(0.65..=1.5).contains(&(w / h)) || h > height
                || icon.y2 < b.y || icon.y > b.y2 || icon.x < b.x || icon.x > b.x2 + 3. { continue; }
            let before_icon = |ch: &LocalCharacter| {
                let r = ch.r#box;
                !matches!(ch.source, LocalCharSource::Synthetic { .. })
                    && (-0.5..=2.).contains(&(icon.x - r.x2)) && r.y2 > icon.y && r.y < icon.y2
            };
            if let Some(i) = units.iter().rposition(|unit| {
                unit.character.as_ref().is_some_and(before_icon)
                    || unit.formula.as_ref().is_some_and(|f| f.pdf_character.iter().any(before_icon))
            }) { badges.push((i + 1, icon)); }
        }
        if badges.is_empty() { return Vec::new(); }
        badges.sort_by_key(|(i, _)| *i);
        badges.dedup_by_key(|(i, _)| *i);
        let mut segments = Vec::new();
        let mut x = b.x;
        for (end, icon) in badges {
            segments.push((end, BoundingBox { x, x2: (icon.x - 0.5).min(b.x2), ..b }, Alignment::Right));
            x = icon.x2;
        }
        if segments.last().is_some_and(|(i, _, _)| *i < units.len()) {
            segments.push((units.len(), BoundingBox { x, ..b }, Alignment::Left));
        }
        segments
    }

    fn uniform_title_width(
        &self,
        plan: ParagraphPlan,
        first_line_indent: bool,
        units: &mut [TypesettingUnit],
    ) -> Result<Option<f64>, StageError> {
        if !self.is_cjk || first_line_indent || plan.single_line || units.len() < 12
            || !matches!(plan.role, Some(Role::Title | Role::Heading))
            || self.style_for(plan.role).scale.is_some()
            || units.iter().any(|unit| unit.unicode.is_none() || !unit.calc_is_cjk_char())
        {
            return Ok(None);
        }
        let width = units[0].width()?;
        for unit in &mut units[1..] {
            if (unit.width()? - width).abs() >= 0.001 {
                return Ok(None);
            }
        }
        Ok((width > 0.).then_some(width))
    }

    fn scale_for_title(count: usize, width: f64, available: f64, scale: f64, minimum: f64) -> f64 {
        let capacity = (available / (scale * width)).floor() as usize;
        if capacity < 5 || count <= capacity || count % capacity != 1 {
            return scale;
        }
        let adjusted = available / ((capacity + 1) as f64 * width) * 0.99999;
        if adjusted >= 0.92 * scale && adjusted >= minimum { adjusted } else { scale }
    }

    fn following_algorithm_row(&self, page: &TypesettingIrPage, index: usize) -> Option<std::ops::Range<usize>> {
        use crate::shared::layout_helper::is_algorithm_row;
        let row = page.paragraphs().get(index)?;
        if !self.is_cjk || !is_algorithm_row(row.origin()) { return None; }
        let ParagraphOrigin::DocumentText { layout_id, .. } = row.origin() else { return None };
        let source = row.source_bounding_box().as_ref()?;
        let same_line = |a: &BoundingBox, b: &BoundingBox| {
            a.y < b.y2 && b.y < a.y2 && (a.x2 <= b.x || b.x2 <= a.x)
        };
        let mut fragments = page.paragraphs().iter().enumerate().skip(index + 1)
            .take_while(|(_, p)| is_algorithm_row(p.origin()) && p.scope() == row.scope()
                && matches!(p.origin(), ParagraphOrigin::DocumentText { layout_id: id, .. } if id == layout_id))
            .map_while(|(i, p)| p.source_bounding_box().map(|bounds| (i, bounds)));
        let (start, lower) = fragments.find(|(_, bounds)| !same_line(source, bounds))?;
        if lower.y2 > source.y { return None; }
        let additional = fragments.take_while(|(_, bounds)| same_line(&lower, bounds)).count();
        Some(start..start + 1 + additional)
    }

    #[allow(clippy::too_many_arguments)]
    fn optimal_on_box(
        &self,
        page: &mut TypesettingIrPage,
        exclude_para_idx: usize,
        initial_box: Option<BoundingBox>,
        first_line_indent: bool,
        is_non_retryable: bool,
        units: &mut [TypesettingUnit],
        initial: f64,
        english: bool,
        apply: bool,
        expanded_box: &mut bool,
        ever_failed_render: &mut bool,
        plan: ParagraphPlan,
    ) -> Result<(f64, Vec<TypesettingCharacter>, bool), StageError> {
        let Some(mut b) = initial_box else {
            return Ok((initial, Vec::new(), false));
        };
        let mut clip = self.original_crop(page);
        if plan.ruled_step && let Some(right) = plan.column_right {
            // Constrain hanging punctuation and formula ink as well as box expansion.
            let mut limits = self.visible_bounds(page);
            limits.x2 = limits.x2.min(right);
            clip = Some(limits);
        }
        if let Some(crop) = clip {
            b.x = b.x.max(crop.x);
            b.y = b.y.max(crop.y);
            b.x2 = b.x2.min(crop.x2);
            b.y2 = b.y2.min(crop.y2);
        }
        let mut scale = initial;
        let skip = default_line_spacing(self.is_cjk);
        let flexible_leading = self.is_cjk && (plan.ruled_step || matches!(plan.role, Some(Role::Body | Role::Caption)))
            && !plan.single_line && !plan.byline && !is_non_retryable;
        let flexible_body = flexible_leading && plan.role == Some(Role::Body);
        let following_row = self.following_algorithm_row(page, exclude_para_idx);
        let has_formula = (flexible_leading || following_row.is_some()) && units.iter().any(|unit| unit.formula.is_some());
        let graphic_math = flexible_leading && has_formula && units.iter().any(|unit| unit.formula.as_ref()
            .is_some_and(|formula| formula.pdf_character.is_empty()));
        let mut expand = 0;
        let preferred = plan.preferred_scale.unwrap_or(1.);
        let expansion_threshold = if preferred > 1. { preferred }
            else if matches!(plan.role, Some(Role::Title | Role::Heading | Role::Caption | Role::Footnote)) { 0.9 * preferred }
            else { 0.95 * preferred };
        let mut minimum: f64 = if plan.byline { 0.8 } else { 0.1 };
        let segments = if plan.byline { Self::byline_segments(page, b, units) } else { Vec::new() };
        let mut line_limits = self.short_line_limits(page, exclude_para_idx, &b, plan, units);
        let title_width = self.uniform_title_width(plan, first_line_indent, units)?;
        let owner = page.paragraphs().get(exclude_para_idx);
        let page_images = page.forms().iter().filter(|form| {
            crate::shared::layout_helper::is_image(form.payload())
                && owner.is_none_or(|p| *p.ocr_state() != babeldoc_ir::ParagraphOcrState::BackgroundOcr)
        }).map(|form| *form.bounding_box());
        let character_ink = |value: &TypesettingCharacter, preserved: bool| match value.payload() {
            TypesettingCharacterPayload::RenderedGlyph { char_unicode, .. }
                if !preserved && has_formula && !char_unicode.trim().is_empty() => {
                let style = page.styles().get(*value.style());
                let font = self.mapper.font_by_id(style.font_key.as_deref()?)?;
                let [left, bottom, right, top] = font.glyph_bounds(char_unicode.chars().next()?, style.font_size?)?;
                let b = value.bounding_box();
                Some(BoundingBox { x: b.x + left, y: b.y + bottom, x2: b.x + right, y2: b.y + top })
            }
            TypesettingCharacterPayload::SourceGlyph { visual_bbox, render_mode, visibility, decode, .. }
                if (preserved || !decode_status_text(decode).trim().is_empty())
                    && !visibility.clipped && !visibility.ca_zero && !visibility.occluded_by_bg
                    && !matches!(render_mode, babeldoc_ir::SourceRenderMode::Invisible
                        | babeldoc_ir::SourceRenderMode::ClipOnly) => Some(*visual_bbox),
            _ => None,
        };
        let mut fixed = page_images.collect::<Vec<_>>();
        let image_count = fixed.len();
        fixed.extend(page.layouts().iter().filter(|layout| {
            matches!(layout.class_name().as_str(), "isolate_formula" | "formula_caption")
        }).map(|layout| *layout.bounding_box()));
        for (index, paragraph) in page.paragraphs().iter().enumerate() {
            let preserved = fixed_source(paragraph.translation_outcome());
            if index == exclude_para_idx || !(preserved || following_row.as_ref().is_some_and(|row| row.contains(&index))) {
                continue;
            }
            for part in paragraph.content() {
                match part {
                    TypesettingParagraphContent::Formula { id } => {
                        let formula = page.formulas().get(*id);
                        if preserved {
                            fixed.push(formula.bounding_box);
                        } else {
                            TypesettingUnit::from_formula(read_formula(formula, page.styles()), paragraph.scope().clone())
                                .collect_ink(&mut fixed)?;
                        }
                    }
                    TypesettingParagraphContent::RenderedCharacter { value } => fixed.extend(character_ink(value, preserved)),
                }
            }
        }
        let mut ink = Vec::new();
        let mut retry_below_image = None;
        while scale >= minimum {
            if let Some(width) = title_width {
                scale = Self::scale_for_title(units.len(), width, b.x2 - b.x, scale, minimum);
            }
            // A caption can have unused lines below it even when the image's
            // margin overlaps its first line. Keep this retry local to one
            // scale, without changing the box for expansion or wrap retries.
            let image_limit = retry_below_image.take();
            let frame = BoundingBox { y2: image_limit.unwrap_or(b.y2), ..b };
            let frame_clip = image_limit.map(|top| BoundingBox {
                y: b.y, y2: top, ..self.visible_bounds(page)
            }).or(clip);
            let mut trial = if !segments.is_empty() {
                let mut placed = Vec::new();
                let mut start = 0;
                for &(end, area, alignment) in &segments {
                    let Ok((part, true)) = self.layout(&mut units[start..end], &area, clip, scale, skip,
                        LineIndent::None, english, alignment, false, false) else { break; };
                    start = end;
                    placed.extend(part);
                }
                Ok((placed, start == units.len()))
            } else {
                let indent = if !plan.byline && plan.alignment.starts_at_left() && first_line_indent {
                    LineIndent::FirstLine
                } else { LineIndent::None };
                let mut place = |leading, compact_formulas| self.layout(units, &frame, frame_clip, scale, leading, indent, english,
                    if apply || plan.alignment == Alignment::Justify { plan.alignment } else { Alignment::Left },
                    !plan.single_line, compact_formulas);
                let mut trial = place(if self.is_cjk && scale <= 0.8 { skip * 0.7 } else { skip }, graphic_math);
                if flexible_leading && scale > 0.8 {
                    for (leading, compact_formulas) in [(1.35, false), (1.2, has_formula)] {
                        if !matches!(trial, Ok((_, false))) { break; }
                        trial = place(leading, compact_formulas || graphic_math);
                    }
                    if has_formula && matches!(trial, Ok((_, false))) {
                        trial = place(1.1, true);
                    }
                }
                trial
            };
            // Try the original size on one baseline before growing downward.
            // Leave the regular wrapping and scale retries untouched if it cannot fit.
            let mut wider_line = None;
            if matches!(&trial, Ok((_, false))) && !is_non_retryable && scale == initial && expand == 0
                && let Some(wider) = self.wider_step_line(page, exclude_para_idx, b, plan)
            {
                // Descenders can extend below the nominal source box. Share the
                // actual gaps with the adjoining rows across the wider span.
                let mut limit = BoundingBox { x2: wider.x2, ..self.visible_bounds(page) };
                for (r, _) in Self::obstacles(&wider, page, exclude_para_idx) {
                    if r.x >= wider.x2 || r.x2 <= wider.x { continue; }
                    if r.y >= wider.y2 { limit.y2 = limit.y2.min((r.y + wider.y2) * 0.5); }
                    if r.y2 <= wider.y { limit.y = limit.y.max((r.y2 + wider.y) * 0.5); }
                }
                if let Ok((line, true)) = self.layout(units, &wider, Some(limit), scale, skip,
                    LineIndent::None, english, Alignment::Left, false, false)
                {
                    wider_line = Some(wider);
                    trial = Ok((line, true));
                }
            }
            if let Ok((mut placed, mut fit)) = trial {
                if fit && let Some((floor, ceiling, measure_ink)) = line_limits {
                    let mut bottom = f64::INFINITY;
                    let mut top = f64::NEG_INFINITY;
                    let mut occupied = Vec::new();
                    for unit in &mut placed {
                        if measure_ink {
                            unit.collect_ink(&mut occupied)?;
                        } else if !unit.is_space() {
                            occupied.push(unit.visible_box()?);
                        }
                    }
                    for visible in occupied {
                        bottom = bottom.min(visible.y);
                        top = top.max(visible.y2);
                    }
                    let lowest_shift = floor - bottom;
                    let highest_shift = ceiling - top;
                    if lowest_shift > highest_shift + 0.01 {
                        fit = false;
                    } else if lowest_shift > 0.01 || highest_shift < -0.01 {
                        b.y2 += lowest_shift.max(0.).min(highest_shift);
                        *expanded_box = true;
                        continue;
                    }
                }
                if fit && !fixed.is_empty() {
                    ink.clear();
                    for unit in &mut placed { unit.collect_ink(&mut ink)?; }
                    if !ink.is_empty() {
                        let (x, y, x2, y2) = bounds(ink.iter())?;
                        let collides = |area: &BoundingBox| {
                            area.x2 > x && area.x < x2 && area.y2 > y && area.y < y2
                                && ink.iter().any(|glyph| {
                                    glyph.x2.min(area.x2) - glyph.x.max(area.x) > 0.25
                                        && glyph.y2.min(area.y2) - glyph.y.max(area.y) > 0.25
                                })
                        };
                        // Formula strokes can extend beyond their nominal line box.
                        fit = image_limit.is_none_or(|top| y >= b.y && y2 <= top)
                            && !fixed.iter().any(collides);
                        if !fit {
                            // Prefer original replay to crowding a fixed source object.
                            minimum = minimum.max(0.85 * preferred);
                            if image_limit.is_none() && plan.role == Some(Role::Caption) && !is_non_retryable {
                                retry_below_image = fixed[..image_count].iter()
                                    .filter(|area| area.y2 >= b.y2 && area.y < b.y2 && collides(area))
                                    .map(|area| area.y - 2.)
                                    .min_by(f64::total_cmp)
                                    .filter(|top| *top > b.y);
                                if retry_below_image.is_some() { continue; }
                            }
                        }
                    }
                }
                if fit {
                    let mut failed = false;
                    let mut out_chars = Vec::new();
                    let mut out_curves = Vec::new();
                    let mut out_forms = Vec::new();
                    if apply {
                        for mut u in placed {
                            match u.render(page.styles_mut()) {
                                Ok((cs, curves, forms)) => {
                                    out_chars.extend(cs);
                                    for c in curves {
                                        out_curves.push(into_typesetting_curve(c));
                                    }
                                    for f in forms {
                                        out_forms.push(into_typesetting_form(f));
                                    }
                                }
                                Err(_) => {
                                    failed = true;
                                    *ever_failed_render = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !failed {
                        if let Some(wider) = wider_line {
                            b = wider;
                            *expanded_box = true;
                        }
                        if apply {
                            page.curves_mut().extend(out_curves);
                            page.forms_mut().extend(out_forms);
                            if exclude_para_idx < page.paragraphs().len() {
                                page.paragraphs_mut()[exclude_para_idx]
                                    .set_optimal_scale(Some(scale));
                                if *expanded_box {
                                    page.paragraphs_mut()[exclude_para_idx]
                                        .set_bounding_box(Some(b));
                                }
                            }
                        }
                        return Ok((scale, out_chars, true));
                    }
                }
            }
            if is_non_retryable {
                return Ok((scale, Vec::new(), false));
            }
            if scale <= minimum { break; }
            let step = if scale <= 0.6 { 0.1 }
                else if matches!(line_limits, Some((_, _, true)))
                    && *page.paragraphs()[exclude_para_idx].ocr_state() == babeldoc_ir::ParagraphOcrState::BackgroundOcr { 0.01 }
                else { 0.05 };
            let smaller = (scale - step).max(minimum);
            if (flexible_body || smaller < expansion_threshold) && !plan.single_line && !plan.byline && expand < 2 {
                let mut expanded = false;
                if expand == 0 && line_limits.is_none() {
                    let y = self.conflict(&b, page, exclude_para_idx, true) + 2.;
                    if y < b.y {
                        b.y = y;
                        *expanded_box = true;
                        expanded = true;
                    }
                    expand = 1;
                } else if expand <= 1 {
                    let x = self.conflict(&b, page, exclude_para_idx, false) - 5.;
                    let x = plan.column_right.map_or(x, |right| right.min(x));
                    if plan.alignment.starts_at_left() && x > b.x2 {
                        b.x2 = x;
                        line_limits = self.short_line_limits(page, exclude_para_idx, &b, plan, units);
                        *expanded_box = true;
                        expanded = true;
                    }
                    expand = 2;
                }
                if expanded || expand < 2 {
                    if !flexible_body { scale = if expanded { smaller } else { initial }; }
                    continue;
                }
            }
            scale = smaller;
        }
        if english {
            // Retry non-English wrapping from the locally expanded trial box without
            // committing failed box/scale/curve/form mutations onto `page`.
            let next_box = if apply { Some(b) } else { initial_box };
            self.optimal_on_box(
                page,
                exclude_para_idx,
                next_box,
                first_line_indent,
                is_non_retryable,
                units,
                initial,
                false,
                apply,
                expanded_box,
                ever_failed_render,
                plan,
            )
        } else {
            Ok((minimum, Vec::new(), false))
        }
    }

    fn restore_source_content(
        page: &mut TypesettingIrPage,
        index: usize,
        prepared: &PreparedParagraphUnits,
    ) {
        page.paragraphs_mut()[index]
            .set_content(adi_content_to_ts_content(&prepared.fallback_source_content));
    }

    // No source font exists to replay these character codes. Use the same
    // document face and measured positions as the paragraph finder, retaining
    // the MissingFontStyle outcome even when all decoded text is displayed.
    fn replay_missing_font(&self, paragraph: &mut TypesettingParagraph, styles: &mut StylePool) {
        for item in paragraph.content_mut() {
            let TypesettingParagraphContent::RenderedCharacter { value } = item else { continue };
            let style = styles.get(*value.style());
            if style.font_key.is_some() || *value.vertical() { continue; }
            let TypesettingCharacterPayload::SourceGlyph {
                decode: babeldoc_ir::UnicodeDecodeStatus::Decoded { text }, scope,
                render_mode: babeldoc_ir::SourceRenderMode::Fill, ..
            } = value.payload() else { continue };
            let Some(scalar) = text.chars().next() else { continue };
            let Some(font) = self.mapper.map(Default::default(), scalar) else { continue };
            let target = styles.push(CharacterStyle {
                font_key: Some(font.id().to_owned()),
                ..style.clone()
            });
            let payload = TypesettingCharacterPayload::RenderedGlyph {
                gid: font.has_glyph(scalar as u32) as i64,
                char_unicode: text.clone(),
                scope: scope.clone(),
            };
            value.set_style(target);
            value.set_payload(payload);
        }
    }

    fn render_paragraph(
        &self,
        page: &mut TypesettingIrPage,
        index: usize,
        prepared: &mut PreparedParagraphUnits,
        ocr_visible_gs: GraphicStateId,
        plan: ParagraphPlan,
    ) -> Result<(), StageError> {
        let is_passthrough = matches!(
            page.paragraphs()[index].translation_outcome(),
            ParagraphTranslationOutcome::Passthrough { .. }
        );
        if is_passthrough {
            page.paragraphs_mut()[index]
                .set_typesetting_outcome(ParagraphTypesettingOutcome::PassthroughPreserved);
            return Ok(());
        }

        let mut initial = page.paragraphs()[index]
            .optimal_scale()
            .or(plan.preferred_scale)
            .unwrap_or(1.);
        let preferred = plan.preferred_scale.unwrap_or(1.);
        if self.is_cjk && list_group(&page.paragraphs()[index]).is_some() && initial < 0.85 * preferred {
            // The preceding paragraph may have used fewer lines in the final
            // layout, opening enough room for the full-size first item.
            initial = preferred;
        }
        if !has_translated_unicode_unit(&prepared.units) {
            Self::restore_source_content(page, index, prepared);
            page.paragraphs_mut()[index].set_typesetting_outcome(
                if matches!(prepared.fallback, Some(SourceFallback::MissingStyle)) {
                    ParagraphTypesettingOutcome::MissingStyleSkipped
                } else {
                    ParagraphTypesettingOutcome::PartialRenderFailed { scale: initial }
                },
            );
            return Ok(());
        }

        let initial_box = *page.paragraphs()[index].bounding_box();
        let first_line_indent = *page.paragraphs()[index].first_line_indent();
        let render_order = *page.paragraphs()[index].render_order();
        let is_background_ocr = *page.paragraphs()[index].ocr_state()
            == babeldoc_ir::ParagraphOcrState::BackgroundOcr;

        if initial_box.is_none() {
            Self::restore_source_content(page, index, prepared);
            page.paragraphs_mut()[index].set_typesetting_outcome(
                ParagraphTypesettingOutcome::MissingBoxFallback { scale: initial },
            );
            return Ok(());
        }

        let mut expanded_box = false;
        let mut ever_failed_render = false;
        let (scale, rendered_chars, fitted) = self.optimal_on_box(
            page,
            index,
            initial_box,
            first_line_indent,
            prepared.is_non_retryable,
            &mut prepared.units,
            initial,
            true,
            true,
            &mut expanded_box,
            &mut ever_failed_render,
            plan,
        )?;

        if fitted {
            let mut comps = rendered_chars
                .into_iter()
                .map(|c| TypesettingParagraphContent::RenderedCharacter { value: c })
                .collect::<Vec<_>>();
            if is_background_ocr {
                let mut sub = 1i64;
                for comp in &mut comps {
                    if let TypesettingParagraphContent::RenderedCharacter { value } = comp {
                        let old_style = page.styles().get(*value.style()).clone();
                        let visible_style = page.styles_mut().push(CharacterStyle {
                            graphic_state: ocr_visible_gs,
                            font_key: old_style.font_key,
                            font_size: old_style.font_size,
                        });
                        value.set_style(visible_style);
                        value.set_render_order(RenderOrder::OcrForeground { sub });
                        if let TypesettingCharacterPayload::SourceGlyph { render_mode, .. } =
                            value.payload_mut()
                        {
                            *render_mode = babeldoc_ir::SourceRenderMode::Fill;
                        }
                        sub += 1;
                    }
                }
            } else if let Some(order) = render_order {
                let mut sub = 1;
                for comp in &mut comps {
                    if let TypesettingParagraphContent::RenderedCharacter { value } = comp {
                        value.set_render_order(RenderOrder::Original { order, sub });
                        sub += 1;
                    }
                }
            }
            page.paragraphs_mut()[index].set_content(comps);
            page.paragraphs_mut()[index].set_typesetting_outcome(
                prepared.fitted_outcome(scale, expanded_box),
            );
        } else {
            Self::restore_source_content(page, index, prepared);
            page.paragraphs_mut()[index].set_typesetting_outcome(if ever_failed_render {
                ParagraphTypesettingOutcome::PartialRenderFailed { scale }
            } else {
                ParagraphTypesettingOutcome::ExhaustedNoFit {
                    fallback_scale: scale,
                }
            });
        }
        Ok(())
    }

    fn render_label(
        &self,
        page: &mut TypesettingIrPage,
        label_idx: usize,
        fonts: &FontTable,
    ) -> Result<(), StageError> {
        let initial_scale = page.debug_labels()[label_idx].optimal_scale().unwrap_or(1.);
        let label_box = *page.debug_labels()[label_idx].bounding_box();
        let label_style = *page.debug_labels()[label_idx].style();
        let label_text = page.debug_labels()[label_idx].text().clone();
        let (mut units, _) = self.map_unicode_units(
            &label_text,
            label_style,
            &RenderScope::PageMainStream,
            page.styles(),
            fonts,
            true,
            None,
            None,
        )?;
        if units.is_empty() {
            return Ok(());
        }
        let mut expanded_box = false;
        let mut ever_failed_render = false;
        let (_, rendered_chars, fitted) = self.optimal_on_box(
            page,
            usize::MAX,
            Some(label_box),
            false,
            true,
            &mut units,
            initial_scale,
            true,
            true,
            &mut expanded_box,
            &mut ever_failed_render,
            ParagraphPlan::default(),
        )?;
        if fitted {
            page.debug_labels_mut()[label_idx].set_rendered_characters(rendered_chars);
        }
        Ok(())
    }

    fn render_references(
        &self,
        page: &mut TypesettingIrPage,
        prepared: &mut [PreparedParagraphUnits],
        font_size: Option<f64>,
        scale_limit: f64,
        apply: bool,
    ) -> Result<f64, StageError> {
        const ENTRY_GAP: f64 = 2.0;
        static LINK_LABEL: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
            Regex::new(r"\[\p{L}[\p{L}\p{N}_. -]*\]").unwrap()
        });
        let mut entries = Vec::new();
        let mut preserved = HashSet::new();
        let mut obstacles = Vec::new();
        for (index, paragraph) in page.paragraphs().iter().enumerate() {
            let Some(bounds) = paragraph.bounding_box() else {
                continue;
            };
            if let ParagraphOrigin::DocumentText { raw_layout_label, .. } = paragraph.origin()
                && let Some((entry, fragment)) = reference_entry_label(Some(raw_layout_label))
            {
                if fixed_source(paragraph.translation_outcome()) {
                    preserved.insert(index);
                }
                entries.push((entry, fragment, index, *bounds));
            } else {
                obstacles.push(*bounds);
            }
        }
        if entries.len() == preserved.len() {
            return Ok(scale_limit);
        }

        for label in page.debug_labels() {
            obstacles.push(*label.bounding_box());
        }
        obstacles.extend(Self::fixed_obstacles(page));

        let clip = self.original_crop(page);
        let crop = clip.unwrap_or(*page.cropbox());
        let margin_bottom = crop.y + (crop.y2 - crop.y) * 0.05;
        let margin_right = crop.x2 - (crop.x2 - crop.x) * 0.05;
        entries.sort_by(|a, b| a.3.x.total_cmp(&b.3.x));

        let mut columns = Vec::<ReferenceColumn>::new();
        let mut column_by_index = HashMap::new();
        for &(_, _, index, bounds) in &entries {
            let column = columns.iter().position(|column| {
                bounds.x - column.left < 30.0
                    || (column.right - bounds.x) > (bounds.x2 - bounds.x) * 0.5
            });
            let column = match column {
                Some(index) => {
                    let column = &mut columns[index];
                    column.right = column.right.max(bounds.x2);
                    column.bottom = column.bottom.min(bounds.y);
                    column.top = column.top.max(bounds.y2);
                    index
                }
                None => {
                    columns.push(ReferenceColumn {
                        left: bounds.x,
                        bottom: bounds.y,
                        right: bounds.x2,
                        top: bounds.y2,
                    });
                    columns.len() - 1
                }
            };
            column_by_index.insert(index, column);
        }

        for index in 0..columns.len() {
            let next_left = columns.get(index + 1).map(|next| next.left);
            let column = &mut columns[index];
            let right = obstacles
                .iter()
                .filter(|bounds| {
                    bounds.x > column.right + 2.0
                        && bounds.y2 > column.bottom
                        && bounds.y < column.top
                })
                .map(|bounds| bounds.x - 4.0)
                .fold(next_left.map_or(margin_right, |left| left - 4.0), f64::min);
            column.right = if next_left.is_some() { right } else { column.right.max(right) };
            let below = obstacles
                .iter()
                .filter(|bounds| {
                    bounds.y2 <= column.bottom + 1.0
                        && bounds.x2 > column.left
                        && bounds.x < column.right
                })
                .map(|bounds| bounds.y2 + 2.0)
                .fold(f64::NEG_INFINITY, f64::max);
            column.bottom = margin_bottom.min(column.bottom).max(below);
        }
        entries.sort_by_key(|entry| (entry.0, entry.1));

        let mut sizes = entries
            .iter()
            .filter(|entry| !preserved.contains(&entry.2))
            .filter_map(|entry| {
                page.paragraphs()[entry.2]
                    .style()
                    .and_then(|style| page.styles().get(style).font_size)
                    .filter(|size| size.is_finite() && *size > 0.0)
            })
            .collect::<Vec<_>>();
        sizes.sort_by(f64::total_cmp);
        let default_font_size = font_size.or_else(|| sizes.get(sizes.len() / 2).copied());
        let line_skip = if self.is_cjk { 1.30 } else { 1.24 };

        let reference_indices = entries
            .iter()
            .map(|entry| entry.2)
            .collect::<HashSet<_>>();
        for index in &reference_indices {
            let units = &mut prepared[*index].units;
            if let Some(size) = default_font_size {
                for unit in units.iter_mut() {
                    if unit.unicode.is_some() {
                        unit.font_size = Some(size);
                    } else if let Some(source_size) = unit
                        .character
                        .as_ref()
                        .and_then(|character| character.pdf_style.font_size)
                        .filter(|&source_size| source_size > 0.0 && source_size != size)
                    {
                        *unit =
                            unit.relocate(0.0, 0.0, size / source_size, unit.debug_info)?;
                    }
                }
            }
        }

        // A number may be several glyphs or a single protected formula (e.g. a linked [10]).
        // Measure those actual units so the first author and every wrapped line share one tab stop.
        let mut body_starts = HashMap::new();
        let mut marker_width = 0.0_f64;
        let mut numbered_column = vec![false; columns.len()];
        for &(_, fragment, index, _) in &entries {
            let units = &mut prepared[index].units;
            let (text, offsets) = unit_text_offsets(units);
            let mut link = 0..0;
            for label in LINK_LABEL.find_iter(&text) {
                let start = offsets.partition_point(|&offset| offset <= label.start()) - 1;
                if start >= link.end { link.start = start; }
                link.end = offsets.partition_point(|&offset| offset < label.end());
                for unit in &mut units[link.clone()] { unit.keep_together_end = Some(link.end); }
            }
            if fragment == 0 && let Some(end) = reference_marker_end(units) {
                let mut width = 0.;
                for unit in &mut units[..end] { width += unit.layout_width()?; }
                marker_width = marker_width.max(width);
                body_starts.insert(index, end);
                numbered_column[column_by_index[&index]] = true;
            }
        }
        let hanging_width = marker_width + default_font_size.unwrap_or(0.) * 0.35;

        let scales = if apply {
            vec![scale_limit]
        } else {
            REFERENCE_SCALES
                .into_iter()
                .filter(|&scale| scale <= scale_limit)
                .collect()
        };
        // Try normal column flow first. If the restored crop leaves too little
        // room, reserve each source slot so an oversized translation cannot
        // displace the next entry. A failed slot can then replay in place.
        let mut slot_bottoms = HashMap::new();
        let reserve_source_slots = clip.is_some() || !preserved.is_empty();
        if reserve_source_slots {
            let mut next_top = vec![None; columns.len()];
            for &(_, _, index, source) in entries.iter().rev() {
                let column = column_by_index[&index];
                if let Some(top) = next_top[column] {
                    slot_bottoms.insert(index, top);
                }
                next_top[column] = Some(source.y2);
            }
        }
        let slot_scale = scales.last().copied().filter(|_| reserve_source_slots);
        let trials = scales.into_iter().flat_map(|s| [(s, false, false), (s, true, false)])
            .chain(slot_scale.map(|s| (s, true, true)));
        for (scale, compact, reserve_slots) in trials {
            let mut tops = columns.iter().map(|column| column.top).collect::<Vec<_>>();
            let mut has_marker = numbered_column.clone();
            let mut current_column = 0;
            let mut placements = Vec::with_capacity(entries.len());
            for &(_, fragment, index, source) in &entries {
                let original_column = column_by_index[&index];
                current_column = if reserve_slots { original_column } else { current_column.max(original_column) };
                if preserved.contains(&index) {
                    if !reserve_slots && (current_column != original_column || tops[original_column] + ENTRY_GAP < source.y2) {
                        break;
                    }
                    placements.push((index, source, None));
                    tops[original_column] = source.y;
                    continue;
                }
                // Source fonts have no target-font ink metrics. Keep their original
                // baselines inside a crop, retrying if earlier entries used the slot.
                if clip.is_some() && prepared[index].fallback.is_some() {
                    if !reserve_slots && (current_column != original_column || tops[original_column] < source.y2) {
                        break;
                    }
                    placements.push((index, source, None));
                    tops[original_column] = source.y - ENTRY_GAP;
                    continue;
                }
                let units = &mut prepared[index].units;
                let mut placement = None;
                while let Some(column) = columns.get(current_column) {
                    let in_original_column = current_column == original_column;
                    let top = if !in_original_column || tops[current_column] <= source.y2 {
                        tops[current_column]
                    } else if compact {
                        obstacles.iter()
                            .filter(|b| b.y >= source.y2 && b.x < column.right && b.x2 > column.left)
                            .map(|b| b.y - ENTRY_GAP)
                            .fold(tops[current_column], f64::min).max(source.y2)
                    } else {
                        source.y2
                    };
                    let body_start = body_starts.get(&index).copied().or_else(|| {
                        (fragment > 0 && marker_width > 0.).then_some(0)
                    });
                    let (left, indent) = match body_start {
                        Some(body_start) => {
                            // A column containing only a continued fragment already starts at the body margin.
                            if body_start > 0 { has_marker[current_column] = true; }
                            let width = if has_marker[current_column] { hanging_width } else { 0. };
                            (column.left, LineIndent::Hanging { body_start, width })
                        }
                        None => (column.left + (source.x - columns[original_column].left), LineIndent::None),
                    };
                    let mut bounds = BoundingBox {
                        x: left,
                        y: column.bottom,
                        x2: column.right + 1.0,
                        y2: top,
                    };
                    if let Some(crop) = clip {
                        bounds.x = bounds.x.max(crop.x);
                        bounds.y = bounds.y.max(crop.y);
                        bounds.x2 = bounds.x2.min(crop.x2);
                        bounds.y2 = bounds.y2.min(crop.y2);
                    }
                    if reserve_slots && let Some(&next_top) = slot_bottoms.get(&index) {
                        bounds.y = bounds.y.max(next_top);
                    }
                    if bounds.y2 > bounds.y && !units.is_empty() {
                        let (placed, fits) = self.layout(
                            units,
                            &bounds,
                            clip,
                            scale,
                            line_skip,
                            indent,
                            true,
                            Alignment::Left,
                            true,
                            false,
                        )?;
                        let (mut placed, fits) = if fits {
                            (placed, true)
                        } else {
                            self.layout(
                                units,
                                &bounds,
                                clip,
                                scale,
                                line_skip,
                                indent,
                                false,
                                Alignment::Left,
                                true,
                                false,
                            )?
                        };
                        if fits && !placed.is_empty() {
                            let mut bottom = top;
                            for unit in &mut placed {
                                bottom = bottom.min(unit.visible_box()?.y);
                            }
                            if bottom >= bounds.y {
                                let mut placed_bounds = bounds;
                                placed_bounds.y = bottom;
                                placement = Some((index, placed_bounds, Some(placed)));
                                tops[current_column] = bottom - ENTRY_GAP;
                                break;
                            }
                        }
                    }
                    if reserve_slots { break; }
                    current_column += 1;
                }
                if let Some(placement) = placement {
                    placements.push(placement);
                } else if reserve_slots {
                    placements.push((index, source, None));
                    tops[original_column] = source.y - ENTRY_GAP;
                } else if current_column >= columns.len() {
                    break;
                }
            }

            if placements.len() != entries.len() {
                continue;
            }
            if !apply {
                return Ok(scale);
            }

            for (index, bounds, placed) in placements {
                let Some(placed) = placed else {
                    if matches!(page.paragraphs()[index].translation_outcome(), ParagraphTranslationOutcome::Translated { .. }) {
                        Self::restore_source_content(page, index, &prepared[index]);
                        let outcome = if prepared[index].fallback.is_some() {
                            prepared[index].fitted_outcome(1., false)
                        } else {
                            ParagraphTypesettingOutcome::ExhaustedNoFit { fallback_scale: scale }
                        };
                        page.paragraphs_mut()[index].set_typesetting_outcome(outcome);
                    }
                    continue;
                };
                let mut content = Vec::new();
                for mut unit in placed {
                    let (characters, curves, forms) = unit.render(page.styles_mut())?;
                    content.extend(characters.into_iter().map(|value| {
                        TypesettingParagraphContent::RenderedCharacter { value }
                    }));
                    page.curves_mut()
                        .extend(curves.into_iter().map(into_typesetting_curve));
                    page.forms_mut()
                        .extend(forms.into_iter().map(into_typesetting_form));
                }
                page.paragraphs_mut()[index].set_bounding_box(Some(bounds));
                page.paragraphs_mut()[index].set_optimal_scale(Some(scale));
                page.paragraphs_mut()[index].set_content(content);
                page.paragraphs_mut()[index].set_typesetting_outcome(
                    prepared[index].fitted_outcome(scale, false),
                );
            }
            return Ok(scale);
        }
        Err(StageError::failed(format!(
            "Translated bibliography does not fit the columns at 85% font size on page {}",
            page.page_number().0 + 1,
        )))
    }

    fn measure_paragraph(&self, page: &mut TypesettingIrPage, index: usize,
        prepared: &mut PreparedParagraphUnits, plan: ParagraphPlan) -> Result<(f64, bool), StageError> {
        if let Some(trial) = prepared.trial { return Ok(trial); }
        let p = &page.paragraphs()[index];
        let (scale, _, fitted) = self.optimal_on_box(
            page, index, *p.bounding_box(), *p.first_line_indent(), prepared.is_non_retryable,
            &mut prepared.units, plan.preferred_scale.unwrap_or(1.), true, false,
            &mut prepared.trial_expanded, &mut false, plan,
        )?;
        Ok((scale, fitted))
    }

    fn preprocess(
        &self,
        pages: &mut [TypesettingIrPage],
        prepared_pages: &mut [Vec<PreparedParagraphUnits>],
        font_tables: &[FontTable],
        plans: &[Vec<ParagraphPlan>],
        ctx: &mut StageContext<'_>,
    ) -> Result<(), StageError> {
        let mut weighted_scales = HashMap::<u64, (f64, usize)>::new();
        let mut nan_min = None;
        let mut has_weighted_scale = false;
        let mut normalization_candidates = pages
            .iter()
            .map(|page| vec![false; page.paragraphs().len()])
            .collect::<Vec<_>>();
        let total = pages.len() as u64 * 2;

        for (page_idx, page) in pages.iter_mut().enumerate() {
            if self.report_progress {
                ctx.report_progress(1, Some(total))?;
            }
            for index in 0..page.paragraphs().len() {
                if is_reference(&page.paragraphs()[index]) { continue; }
                let plan = plans[page_idx][index];
                let prepared = &mut prepared_pages[page_idx][index];
                let is_passthrough = matches!(
                    page.paragraphs()[index].translation_outcome(),
                    ParagraphTranslationOutcome::Passthrough { .. }
                );
                let has_translated_units = has_translated_unicode_unit(&prepared.units);
                let (scale, fitted) = if is_passthrough || !has_translated_units {
                    (1., false)
                } else {
                    self.measure_paragraph(page, index, prepared, plan).unwrap_or_else(|e| {
                        if !plan.byline { warn!(target: LOG_TARGET, "预处理段落时出错：{e}"); }
                        (1., false)
                    })
                };
                page.paragraphs_mut()[index].set_optimal_scale(Some(scale));
                let meaningful_characters = prepared
                    .units
                    .iter()
                    .filter_map(|unit| unit.unicode.as_deref())
                    .flat_map(str::chars)
                    .filter(|character| character.is_alphanumeric())
                    .count();
                let normalize_scale = !plan.byline && body_scale_is_comparable(
                    plan.role,
                    has_translated_units,
                    fitted,
                    is_passthrough,
                    self.style_for(plan.role).scale,
                    meaningful_characters,
                );
                normalization_candidates[page_idx][index] = normalize_scale;
                if normalize_scale {
                    let count = prepared.units.iter()
                        .map(|u| u.formula.as_ref().map_or(1, |f| f.pdf_character.len()))
                        .sum();
                    has_weighted_scale = true;
                    record_scale(scale, count, &mut weighted_scales, &mut nan_min);
                }
            }

            babeldoc_ir::known_wrong!(
                id = "H11",
                stage = "Typesetting",
                summary = "Includes DebugLabel items alongside real paragraphs when computing the per-part weighted optimal_scale mode",
                stage2_note = "Exclude DebugLabel overlays from document scale mode in M4",
            );
            for label_idx in 0..page.debug_labels().len() {
                let label_box = *page.debug_labels()[label_idx].bounding_box();
                let label_style = *page.debug_labels()[label_idx].style();
                let label_text = page.debug_labels()[label_idx].text().clone();
                let result = (|| {
                    let (mut units, _) = self.map_unicode_units(
                        &label_text,
                        label_style,
                        &RenderScope::PageMainStream,
                        page.styles(),
                        &font_tables[page_idx],
                        true,
                        None,
                        None,
                    )?;
                    let count = units.len();
                    let scale = if units.is_empty() {
                        1.
                    } else {
                        let mut dummy_expanded = false;
                        let mut dummy_failed = false;
                        self.optimal_on_box(
                            page,
                            usize::MAX,
                            Some(label_box),
                            false,
                            true,
                            &mut units,
                            1.,
                            true,
                            false,
                            &mut dummy_expanded,
                            &mut dummy_failed,
                            ParagraphPlan::default(),
                        )?
                        .0
                    };
                    page.debug_labels_mut()[label_idx].set_optimal_scale(Some(scale));
                    Ok::<_, StageError>(count)
                })();
                let count = match result {
                    Ok(n) => n,
                    Err(e) => {
                        warn!(target: LOG_TARGET, "预处理段落时出错：{e}");
                        page.debug_labels_mut()[label_idx].set_optimal_scale(Some(1.));
                        0
                    }
                };
                let _ = count;
            }
        }

        if has_weighted_scale {
            let max_count = weighted_scales.values().map(|(_, count)| *count).max();
            let limit = max_count
                .and_then(|max| {
                    weighted_scales
                        .values()
                        .filter(|(_, count)| *count == max)
                        .map(|(scale, _)| *scale)
                        .min_by(f64::total_cmp)
                })
                .or(nan_min)
                .expect("a non-empty weighted scale distribution has a mode");
            for (page_idx, page) in pages.iter_mut().enumerate() {
                for (index, p) in page.paragraphs_mut().iter_mut().enumerate() {
                    if let Some(scale) = *p.optimal_scale() {
                        let clamped = clamp_comparable_body_scale(
                            scale,
                            limit.max(0.85),
                            normalization_candidates[page_idx][index],
                        );
                        if clamped.to_bits() != scale.to_bits() {
                            p.set_optimal_scale(Some(clamped));
                        }
                    }
                }

            }
        }
        if self.is_cjk && self.style_for(Some(Role::Body)).scale.is_none() {
            for page in pages {
                align_list_sizes(page);
            }
        }
        Ok(())
    }

    fn render_page(
        &self,
        page: &mut TypesettingIrPage,
        prepared_paragraphs: &mut [PreparedParagraphUnits],
        fonts: &FontTable,
        ocr_visible_gs: GraphicStateId,
        plans: &[ParagraphPlan],
    ) -> Result<(), StageError> {
        let paragraph_len = page.paragraphs().len();
        let label_len = page.debug_labels().len();
        let mut indexed: Vec<(bool, usize, (f64, f64, f64, f64))> = Vec::new();
        for (i, p) in page.paragraphs().iter().enumerate() {
            if let Some(b) = p.bounding_box() {
                indexed.push((false, i, (b.x, b.y, b.x2, b.y2)));
            }
        }
        for (i, l) in page.debug_labels().iter().enumerate() {
            let b = l.bounding_box();
            indexed.push((true, i, (b.x, b.y, b.x2, b.y2)));
        }

        for &(is_label_i, i, _) in &indexed {
            if !is_label_i && (is_reference(&page.paragraphs()[i])
                || fixed_source(page.paragraphs()[i].translation_outcome())) { continue; }
            let upper_box = if is_label_i {
                *page.debug_labels()[i].bounding_box()
            } else {
                let Some(b) = *page.paragraphs()[i].bounding_box() else {
                    continue;
                };
                b
            };
            let upper = (upper_box.x, upper_box.y, upper_box.x2, upper_box.y2);
            let gap = if upper.3 - upper.1 < 36. { 0.5 } else { 3. };
            let query = (upper.0, upper.1 - gap, upper.2, upper.1);
            let mut max: Option<f64> = None;
            for &(is_label_j, j, c) in &indexed {
                if (is_label_j == is_label_i && j == i)
                    || !(c.0 < query.2 && c.2 > query.0 && c.1 <= query.3 && c.3 >= query.1)
                {
                    continue;
                }
                let lower_box = if is_label_j {
                    *page.debug_labels()[j].bounding_box()
                } else {
                    let Some(b) = *page.paragraphs()[j].bounding_box() else {
                        continue;
                    };
                    b
                };
                if lower_box.x2 > upper.0 && lower_box.x < upper.2 {
                    max = Some(max.map_or(lower_box.y2, |m| m.max(lower_box.y2)));
                }
            }
            if let Some(y) = max {
                let y = y + gap;
                if y < upper.3 {
                    if is_label_i {
                        page.debug_labels_mut()[i].bounding_box_mut().y = y;
                    } else if let Some(pb) = page.paragraphs_mut()[i].bounding_box_mut() {
                        pb.y = y;
                    }
                }
            }
        }

        // Freeze TrackParagraphY debug rectangles right after overlap adjustment and before optimal() box expansion.
        let para_boxes: HashMap<ParagraphId, BoundingBox> = page
            .paragraphs()
            .iter()
            .filter_map(|p| p.bounding_box().map(|b| (*p.id(), b)))
            .collect();
        for rect in page.debug_rectangles_mut() {
            if let DebugRectangleGeometry::TrackParagraphY { paragraph_id } = *rect.geometry() {
                if let Some(&bounding_box) = para_boxes.get(&paragraph_id) {
                    rect.set_geometry(DebugRectangleGeometry::Fixed { bounding_box });
                }
            }
        }

        let translated = |i: usize| !fixed_source(page.paragraphs()[i].translation_outcome());
        let contains_formula = |i: usize| prepared_paragraphs[i].units.iter().any(|unit| unit.formula.is_some());
        let lower_formula = |i: usize| contains_formula(i) || prepared_paragraphs[i].fallback_source_content.iter()
            .any(|part| matches!(part, AddDebugInformationParagraphContent::Formula { .. }));
        let mut render_order = Vec::with_capacity(paragraph_len);
        let mut pending_rows = Vec::new();
        let mut row = 0..1;
        while row.start < paragraph_len {
            if let Some(lower) = self.following_algorithm_row(page, row.start) {
                row.end = lower.start;
                if (row.clone().any(contains_formula) && lower.clone().any(translated))
                    || (row.clone().any(translated) && lower.clone().any(lower_formula))
                {
                    pending_rows.push(row);
                    row = lower;
                    continue;
                }
            }
            let end = row.end;
            render_order.extend(row);
            render_order.extend(pending_rows.drain(..).rev().flatten());
            row = end..end + 1;
        }
        for index in render_order {
            if is_reference(&page.paragraphs()[index]) { continue; }
            self.render_paragraph(
                page,
                index,
                &mut prepared_paragraphs[index],
                ocr_visible_gs,
                plans[index],
            )?;
        }
        for label_idx in 0..label_len {
            self.render_label(page, label_idx, fonts)?;
        }
        Ok(())
    }

    pub fn process_from_translation(
        self,
        mut document: TranslationIrDocument,
        ctx: &mut StageContext<'_>,
    ) -> Result<TypesettingIrDocument, StageError> {
        let pages = std::mem::take(document.pages_mut());
        let adi_pages = pages
            .into_iter()
            .map(|mut page| {
                let xobjects = page
                    .xobjects()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationFormXobject::into_add_debug_information)
                    .collect();
                let layouts = page
                    .layouts()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationLayoutRegion::into_add_debug_information)
                    .collect();
                let debug_rectangles = page
                    .debug_rectangles()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationDebugRectangle::into_add_debug_information)
                    .collect();
                let debug_labels = page
                    .debug_labels()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationDebugLabel::into_add_debug_information)
                    .collect();
                let paragraphs = std::mem::take(page.paragraphs_mut())
                    .into_iter()
                    .map(translation_paragraph_to_adi)
                    .collect();
                let ungrouped_characters = page
                    .ungrouped_characters()
                    .iter()
                    .cloned()
                    .map(|ch| {
                        let payload = ch.payload().clone().into_add_debug_information();
                        ch.into_add_debug_information(payload)
                    })
                    .collect();
                let curves = page
                    .curves()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationCurve::into_add_debug_information)
                    .collect();
                let forms = page
                    .forms()
                    .iter()
                    .cloned()
                    .map(babeldoc_ir::TranslationFormInstance::into_add_debug_information)
                    .collect();
                page.into_add_debug_information(
                    xobjects,
                    layouts,
                    debug_rectangles,
                    debug_labels,
                    paragraphs,
                    ungrouped_characters,
                    curves,
                    forms,
                )
            })
            .collect();
        let adi_doc = document.into_add_debug_information(adi_pages);
        self.process(adi_doc, ctx)
    }

    pub fn process_from_styles_and_formulas(
        self,
        document: StylesAndFormulasIrDocument,
        ctx: &mut StageContext<'_>,
    ) -> Result<TypesettingIrDocument, StageError> {
        let adi_doc = skip_translation_to_add_debug_information(document);
        self.process(adi_doc, ctx)
    }

    pub fn process(
        mut self,
        mut document: AddDebugInformationIrDocument,
        ctx: &mut StageContext<'_>,
    ) -> Result<TypesettingIrDocument, StageError> {
        let ocr_tail = push_graphic_op_chain(
            document.graphic_ops_mut(),
            [
                GraphicOp::TextRenderingMode(0),
                GraphicOp::FillGray(0.0),
                GraphicOp::StrokeGray(0.0),
            ],
        );
        let ocr_visible_gs = document.graphic_states_mut().push(GraphicState::Chain {
            tail: ocr_tail,
            target_ctm: None,
        });
        let raw_pages = std::mem::take(document.pages_mut());
        let mut ts_pages = Vec::with_capacity(raw_pages.len());
        let mut prepared_pages = Vec::with_capacity(raw_pages.len());
        let mut plans = Vec::with_capacity(raw_pages.len());
        let mut font_tables = Vec::with_capacity(raw_pages.len());

        for mut source in raw_pages {
            let page = adi_to_typesetting_page(&mut source, &self);
            let fonts = self.font_map(&page, document.fonts());
            let page_plan = page_plans(&page, self.visible_bounds(&page), self.page_offset, &self.typography);
            // Translation hints and debug labels can add obstacles after the draft was measured.
            let added_obstacles = !page.debug_labels().is_empty() || source.paragraphs().iter()
                .any(|p| matches!(p.origin(), ParagraphOrigin::ContentFilterHint { .. }));
            let mut page_prepared = Vec::with_capacity(source.paragraphs().len());
            for (paragraph, &plan) in source.paragraphs().iter().zip(&page_plan) {
                let key = (*page.page_number(), *paragraph.id());
                let mut prepared = match self.drafts.remove(&key) {
                    Some((draft_plan, mut draft)) if draft_plan == plan => {
                        if added_obstacles || (draft.trial_expanded && (!page.curves().is_empty() || !page.forms().is_empty())) {
                            draft.trial = None;
                        }
                        draft
                    }
                    _ => match self.prepare_paragraph_units(paragraph, page.formulas(), page.styles(), &fonts, plan) {
                        Ok(prepared) => prepared,
                        Err(_) if plan.byline => PreparedParagraphUnits {
                            fallback: Some(SourceFallback::MissingStyle),
                            is_non_retryable: true,
                            ..Default::default()
                        },
                        Err(error) => return Err(error),
                    },
                };
                if matches!(paragraph.translation_outcome(), ParagraphTranslationOutcome::Translated { .. }) {
                    prepared.fallback_source_content = paragraph.source_content().clone();
                }
                page_prepared.push(prepared);
            }
            ts_pages.push(page);
            prepared_pages.push(page_prepared);
            plans.push(page_plan);
            font_tables.push(fonts);
        }

        self.preprocess(&mut ts_pages, &mut prepared_pages, &font_tables, &plans, ctx)?;
        let reference_sizes = ts_pages
            .iter()
            .flat_map(|page| {
                page.paragraphs().iter().filter_map(move |paragraph| {
                    is_reference(paragraph)
                        .then(|| {
                            paragraph
                                .style()
                                .and_then(|style| page.styles().get(style).font_size)
                        })
                        .flatten()
                        .filter(|size| size.is_finite() && *size > 0.0)
                })
            })
            .collect::<Vec<_>>();
        let reference_size = mode(&reference_sizes).ok();
        let mut reference_scale = 1.0;
        let mut reference_pages = HashSet::new();
        for (page_idx, page) in ts_pages.iter_mut().enumerate() {
            if page.paragraphs().iter().any(is_reference) {
                ctx.check_cancelled()?;
                reference_pages.insert(page_idx);
                reference_scale = self.render_references(
                    page,
                    &mut prepared_pages[page_idx],
                    reference_size,
                    reference_scale,
                    false,
                )?;
            }
        }
        // Freeze the bibliography at the measured document-wide scale first.
        // Adjacent headings must avoid its reflowed lines, including a final
        // entry that now occupies more vertical space than its source box.
        for page_idx in reference_pages {
            ctx.check_cancelled()?;
            self.render_references(
                &mut ts_pages[page_idx],
                &mut prepared_pages[page_idx],
                reference_size,
                reference_scale,
                true,
            )?;
        }
        let total = ts_pages.len() as u64 * 2;
        for (page_idx, page) in ts_pages.iter_mut().enumerate() {
            ctx.check_cancelled()?;
            self.render_page(
                page,
                &mut prepared_pages[page_idx],
                &font_tables[page_idx],
                ocr_visible_gs,
                &plans[page_idx],
            )?;
            if self.report_progress {
                ctx.report_progress(1, Some(total))?;
            }
        }
        Ok(document.into_typesetting(ts_pages))
    }
}

fn adi_to_typesetting_page(page: &mut babeldoc_ir::AddDebugInformationIrPage, stage: &Typesetting) -> TypesettingIrPage {
    let page_number = *page.page_number();
    let page_object_id = *page.page_object_id();
    let cropbox = *page.cropbox();
    let ocr_signals = *page.ocr_signals();
    let xobjects = page
        .xobjects()
        .iter()
        .cloned()
        .map(babeldoc_ir::AddDebugInformationFormXobject::into_typesetting)
        .collect();
    let fonts = page.fonts().clone();
    let mut styles = std::mem::take(page.styles_mut());
    let formulas = page.formulas().clone();
    let layouts = page
        .layouts()
        .iter()
        .cloned()
        .map(babeldoc_ir::AddDebugInformationLayoutRegion::into_typesetting)
        .collect();
    let debug_rectangles = std::mem::take(page.debug_rectangles_mut())
        .into_iter()
        .map(babeldoc_ir::AddDebugInformationDebugRectangle::into_typesetting)
        .collect();
    let debug_labels = std::mem::take(page.debug_labels_mut())
        .into_iter()
        .map(|l| l.into_typesetting(None, Vec::new()))
        .collect();
    let paragraphs = page.paragraphs().iter().map(|p| {
        let mut paragraph = into_typesetting_paragraph(p);
        if matches!(p.translation_outcome(), ParagraphTranslationOutcome::Passthrough {
            reason: babeldoc_ir::PassthroughReason::Skipped {
                reason: babeldoc_ir::SkipTranslationReason::MissingFontStyle { .. }
            }, ..
        }) {
            stage.replay_missing_font(&mut paragraph, &mut styles);
        }
        paragraph
    }).collect();
    let ungrouped_characters = page
        .ungrouped_characters()
        .iter()
        .cloned()
        .map(to_ts_from_adi_char)
        .collect();
    let curves = page
        .curves()
        .iter()
        .cloned()
        .map(|c| c.into_typesetting(None))
        .collect();
    let forms = page
        .forms()
        .iter()
        .cloned()
        .map(|f| f.into_typesetting(None))
        .collect();
    TypesettingIrPage::new(
        page_number, page_object_id, cropbox, ocr_signals, xobjects, fonts, styles, formulas,
        layouts, debug_rectangles, debug_labels, paragraphs, ungrouped_characters, curves, forms,
    )
}

fn has_translated_unicode_unit(units: &[TypesettingUnit]) -> bool {
    units.iter().any(|u| {
        u.unicode
            .as_deref()
            .is_some_and(|text| !python_strip(text).is_empty())
    })
}

fn adi_content_to_ts_content(
    content: &[AddDebugInformationParagraphContent],
) -> Vec<TypesettingParagraphContent> {
    let mut out = Vec::new();
    for comp in content {
        match comp {
            AddDebugInformationParagraphContent::Formula { id } => {
                out.push(TypesettingParagraphContent::Formula { id: *id });
            }
            AddDebugInformationParagraphContent::StyledSourceText { value } => {
                for ch in value.characters() {
                    out.push(TypesettingParagraphContent::RenderedCharacter {
                        value: to_ts_from_adi_char(ch.clone()),
                    });
                }
            }
            AddDebugInformationParagraphContent::TranslatedText { .. } => {}
        }
    }
    out
}

fn translation_paragraph_to_adi(mut p: TranslationParagraph) -> AddDebugInformationParagraph {
    let content = tr_content_to_adi_content(std::mem::take(p.content_mut()));
    let source_content = tr_content_to_adi_content(std::mem::take(p.source_content_mut()));
    p.into_add_debug_information(content, source_content)
}

fn into_typesetting_paragraph(p: &AddDebugInformationParagraph) -> TypesettingParagraph {
    let content = match p.translation_outcome() {
        ParagraphTranslationOutcome::Passthrough { .. } => adi_content_to_ts_content(p.content()),
        ParagraphTranslationOutcome::Translated { .. } => Vec::new(),
    };
    TypesettingParagraph::new(
        p.link_destination_ids().clone(), *p.id(), p.origin().clone(), *p.bounding_box(),
        *p.bounding_box(), *p.style(), content, p.scope().clone(), p.unicode().clone(), None,
        *p.vertical(), *p.first_line_indent(), *p.render_order(), *p.ocr_state(), *p.bg_rgb(),
        p.translation_outcome().clone(), ParagraphTypesettingOutcome::PassthroughPreserved,
    )
}

fn to_sf_from_add_debug_char(
    ch: &babeldoc_ir::AddDebugInformationCharacter,
) -> StylesAndFormulasCharacter {
    let payload = match ch.payload() {
        babeldoc_ir::AddDebugInformationCharacterPayload::SourceGlyph {
            cid,
            decode,
            visual_bbox,
            scope,
            render_mode,
            visibility,
        } => StylesAndFormulasCharacterPayload::SourceGlyph {
            cid: *cid,
            decode: decode.clone(),
            visual_bbox: *visual_bbox,
            scope: scope.clone(),
            render_mode: *render_mode,
            visibility: *visibility,
        },
        babeldoc_ir::AddDebugInformationCharacterPayload::SyntheticSpace { visual_bbox } => {
            StylesAndFormulasCharacterPayload::SyntheticSpace {
                visual_bbox: *visual_bbox,
            }
        }
    };
    StylesAndFormulasCharacter::new(
        *ch.link_anchor_id(),
        *ch.horizontal_aspect(),
        *ch.style(),
        *ch.bounding_box(),
        ch.render_order().clone(),
        *ch.advance(),
        *ch.vertical(),
        *ch.scale(),
        *ch.is_debug_overlay(),
        None,
        payload,
    )
}

fn to_ts_from_adi_char(ch: babeldoc_ir::AddDebugInformationCharacter) -> TypesettingCharacter {
    let payload = ch.payload().clone().into_typesetting();
    ch.into_typesetting(payload)
}

fn record_scale(
    scale: f64,
    count: usize,
    weighted_scales: &mut HashMap<u64, (f64, usize)>,
    nan_min: &mut Option<f64>,
) {
    if scale.is_nan() {
        *nan_min = Some(match *nan_min {
            None => scale,
            Some(previous) if scale.total_cmp(&previous).is_lt() => scale,
            Some(previous) => previous,
        });
    } else {
        let key = if scale == 0.0 { 0 } else { scale.to_bits() };
        let entry = weighted_scales.entry(key).or_insert((scale, 0));
        entry.1 += count;
    }
}

fn list_group(paragraph: &TypesettingParagraph) -> Option<babeldoc_ir::LayoutId> {
    match paragraph.origin() {
        ParagraphOrigin::DocumentText { layout_id, raw_layout_label, .. }
            if crate::shared::layout_helper::is_list_item(Some(raw_layout_label)) => Some(*layout_id),
        _ => None,
    }
}

fn align_list_sizes(page: &mut TypesettingIrPage) {
    let list_layouts = page.paragraphs().iter().filter_map(list_group).collect::<HashSet<_>>();
    let mut groups = HashMap::<_, Vec<_>>::new();
    for (index, paragraph) in page.paragraphs().iter().enumerate() {
        let scanned = *paragraph.ocr_state() == babeldoc_ir::ParagraphOcrState::BackgroundOcr;
        if let ParagraphOrigin::DocumentText { layout_id, raw_layout_label, .. } = paragraph.origin()
            && list_layouts.contains(layout_id)
            && (list_group(paragraph).is_some() || scanned && raw_layout_label == "plain text")
            && matches!(paragraph.translation_outcome(), ParagraphTranslationOutcome::Translated { .. })
            && let Some(size) = paragraph.style().and_then(|style| page.styles().get(style).font_size)
            && let Some(scale) = *paragraph.optimal_scale()
        {
            groups.entry((*layout_id, scanned)).or_default().push((index, size, scale));
        }
    }
    for ((_, scanned), rows) in groups {
        let target = rows.iter().map(|(_, size, scale)| size * scale).min_by(f64::total_cmp).unwrap();
        let smallest = rows.iter().map(|(_, size, _)| *size).min_by(f64::total_cmp).unwrap();
        for (index, size, scale) in rows {
            let reference = if scanned && size <= 1.12 * smallest { smallest } else { size };
            if target >= 0.85 * reference && target < size * scale {
                page.paragraphs_mut()[index].set_optimal_scale(Some(target / size));
            }
        }
    }
}

fn body_scale_is_comparable(
    role: Option<Role>,
    has_translated_prose: bool,
    fitted: bool,
    is_passthrough: bool,
    explicit_scale: Option<f64>,
    meaningful_characters: usize,
) -> bool {
    role == Some(Role::Body)
        && has_translated_prose
        && fitted
        && !is_passthrough
        && explicit_scale.is_none()
        && meaningful_characters >= 16
}

fn clamp_comparable_body_scale(scale: f64, limit: f64, comparable: bool) -> f64 {
    if comparable && scale > limit { limit } else { scale }
}

#[cfg(test)]
mod tests {
    use super::{Role, body_scale_is_comparable, clamp_comparable_body_scale};

    #[test]
    fn reference_accent_source_and_target_correspondence() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{AddDebugInformationStyledSourceText, AddDebugInformationStyledUnicodeText,
            AddDebugInformationCharacter, AddDebugInformationCharacterPayload as Payload, DebugId,
            Formula, FormulaReport, LayoutId, ParagraphLayoutRole, ParagraphOcrState,
            SourceRenderMode, TranslationPath, UnicodeDecodeStatus};
        use AddDebugInformationParagraphContent as Part;
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face], ..Default::default() };
        let stage = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let mut styles = StylePool::new();
        let style = styles.push(CharacterStyle { graphic_state: GraphicStateId(0),
            font_key: Some("Test".into()), font_size: Some(10.) });
        let scope = RenderScope::PageMainStream;
        let glyph = |text: &str, x: f64, order, mark: bool| {
            let y = if mark { 12. } else { 10. };
            let b = BoundingBox { x, y, x2: x + 5., y2: y + 10. };
            let ink = if mark {
                BoundingBox { x: x + 1., x2: x + 3., y: 16., y2: 17. }
            } else {
                BoundingBox { x, x2: x + 5., y, y2: y + 5. }
            };
            AddDebugInformationCharacter::new(Some(17), None, style, b, RenderOrder::Original { order, sub: 0 },
                5., false, None, false, Payload::SourceGlyph {
                    cid: if mark { 411 } else { 301 }, decode: UnicodeDecodeStatus::Decoded { text: text.into() },
                    visual_bbox: ink, scope: scope.clone(), render_mode: SourceRenderMode::Fill, visibility: Default::default(),
                })
        };
        let area = BoundingBox { x: 0., y: 0., x2: 200., y2: 60. };
        let source = |chars| Part::StyledSourceText {
            value: AddDebugInformationStyledSourceText::new(false, area, style, chars),
        };
        let target = |text: &str| Part::TranslatedText {
            value: AddDebugInformationStyledUnicodeText::new(Some(17), Some(style), text.into()),
        };
        let mut failures = Vec::new();
        for (mark, inline, before, gap, order, changed, expected) in [
            ("`", false, true, "none", 2, false, true),
            ("´", false, false, "synthetic", 2, false, true),
            ("¨", false, true, "synthetic", 2, false, true),
            ("ˇ", true, false, "none", 2, false, true),
            ("ˇ", true, true, "none", 2, false, true),
            ("ˇ", true, false, "kept", 2, false, true),
            ("ˇ", true, true, "kept", 2, false, true),
            ("ˇ", true, false, "repeated", 2, false, false),
            ("ˇ", true, false, "renamed", 2, false, false),
            ("ˇ", true, false, "suffix", 2, false, false),
            ("ˇ", true, false, "lost_suffix", 2, false, false),
            ("ˇ", true, false, "spans", 2, false, true),
            ("ˇ", true, false, "combined", 2, false, false),
            ("ˇ", true, false, "link", 2, false, false),
            ("¨", false, false, "leading", 2, false, true),
            ("¨", false, false, "outside", 2, false, false),
            ("¨", false, false, "real", 2, false, false),
            ("¨", false, false, "new_space", 2, false, false),
            ("¨", false, false, "renamed", 2, false, false),
            ("¨", false, false, "longer_end", 2, false, false),
            ("¨", false, true, "longer_start", 2, false, false),
            ("´", false, true, "same_word", 2, false, true),
            ("ʰ", false, true, "none", 2, false, false),
            ("¯", false, false, "variable", 2, false, false),
            ("¨", false, false, "synthetic", 8, false, false),
            ("ˇ", true, false, "none", 2, true, false),
            ("´", false, false, "synthetic", 2, true, false),
            ("^", false, false, "none", 2, false, false),
            ("'", false, true, "none", 2, false, false),
            ("\u{301}", false, false, "none", 2, false, false),
        ] {
            let base = glyph("c", 10., if before { 3 } else { 1 }, false);
            let accent = glyph(mark, 10.25, order, true);
            let mut pool = FormulaPool::new();
            let target_letter = if changed { "A" } else { "c" };
            let (original, translated) = if inline {
                let mut chars = vec![glyph("B", 5., 0, false), base, accent, glyph("m", 15., 4, false)];
                if before { chars.swap(1, 2); }
                let pair = if before { format!("{mark}{target_letter}") } else { format!("{target_letter}{mark}") };
                let text = match gap {
                    "renamed" => format!("B{pair}A"),
                    "suffix" => format!("B{pair}mA"),
                    "combined" => format!("B{pair}m\u{301}"),
                    "repeated" => format!("B{pair}m B{pair}m"),
                    _ => format!("B{pair}m"),
                };
                let result = match gap {
                    "kept" => source(chars.clone()),
                    "link" => Part::TranslatedText {
                        value: AddDebugInformationStyledUnicodeText::new(Some(23), Some(style), text),
                    },
                    _ => target(&text),
                };
                let tail = match gap {
                    "spans" => Some(chars.split_off(3)),
                    "lost_suffix" => Some(vec![glyph("A", 20., 5, false)]),
                    _ => None,
                };
                let mut original = vec![source(chars)];
                if let Some(extra) = tail { original.push(source(extra)); }
                (original, vec![result])
            } else {
                let mut characters = vec![to_sf_from_add_debug_char(&accent)];
                let space = BoundingBox { x: 13., x2: if gap == "outside" { 17. } else { 15. }, y: 10., y2: 20. };
                if matches!(gap, "synthetic" | "leading" | "outside") {
                    characters.push(StylesAndFormulasCharacter::new(None, None, style, space,
                        RenderOrder::OcrForeground { sub: 0 }, 2., false, None, false, None,
                        StylesAndFormulasCharacterPayload::SyntheticSpace { visual_bbox: space }));
                    if gap == "leading" { characters.reverse(); }
                } else if gap == "real" {
                    characters.push(to_sf_from_add_debug_char(&glyph(" ", 15., 4, false)));
                }
                let id = pool.push(Formula { expression: Some(mark.into()), continues_previous: false, bounding_box: area,
                    characters, curves: vec![], forms: vec![], x_offset: 0., y_offset: 0., x_advance: 0., protection_reasons: vec![] });
                let mut left = vec![glyph("B", 5., 0, false)];
                let mut right = vec![glyph("m", 15., 4, false)];
                if gap == "variable" {
                    left = vec![glyph("(", 5., 0, false)];
                    right = vec![glyph(")", 15., 4, false)];
                }
                if matches!(gap, "longer_end" | "longer_start" | "same_word") {
                    left.insert(0, glyph(" ", 0., 0, false));
                    right.push(glyph(" ", 20., 5, false));
                }
                if before { right.insert(0, base); } else { left.push(base); }
                let mut prefix = if before { "B".to_owned() } else { format!("B{target_letter}") };
                if gap == "longer_start" { prefix.insert(0, 'A'); }
                if gap == "leading" { prefix.push(' '); }
                let suffix = match (before, gap) {
                    (true, "synthetic") => format!(" {target_letter}m"),
                    (true, _) => format!("{target_letter}m"),
                    (false, "none" | "leading") => "m".into(),
                    (false, "longer_end") => "mA".into(),
                    (false, "renamed") => "A".into(),
                    _ => " m".into(),
                };
                (vec![source(left), Part::Formula { id }, source(right)],
                    vec![target(&prefix), Part::Formula { id }, target(&suffix)])
            };
            let p = AddDebugInformationParagraph::new(vec![], ParagraphId(1),
                ParagraphOrigin::DocumentText { debug_id: DebugId("ref".into()), layout_id: LayoutId(1),
                    layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "reference_entry:1:0".into() },
                Some(area), Some(style), translated, original, scope.clone(), None, false, false, None,
                ParagraphOcrState::VisibleVector, None,
                ParagraphTranslationOutcome::Translated { path: TranslationPath::LlmOnly, formulas: FormulaReport::empty() });
            let units = stage.prepare_paragraph_units(&p, &pool, &styles, &FontTable::default(),
                ParagraphPlan::default()).unwrap().units;
            let pair = units.iter().filter_map(|u| u.formula.as_ref()).find(|f| f.x_advance > 0.);
            if pair.is_some() != expected {
                failures.push((mark, inline, before, gap, order, changed));
            } else if let Some(formula) = pair {
                assert_eq!(units.len(), 3);
                assert_eq!(formula.x_advance, 5.);
                assert_eq!(formula.pdf_character.len(), 2);
                let a = &formula.pdf_character[usize::from(!before)];
                let b = &formula.pdf_character[usize::from(before)];
                assert_eq!((a.r#box.x - b.r#box.x, a.r#box.y - b.r#box.y), (0.25, 2.));
                assert_eq!((a.link_anchor_id, b.link_anchor_id), (Some(17), Some(17)));
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    fn reference_accent_requires_one_overlapping_letter_in_the_same_scope() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{AddDebugInformationStyledSourceText, AddDebugInformationStyledUnicodeText, DebugId,
            Formula, FormulaProtectionReason, FormulaReport, LayoutId, ParagraphLayoutRole, ParagraphOcrState,
            SourceRenderMode, TranslationPath, UnicodeDecodeStatus, XobjId};
        use AddDebugInformationParagraphContent as Part;
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face], ..Default::default() };
        let stage = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let mut styles = StylePool::new();
        let mut style = |name: &str, size| styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some(name.into()), font_size: Some(size),
        });
        let normal = style("Test", 10.);
        let accent = style("OriginalAccent", 10.);
        let small = style("OriginalScript", 6.);
        let main = RenderScope::PageMainStream;
        let area = BoundingBox { x: 0., x2: 100., y: 0., y2: 60. };
        let mut run = |symbol: &str, x: f64, rise: f64, scope: RenderScope, left: f64, right: f64, target: &str| {
            let mut pool = FormulaPool::new();
            let script = matches!(symbol, "1" | "2");
            let ink = BoundingBox { x: x + 1., x2: x + 3.5, y: 10. + rise, y2: 11. + rise };
            let mark = StylesAndFormulasCharacter::new(Some(7), Some(1.02), if script { small } else { accent },
                BoundingBox { x, x2: x + 5., y: 10., y2: 20. }, RenderOrder::Original { order: 2, sub: 0 },
                5., false, None, false, None, StylesAndFormulasCharacterPayload::SourceGlyph {
                    cid: 127, decode: UnicodeDecodeStatus::Decoded { text: symbol.into() }, visual_bbox: ink,
                    scope, render_mode: SourceRenderMode::Fill, visibility: Default::default(),
                });
            let id = pool.push(Formula {
                expression: Some(symbol.into()), continues_previous: false, bounding_box: ink, characters: vec![mark],
                curves: vec![], forms: vec![], x_offset: ink.x - left - 5., y_offset: rise,
                x_advance: if symbol == "+" { 19. } else { 0. },
                protection_reasons: if script { vec![FormulaProtectionReason::CornerMark] } else { vec![] },
            });
            let source = |letter: char, x: f64, order| {
                let b = BoundingBox { x, x2: x + 5., y: 10., y2: 20. };
                let glyph = babeldoc_ir::AddDebugInformationCharacter::new(Some(9), Some(0.98), normal, b,
                    RenderOrder::Original { order, sub: 0 }, 5., false, None, false,
                    babeldoc_ir::AddDebugInformationCharacterPayload::SourceGlyph {
                        cid: letter as i64, decode: UnicodeDecodeStatus::Decoded { text: letter.to_string() },
                        visual_bbox: BoundingBox { x: x + 0.3, x2: x + 4.8, y: 10., y2: 14.5 },
                        scope: main.clone(), render_mode: SourceRenderMode::Fill, visibility: Default::default(),
                    });
                Part::StyledSourceText { value: AddDebugInformationStyledSourceText::new(false, b, normal, vec![glyph]) }
            };
            let translated = |s: &str| Part::TranslatedText {
                value: AddDebugInformationStyledUnicodeText::new(Some(9), Some(normal), s.into()),
            };
            let p = AddDebugInformationParagraph::new(vec![], ParagraphId(1),
                ParagraphOrigin::DocumentText { debug_id: DebugId("ref".into()), layout_id: LayoutId(1),
                    layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "reference_entry:27:0".into() },
                Some(area), Some(normal), vec![translated("AB"), Part::Formula { id }, translated(target)],
                vec![source('B', left, 1), Part::Formula { id }, source('c', right, 3)],
                main.clone(), None, false, false, None, ParagraphOcrState::VisibleVector, None,
                ParagraphTranslationOutcome::Translated { path: TranslationPath::LlmOnly, formulas: FormulaReport::empty() });
            let mut units = stage.prepare_paragraph_units(&p, &pool, &styles, &FontTable::default(),
                ParagraphPlan::default()).unwrap().units;
            let (placed, fitted) = stage.layout(&mut units, &area, None, 0.9, 1.3,
                LineIndent::Hanging { body_start: 0, width: 0. }, true, Alignment::Left, true, false).unwrap();
            assert!(fitted);
            let chars = placed.into_iter().flat_map(|mut u| u.render(&mut styles).unwrap().0).collect::<Vec<_>>();
            assert_eq!(chars.len(), 5);
            let mark_font = if script { "OriginalScript" } else { "OriginalAccent" };
            assert_eq!(styles.get(*chars[2].style()).font_key.as_deref(), Some(mark_font));
            assert_eq!(*chars[2].link_anchor_id(), Some(7));
            assert_eq!(*chars[2].horizontal_aspect(), Some(1.02));
            assert!(matches!(chars[2].payload(), TypesettingCharacterPayload::SourceGlyph { cid: 127, .. }));
            chars
        };
        for (symbol, x, rise, scope, right, target) in [
            ("¨", 11., 5.5, main.clone(), 16., "cA"),
            ("¨", 10., 5.5, RenderScope::FormXobject { xobj_id: XobjId(3) }, 10., "cA"),
            ("¨", 10., 5.5, main.clone(), 10., "BA"),
            ("¨", 5., 5.5, main.clone(), 5., "cA"),
            ("+", 10., 5.5, main.clone(), 10., "cA"),
            ("´", 10., 0., main.clone(), 10., "cA"),
            ("1", 10., 5.5, main.clone(), 10., "cA"),
            ("2", 10., -2., main.clone(), 10., "cA"),
        ] {
            let chars = run(symbol, x, rise, scope, 5., right, target);
            if symbol == "+" {
                assert!((chars[3].bounding_box().x - chars[2].bounding_box().x - 3.15).abs() < 1e-6);
            }
            assert!(matches!(chars[1].payload(), TypesettingCharacterPayload::RenderedGlyph { .. }));
            assert!(matches!(chars[3].payload(), TypesettingCharacterPayload::RenderedGlyph { .. }));
        }
        for (symbol, x, left, at, cid, delta) in [
            ("¨", 9.898, 5., 3, 99, -0.0918),
            ("´", 9.8236, 5., 3, 99, -0.15876),
            ("¨", 5.06909, 5., 1, 66, 0.062181),
        ] {
            let chars = run(symbol, x, 5.5, main.clone(), left, 10., "cA");
            let mark = chars[2].bounding_box();
            let base = chars[at].bounding_box();
            assert!((mark.x - base.x - delta).abs() < 1e-6, "{symbol} dx={}", mark.x - base.x);
            assert_eq!(mark.y, base.y);
            assert_eq!(*chars[at].horizontal_aspect(), Some(0.98));
            assert_eq!(*chars[at].link_anchor_id(), Some(9));
            assert!(matches!(chars[at].payload(), TypesettingCharacterPayload::SourceGlyph { cid: n, .. } if *n == cid));
            assert!((chars[at.max(2) + 1].bounding_box().x - base.x - 4.5).abs() < 1e-6);
        }
    }


    #[test]
    fn a_continuation_only_wraps_with_its_original_predecessor() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{DebugId, Formula, FormulaReport, LayoutId, ParagraphLayoutRole,
            ParagraphOcrState, TranslationPath};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face], ..Default::default() };
        let stage = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let bounds = BoundingBox { x: 0., y: 0., x2: 10., y2: 10. };
        let mut pool = FormulaPool::new();
        let [head, tail, other] = [false, true, false].map(|continues_previous| pool.push(Formula {
            expression: None, continues_previous, bounding_box: bounds, characters: vec![],
            curves: vec![], forms: vec![], x_offset: 0., y_offset: 0., x_advance: 0., protection_reasons: vec![],
        }));
        let groups = |ids: &[babeldoc_ir::FormulaId]| {
            let content = ids.iter().map(|&id| AddDebugInformationParagraphContent::Formula { id }).collect();
            // Drafts have the page formula pool and translated content only.
            let paragraph = AddDebugInformationParagraph::new(vec![], ParagraphId(1),
                ParagraphOrigin::DocumentText { debug_id: DebugId("step".into()), layout_id: LayoutId(0),
                    layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "plain text".into() },
                Some(bounds), None, content, vec![], RenderScope::PageMainStream, None, false, false, None,
                ParagraphOcrState::VisibleVector, None, ParagraphTranslationOutcome::Translated {
                    path: TranslationPath::LlmOnly, formulas: FormulaReport::empty() });
            stage.prepare_paragraph_units(&paragraph, &pool, &StylePool::new(), &FontTable::default(),
                ParagraphPlan::default()).unwrap().units.into_iter().map(|unit| unit.keep_together_end).collect::<Vec<_>>()
        };
        assert_eq!(groups(&[head, tail, other]), [Some(2), Some(2), None]);
        assert_eq!(groups(&[other, head, tail]), [None, Some(3), Some(3)]);
        assert_eq!(groups(&[other, tail, head]), [None, None, None]);
        // The head moved to another paragraph and an unrelated formula is now adjacent.
        assert_eq!(groups(&[other, tail]), [None, None]);
        assert_eq!(groups(&[tail]), [None]);
    }

    #[test]
    fn subscript_wraps_with_its_translated_base_only() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{AddDebugInformationStyledUnicodeText, DebugId, Formula, FormulaProtectionReason::*,
            FormulaReport, LayoutId, ParagraphLayoutRole, ParagraphOcrState, TranslationPath};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face], ..Default::default() };
        let stage = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let mut styles = StylePool::new();
        let style = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Test".into()), font_size: Some(10.),
        });
        let bounds = BoundingBox { x: 0., y: 0., x2: 9., y2: 5. };
        let small = styles.push(CharacterStyle {
            graphic_state: GraphicStateId(0), font_key: Some("Test".into()), font_size: Some(7.),
        });
        let prepare = |prefix: &str, expression: &str, y_offset, reason| {
            let mut pool = FormulaPool::new();
            let characters = expression.chars().enumerate().map(|(i, c)| {
                let x = i as f64 * 3.;
                let b = BoundingBox { x, x2: x + 3., ..bounds };
                StylesAndFormulasCharacter::new(None, None, small, b, RenderOrder::Original { order: i as i64, sub: 0 },
                    3., false, None, false, None, StylesAndFormulasCharacterPayload::SourceGlyph {
                        cid: c as i64, decode: babeldoc_ir::UnicodeDecodeStatus::Decoded { text: c.to_string() },
                        visual_bbox: b, scope: RenderScope::PageMainStream, render_mode: babeldoc_ir::SourceRenderMode::Fill,
                        visibility: Default::default(),
                    })
            }).collect();
            let id = pool.push(Formula {
                expression: Some(expression.into()), continues_previous: false, bounding_box: bounds,
                characters, curves: vec![], forms: vec![], x_offset: 0., y_offset, x_advance: 0.,
                protection_reasons: vec![reason],
            });
            let content = vec![
                AddDebugInformationParagraphContent::TranslatedText {
                    value: AddDebugInformationStyledUnicodeText::new(None, Some(style), prefix.into()),
                },
                AddDebugInformationParagraphContent::Formula { id },
            ];
            let paragraph = AddDebugInformationParagraph::new(vec![], ParagraphId(1),
                ParagraphOrigin::DocumentText { debug_id: DebugId("script".into()), layout_id: LayoutId(0),
                    layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "plain text".into() },
                Some(bounds), Some(style), content, vec![], RenderScope::PageMainStream, None, false, false, None,
                ParagraphOcrState::VisibleVector, None, ParagraphTranslationOutcome::Translated {
                    path: TranslationPath::LlmOnly, formulas: FormulaReport::empty() });
            stage.prepare_paragraph_units(&paragraph, &pool, &styles, &FontTable::default(),
                ParagraphPlan { role: Some(Role::Body), ..Default::default() }).unwrap().units
        };
        for english in [true, false] {
            let mut units = prepare("中文 AB", "23c", -2., CornerMark);
            assert_eq!(units.len(), 6);
            let width = units[..5].iter_mut().map(|u| u.layout_width().unwrap()).sum::<f64>();
            let area = BoundingBox { x2: width + 1., y2: 60., ..bounds };
            let (mut placed, fitted) = stage.layout(&mut units, &area, None, 1., 1.2,
                LineIndent::None, english, Alignment::Left, true, false).unwrap();
            assert!(fitted);
            let last = placed[5].box_value().unwrap();
            assert!(placed[1].box_value().unwrap().y > last.y2);
            assert!(placed[3].box_value().unwrap().y < last.y2);
            assert!(placed[4].box_value().unwrap().y < last.y2);
        }
        for (prefix, expr, offset, reason) in [
            ("AB ", "23c", -2., CornerMark), ("AB", "23c", 2., CornerMark),
            ("AB", "2+3", -2., CornerMark), ("AB", "23c", -2., LinkedCitation),
            ("AB", "23c", 0., CornerMark), ("cAB", "23c", -2., CornerMark),
        ] {
            let units = prepare(prefix, expr, offset, reason);
            assert!(!units.is_empty() && units.iter().all(|u| u.keep_together_end.is_none()));
        }
    }

    #[test]
    fn short_abbreviation_keeps_both_parentheses_after_reordering() {
        use super::*;
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let style = LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) };
        for value in ["习（SciML）领", "程(PDEs)中"] {
            let mut units: Vec<_> = value.chars().map(|ch| TypesettingUnit::from_unicode(
                ch.to_string(), face.clone(), 10., style.clone(), RenderScope::PageMainStream, false,
            )).collect();
            mark_short_spans(&mut units, false);
            let end = units.len() - 1;
            assert!(units[1..end].iter().all(|u| u.keep_together_end == Some(end)));
            assert!(units[0].keep_together_end.is_none() && units[end].keep_together_end.is_none());
        }
    }

    #[test]
    fn title_rechecks_last_line_after_shrinking_to_fit_height() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{PageNumber, PageObjectId, PageOcrSignals};

        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()], script: vec![], fallback: vec![] };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let style = LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) };
        let mut units = vec![TypesettingUnit::from_unicode("中".into(), face, 10., style, RenderScope::PageMainStream, false); 16];
        let width = units[0].width().unwrap();
        let bounds = BoundingBox { x: 0., y: 0., x2: 15.8 * width, y2: 26.6 };
        let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), bounds, PageOcrSignals::default(),
            vec![], vec![], StylePool::default(), FormulaPool::default(), vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let plan = ParagraphPlan { role: Some(Role::Title), ..Default::default() };
        let (scale, _, fits) = typesetter.optimal_on_box(&mut page, 0, Some(bounds), false, false,
            &mut units, 1.15, true, false, &mut false, &mut false, plan).unwrap();
        assert!(fits);
        assert_eq!((bounds.x2 / (scale * width)).floor() as usize, units.len());
    }

    #[test]
    fn compact_body_leading_counts_ink_but_not_blank_formula_space() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()], script: vec![], fallback: vec![] };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let style = LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) };
        let letter = || TypesettingUnit::from_unicode("中".into(), face.clone(), 10., style.clone(),
            RenderScope::PageMainStream, false);
        let glyph = |text: &str, bounds: BoundingBox| LocalCharacter {
            source: LocalCharSource::Source {
                original_style: StyleId(0), cid: 1, decode: babeldoc_ir::UnicodeDecodeStatus::Decoded { text: text.into() },
                visual_bbox: bounds, scope: RenderScope::PageMainStream, render_mode: babeldoc_ir::SourceRenderMode::Fill,
                visibility: babeldoc_ir::SourceVisibilitySignals { ca_zero: false, white_text: false, clipped: false, occluded_by_bg: false },
            },
            link_anchor_id: None, horizontal_aspect: None, r#box: bounds, visual_bbox: Some(bounds), pdf_style: style.clone(),
            char_unicode: Some(text.into()), scale: None, vertical: false, advance: bounds.x2 - bounds.x, is_debug_overlay: false,
            is_passthrough_unit: false,
        };
        let area = BoundingBox { x: 0., y: 0., x2: 15., y2: 23. };
        {
            let width = letter().width().unwrap();
            let paragraph = BoundingBox { x2: 4.75 * width, y2: 60., ..area };
            let mut prose = vec![letter(); 7];
            let (mut lines, fit) = typesetter.layout(
                &mut prose, &paragraph, None, 1., 1.35, LineIndent::None, true,
                Alignment::Justify, true, false,
            ).unwrap();
            assert!(fit);
            assert!((lines[3].box_value().unwrap().x2 - paragraph.x2).abs() < 0.01);
            assert!((lines[6].box_value().unwrap().x2 - 3. * width).abs() < 0.01);
        }
        {
            use babeldoc_ir::{PageNumber, PageObjectId, PageOcrSignals};
            let line = BoundingBox { x: 0., y: 1., x2: 40., y2: 9. };
            let crop = BoundingBox { y: 0., ..line };
            let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop,
                PageOcrSignals::default(), vec![], vec![], StylePool::default(), FormulaPool::default(),
                vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let marker = BoundingBox { x: 0., y: 0., x2: 5., y2: 10.4 };
            let number = TypesettingUnit::from_formula(LocalFormula {
                r#box: marker, pdf_character: vec![glyph("3.", marker)], pdf_curve: vec![], pdf_form: vec![],
                x_offset: 0., y_offset: 0., x_advance: 0.,
            }, RenderScope::PageMainStream);
            let mut reference = [number, letter(), letter()];
            let plan = ParagraphPlan { role: Some(Role::Body), ..Default::default() };
            let (scale, _, fits) = typesetter.optimal_on_box(&mut page, 0, Some(line), false, false,
                &mut reference, 1., true, false, &mut false, &mut false, plan).unwrap();
            assert!(fits && (0.8..=0.85).contains(&scale), "reference scale {scale}");
        }
        {
            use babeldoc_ir::{PageNumber, PageObjectId, PageOcrSignals};
            let bounds = BoundingBox { x: 0., y: 0., x2: 20., y2: 33.5 };
            let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), bounds,
                PageOcrSignals::default(), vec![], vec![], StylePool::default(), FormulaPool::default(),
                vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let symbol = BoundingBox { x: 0., y: 0., x2: 18., y2: 8. };
            let formula = TypesettingUnit::from_formula(LocalFormula {
                r#box: symbol, pdf_character: vec![glyph("z", symbol)], pdf_curve: vec![], pdf_form: vec![],
                x_offset: 0., y_offset: 0., x_advance: 0.,
            }, RenderScope::PageMainStream);
            let mut units = [letter(), letter(), letter(), letter(), formula, letter(), letter(), letter(), letter()];
            let plan = ParagraphPlan { role: Some(Role::Body), ..Default::default() };
            let (scale, _, fits) = typesetter.optimal_on_box(&mut page, 0, Some(bounds), false, false,
                &mut units, 1., true, false, &mut false, &mut false, plan).unwrap();
            assert!(fits && scale == 1., "tight formula paragraph scale {scale}");
        }
        for (depth, fits) in [(0., true), (9., false)] {
            let nominal = BoundingBox { x: 0., y: -depth, x2: 5., y2: 18. };
            let formula = TypesettingUnit::from_formula(LocalFormula {
                r#box: nominal, pdf_character: vec![glyph("x", BoundingBox { x2: 4., y2: 6., ..nominal }),
                    glyph(" ", BoundingBox { x: 4., y: 0., ..nominal })],
                pdf_curve: vec![], pdf_form: vec![], x_offset: 0., y_offset: -depth, x_advance: 0.,
            }, RenderScope::PageMainStream);
            let mut units = [formula, letter(), letter(), letter(), letter()];
            let (_, fit) = typesetter.layout(&mut units, &area, None, 1., 1.2, LineIndent::None, true,
                Alignment::Left, true, true).unwrap();
            assert_eq!(fit, fits, "formula descends {depth}pt");
        }
        let column = BoundingBox { x: 10., y: 0., x2: 50., y2: 60. };
        let page = BoundingBox { x: 0., x2: 120., y2: 80., ..column };
        for (width, gap, indent, fits) in [
            (40., 0., LineIndent::None, true),
            (55., 0., LineIndent::None, false),
            (39., 2., LineIndent::None, false),
            (35., 0., LineIndent::Hanging { body_start: 0, width: 5. }, true),
            (36., 0., LineIndent::Hanging { body_start: 0, width: 5. }, false),
        ] {
            let bounds = BoundingBox { x: 0., y: 0., x2: width, y2: 8. };
            let formula = TypesettingUnit::from_formula(LocalFormula {
                r#box: bounds, pdf_character: vec![glyph("x", bounds)], pdf_curve: vec![], pdf_form: vec![],
                x_offset: gap, y_offset: 0., x_advance: 0.,
            }, RenderScope::PageMainStream);
            let mut units = [letter(), formula];
            let (mut placed, fit) = typesetter.layout(&mut units, &column, Some(page), 1., 1.2, indent,
                true, Alignment::Left, true, false).unwrap();
            assert_eq!(fit, fits, "formula width {width}, gap {gap}");
            if fits {
                assert!(placed[0].box_value().unwrap().y > placed[1].box_value().unwrap().y);
                assert_eq!(placed[1].box_value().unwrap().x2, column.x2);
            }
        }
        for (prefix, suffix) in [("图 ", ""), ("表", ""), ("", " nm")] {
            let bounds = BoundingBox { x: 0., y: 0., x2: 5., y2: 8. };
            let number = TypesettingUnit::from_formula(LocalFormula {
                r#box: bounds, pdf_character: vec![glyph("7", bounds)], pdf_curve: vec![], pdf_form: vec![],
                x_offset: 3., y_offset: 0., x_advance: 0.,
            }, RenderScope::PageMainStream);
            let text_unit = |symbol: char| TypesettingUnit::from_unicode(symbol.to_string(), face.clone(), 10.,
                style.clone(), RenderScope::PageMainStream, false);
            let mut units = vec![letter(), letter()];
            units.extend(prefix.chars().map(text_unit));
            units.push(number);
            units.extend(suffix.chars().map(text_unit));
            mark_short_spans(&mut units, false);
            let natural = units.iter_mut().map(|unit| unit.width().unwrap()).sum::<f64>();
            let spacing = if prefix == "图 " { 0. } else { letter().width().unwrap() * 0.25 };
            let area = BoundingBox { x2: natural + spacing + 1., y2: 60., ..area };
            let (mut placed, fit) = typesetter.layout(&mut units, &area, None, 1., 1.2, LineIndent::None,
                true, Alignment::Left, true, false).unwrap();
            assert!(fit, "{prefix}7{suffix}");
            let last_line = placed.last_mut().unwrap().box_value().unwrap().y;
            assert!(placed[1].box_value().unwrap().y > last_line, "{prefix}7{suffix}");
            assert!(placed[2..].iter_mut().all(|unit| unit.box_value().unwrap().y == last_line), "{prefix}7{suffix}");
        }
        let mut units = vec![letter(); 9];
        mark_body_tail(&mut units);
        let area = BoundingBox { x2: 40., ..area };
        let (mut placed, fit) = typesetter.layout(&mut units, &area, None, 1., 1.2, LineIndent::None, true,
            Alignment::Left, true, false).unwrap();
        assert!(fit && placed.len() == 9);
        assert!(placed[4].box_value().unwrap().y > placed[5].box_value().unwrap().y);
        assert_eq!(placed[5].box_value().unwrap().y, placed[8].box_value().unwrap().y);
    }

    #[test]
    fn short_heading_clears_paired_rules_without_following_unrelated_strokes() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{CtmId, CurveKind, DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId,
            PageOcrSignals, ParagraphLayoutRole, ParagraphOcrState, TranslationPath, XobjId};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()], ..Default::default() };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let crop = BoundingBox { x: 0., y: 0., x2: 120., y2: 120. };
        let title = BoundingBox { x: 10., y: 88., x2: 45., y2: 100. };
        let below = BoundingBox { x: 15., y: 77., x2: 60., y2: 87.9 };
        let place = |top: f64, end: f64, scope: RenderScope, lower: bool| {
            let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop, PageOcrSignals::default(),
                vec![], vec![], StylePool::default(), FormulaPool::default(), vec![], vec![], vec![], vec![],
                vec![], vec![], vec![]);
            for (i, area) in [title, below].into_iter().enumerate() {
                page.paragraphs_mut().push(TypesettingParagraph::new(vec![], ParagraphId(i as u32 + 1),
                    ParagraphOrigin::DocumentText { debug_id: DebugId(i.to_string()), layout_id: LayoutId(i as u32),
                        layout_role: ParagraphLayoutRole::Title, raw_layout_label: "title".into() }, Some(area), Some(area),
                    None, vec![], RenderScope::PageMainStream, Some("中文".into()), None, false, false, None,
                    ParagraphOcrState::VisibleVector, None, ParagraphTranslationOutcome::Translated {
                        path: TranslationPath::Ordinary, formulas: FormulaReport::empty() },
                    ParagraphTypesettingOutcome::PassthroughPreserved));
            }
            let mut rule = |y, x2, scope| {
                let area = BoundingBox { x: 10., y, x2, y2: y };
                page.curves_mut().push(TypesettingCurve::new(area, GraphicStateId(0), None, scope,
                    RenderOrder::Original { order: 1, sub: 0 }, CtmId(0), None,
                    CurveKind::Path { fill_background: false, stroke_path: true, evenodd: false, primitive_rect: None,
                        segments: vec![], render_in_normal_mode: true }));
            };
            rule(top, end, scope);
            if lower { rule(85.6, 100., RenderScope::PageMainStream); }
            let units = "中文".chars().map(|c| TypesettingUnit::from_unicode(c.to_string(), face.clone(), 10.,
                LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) },
                RenderScope::PageMainStream, false)).collect();
            let plan = ParagraphPlan { role: Some(Role::Heading), preferred_scale: Some(1.15), ..Default::default() };
            let mut prepared = PreparedParagraphUnits { units, ..Default::default() };
            let (scale, fitted) = typesetter.measure_paragraph(&mut page, 0, &mut prepared, plan).unwrap();
            assert!(fitted);
            assert_eq!(*page.paragraphs()[0].bounding_box(), Some(title));
            page.paragraphs_mut()[0].set_optimal_scale(Some(scale));
            typesetter.render_paragraph(&mut page, 0, &mut prepared, GraphicStateId(0), plan).unwrap();
            assert_eq!(*page.paragraphs()[1].bounding_box(), Some(below));
            assert_eq!(page.paragraphs()[0].content().len(), 2);
            let TypesettingParagraphContent::RenderedCharacter { value } = &page.paragraphs()[0].content()[0] else { panic!() };
            let size = page.styles().get(*value.style()).font_size.unwrap();
            assert_eq!(size, scale * 10.);
            let [_, bottom, _, ink_top] = face.glyph_bounds('中', size).unwrap();
            (scale, value.bounding_box().y + bottom, value.bounding_box().y + ink_top)
        };
        let plain = place(98.4, 100., RenderScope::PageMainStream, false);
        assert_eq!(plain.0, 1.15);
        assert_eq!(place(98.4, 100., RenderScope::FormXobject { xobj_id: XobjId(1) }, true), plain);
        assert_eq!(place(98.4, 95., RenderScope::PageMainStream, true), plain);
        assert_eq!(place(98.4, 30., RenderScope::PageMainStream, true), plain);
        let (scale, bottom, top) = place(98.4, 100., RenderScope::PageMainStream, true);
        assert!(top < 98.4 && bottom > 85.6, "scale={scale}, top gap={}, bottom gap={}", 98.4 - top, bottom - 85.6);
        assert!((scale - 0.95).abs() < 0.001);
    }

    #[test]
    fn body_keeps_its_size_when_leading_or_free_space_suffices_and_respects_rules() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{CtmId, CurveKind, DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId,
            PageOcrSignals, ParagraphLayoutRole, ParagraphOcrState, TranslationPath};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()],
            script: vec![], fallback: vec![] };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let right = BoundingBox { x: 35., y: 40., x2: 55., y2: 80.2 };
        let below = BoundingBox { x: 10., x2: 30., ..right };
        let upper_right = BoundingBox { y: 101., y2: 110., ..right };
        for (label, height, rule_y, graphic, column_right, page_top, repeats, full_size, expanded) in [
            ("plain text", 34., 64., right, 30., 110., 6, true, false),
            ("figure_caption", 34., 64., right, 30., 110., 6, true, false),
            ("list_item", 20., 58., right, 30., 110., 6, true, true),
            ("plain text", 20., 78., right, 30., 110., 6, false, false),
            ("list_item", 20., 58., below, 30., 110., 6, false, false),
            ("plain text", 5.8, 92.2, right, 30., 110., 1, true, true),
            ("plain text", 5.8, 92.2, right, 30., 100., 1, false, false),
            ("plain text", 9.984, 88., right, 30., 100., 1, true, false),
            ("plain text", 5.8, 70., right, 30., 110., 1, true, false),
            ("plain text", 5.8, 92.2, right, 55., 110., 4, true, true),
            ("plain text", 5.8, 92.2, upper_right, 55., 110., 4, false, false),
        ] {
            let crop = BoundingBox { x: 0., y: 0., x2: 100., y2: page_top };
            let bounds = BoundingBox { x: 10., y: 100. - height, x2: 30., y2: 100. };
            let layouts = vec![babeldoc_ir::TypesettingLayoutRegion::new(LayoutId(1), graphic, "figure".into())];
            let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop, PageOcrSignals::default(),
                vec![], vec![], StylePool::default(), FormulaPool::default(), layouts, vec![], vec![], vec![],
                vec![], vec![], vec![]);
            let rule = BoundingBox { x: 0., y: rule_y, x2: 60., y2: rule_y };
            page.curves_mut().push(TypesettingCurve::new(rule, GraphicStateId(0), None, RenderScope::PageMainStream,
                RenderOrder::Original { order: 1, sub: 0 }, CtmId(0), None,
                CurveKind::Path { fill_background: false, stroke_path: true, evenodd: false, primitive_rect: None,
                    segments: vec![], render_in_normal_mode: true }));
            let text = "中文".repeat(repeats);
            let units = text.chars().map(|c| TypesettingUnit::from_unicode(c.to_string(), face.clone(), 10.,
                LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) },
                RenderScope::PageMainStream, false)).collect();
            page.paragraphs_mut().push(TypesettingParagraph::new(vec![], ParagraphId(1),
                ParagraphOrigin::DocumentText { debug_id: DebugId("body".into()), layout_id: LayoutId(0),
                    layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: label.into() }, Some(bounds), Some(bounds),
                None, vec![], RenderScope::PageMainStream, Some(text), None, false, false, None,
                ParagraphOcrState::VisibleVector, None, ParagraphTranslationOutcome::Translated {
                    path: TranslationPath::Ordinary, formulas: FormulaReport::empty() },
                ParagraphTypesettingOutcome::PassthroughPreserved));
            let plan = ParagraphPlan { column_right: Some(column_right), ..page_plans(&page, crop, 0, &HashMap::new())[0] };
            let mut prepared = PreparedParagraphUnits { units, ..Default::default() };
            let (scale, fitted) = typesetter.measure_paragraph(&mut page, 0, &mut prepared, plan).unwrap();
            assert!(fitted, "{label} at height {height}");
            assert_eq!(*page.paragraphs()[0].bounding_box(), Some(bounds));
            page.paragraphs_mut()[0].set_optimal_scale(Some(scale));
            typesetter.render_paragraph(&mut page, 0, &mut prepared, GraphicStateId(0), plan).unwrap();
            let paragraph = &page.paragraphs()[0];
            assert_eq!(paragraph.content().len(), 2 * repeats);
            assert!(paragraph.bounding_box().unwrap().y >= rule_y + 2.);
            for item in paragraph.content() {
                let TypesettingParagraphContent::RenderedCharacter { value } = item else { panic!() };
                assert!(value.bounding_box().y >= rule_y + 2.);
                assert!(value.bounding_box().y2 <= page_top);
                let glyph = value.bounding_box();
                assert!(glyph.x2 <= graphic.x || glyph.x >= graphic.x2 || glyph.y >= graphic.y2 || glyph.y2 <= graphic.y,
                    "glyph {glyph:?} intersects graphic {graphic:?}");
                assert_eq!(page.styles().get(*value.style()).font_size, Some(10. * scale));
            }
            assert_eq!(scale == 1., full_size, "{label} at height {height}: scale={scale}");
            assert_eq!(*paragraph.typesetting_outcome(), ParagraphTypesettingOutcome::Fitted { scale, expanded_box: expanded });
        }
    }

    #[test]
    fn nested_subscript_clears_only_overlapping_ink_in_the_next_algorithm_row() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{AddDebugInformationCharacter, AddDebugInformationCharacterPayload,
            AddDebugInformationStyledSourceText, DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
            ParagraphLayoutRole, ParagraphOcrState, PassthroughReason, TranslationPath, XobjId};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()], ..Default::default() };
        let stage = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let main = RenderScope::PageMainStream;
        let style = LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) };
        let letter = TypesettingUnit::from_unicode("中".into(), face, 10., style.clone(), main.clone(), false);
        let glyph = |text: &str, bounds: BoundingBox| LocalCharacter {
            source: LocalCharSource::Source {
                original_style: StyleId(0), cid: 1, decode: babeldoc_ir::UnicodeDecodeStatus::Decoded { text: text.into() },
                visual_bbox: bounds, scope: main.clone(), render_mode: babeldoc_ir::SourceRenderMode::Fill,
                visibility: Default::default(),
            },
            link_anchor_id: None, horizontal_aspect: None, r#box: bounds, visual_bbox: Some(bounds), pdf_style: style.clone(),
            char_unicode: Some(text.into()), scale: None, vertical: false, advance: bounds.x2 - bounds.x, is_debug_overlay: false,
            is_passthrough_unit: false,
        };
        let crop = BoundingBox { x: 0., y: 0., x2: 120., y2: 100. };
        let upper = BoundingBox { x: 10., y: 60., x2: 80., y2: 70. };
        let lower = BoundingBox { x: 10., y: 48., x2: 80., y2: 58. };
        for (case, expected) in [("collision", 0.95), ("short", 1.), ("space", 1.), ("gap", 1.),
            ("other block", 1.), ("other scope", 1.), ("fixed", 1.), ("fixed ink", 0.95),
            ("superscript", 0.95), ("short upper", 1.), ("plain", 1.), ("upper comment", 0.95),
            ("lower comment", 0.95), ("other block comment", 1.), ("restored", 0.95), ("three rows", 0.95),
            ("restored power", 0.95), ("restored gap", 1.)] {
            let mut styles = StylePool::new();
            let id = styles.push(CharacterStyle { font_key: None, font_size: Some(10.), graphic_state: GraphicStateId(0) });
            let row = |number, layout_id, rect, scope, fixed: bool| TypesettingParagraph::new(
                vec![], ParagraphId(number), ParagraphOrigin::DocumentText {
                    debug_id: DebugId(number.to_string()), layout_id: LayoutId(layout_id),
                    layout_role: ParagraphLayoutRole::OtherText { label: crate::shared::layout_helper::ALGORITHM_ROW.into() },
                    raw_layout_label: "plain text".into(),
                }, Some(rect), Some(rect), Some(id), vec![], scope, Some("中文".into()), Some(1.), false, false, None,
                ParagraphOcrState::VisibleVector, None, if fixed {
                    ParagraphTranslationOutcome::Passthrough { reason: PassthroughReason::ProtectedSource, formulas: FormulaReport::empty() }
                } else {
                    ParagraphTranslationOutcome::Translated { path: TranslationPath::Ordinary, formulas: FormulaReport::empty() }
                }, ParagraphTypesettingOutcome::PassthroughPreserved);
            let scope = if case == "other scope" { RenderScope::FormXobject { xobj_id: XobjId(1) } } else { main.clone() };
            let first = match case {
                "upper comment" => BoundingBox { x2: 40., ..upper },
                "plain" => BoundingBox { y2: 64.5, ..upper },
                _ => upper,
            };
            let peer = match case {
                "gap" => BoundingBox { y: 46., y2: 56., ..lower },
                "lower comment" | "other block comment" => BoundingBox { x2: 20., ..lower },
                _ => lower,
            };
            let formula = TypesettingUnit::from_formula(LocalFormula {
                r#box: BoundingBox { x: 0., y: -5.5, x2: 6., y2: 2. },
                pdf_character: vec![glyph("L", BoundingBox { x: 0., y: -3., x2: 3., y2: 2. }),
                    glyph(if case == "space" { " " } else { "2" }, BoundingBox { x: 3.5, y: -5.5, x2: 6., y2: -2.5 })],
                pdf_curve: vec![], pdf_form: vec![], x_offset: 0., y_offset: -5.5, x_advance: 0.,
            }, main.clone());
            let letters = |count| PreparedParagraphUnits { units: vec![letter.clone(); count], ..Default::default() };
            let mut rows = vec![
                PreparedParagraphUnits { units: vec![letter.clone(), letter.clone(), formula.clone()], ..Default::default() },
                letters(if case == "short" { 2 } else { 5 }),
            ];
            let mut formulas = FormulaPool::new();
            if matches!(case, "restored power" | "restored gap") {
                let power_x = if case == "restored gap" { 40. } else { 24. };
                let base = BoundingBox { x: 18., y: 50., x2: 21., y2: 54. };
                let power = BoundingBox { x: power_x, y: 57.4, x2: power_x + 2.5, y2: 60.4 };
                let characters = [("A", base), ("2", power)].into_iter().map(|(text, ink)| {
                    StylesAndFormulasCharacter::new(None, None, id, ink, RenderOrder::Original { order: 2, sub: 0 },
                        ink.x2 - ink.x, false, None, false, None, StylesAndFormulasCharacterPayload::SourceGlyph {
                            cid: 1, decode: babeldoc_ir::UnicodeDecodeStatus::Decoded { text: text.into() },
                            visual_bbox: ink, scope: main.clone(), render_mode: babeldoc_ir::SourceRenderMode::Fill,
                            visibility: Default::default(),
                        })
                }).collect();
                let formula_id = formulas.push(babeldoc_ir::Formula {
                    expression: None, continues_previous: false, bounding_box: BoundingBox { x2: power.x2, y2: power.y2, ..base },
                    characters, curves: vec![], forms: vec![], x_offset: 0., y_offset: 0., x_advance: 0., protection_reasons: vec![],
                });
                rows[0] = letters(5);
                rows[1] = PreparedParagraphUnits {
                    fallback: Some(SourceFallback::MissingStyle),
                    fallback_source_content: vec![AddDebugInformationParagraphContent::Formula { id: formula_id }],
                    ..Default::default()
                };
            }
            let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop, PageOcrSignals::default(),
                vec![], vec![], styles, formulas, vec![], vec![], vec![], vec![
                    row(1, 1, first, main.clone(), false),
                    row(2, if case == "other block" { 2 } else { 1 }, peer, scope, matches!(case, "fixed" | "fixed ink")),
                ], vec![], vec![], vec![]);
            match case {
                "superscript" | "short upper" => {
                    rows[0] = letters(if case == "short upper" { 2 } else { 5 });
                    rows[1] = letters(2);
                    let raised = BoundingBox { x: 0., y: 9.4, x2: 2.5, y2: 12.4 };
                    rows[1].units.push(TypesettingUnit::from_formula(LocalFormula {
                        r#box: raised, pdf_character: vec![glyph("2", raised)], pdf_curve: vec![], pdf_form: vec![],
                        x_offset: 0., y_offset: raised.y, x_advance: 0.,
                    }, main.clone()));
                }
                "plain" => rows[0] = letters(5),
                "upper comment" => {
                    page.paragraphs_mut().insert(1, row(3, 1, BoundingBox { x: 45., ..upper }, main.clone(), false));
                    rows.insert(1, letters(3));
                }
                "lower comment" | "other block comment" => {
                    let layout = if case == "other block comment" { 2 } else { 1 };
                    page.paragraphs_mut().push(row(3, layout, BoundingBox { x: 21., ..lower }, main.clone(), false));
                    rows[1] = letters(2);
                    rows.push(letters(3));
                }
                "fixed ink" | "restored" => {
                    let ink = BoundingBox { x: 23., y: 48., x2: 27., y2: 55. };
                    let character = AddDebugInformationCharacter::new(None, None, id, ink,
                        RenderOrder::Original { order: 2, sub: 0 }, 4., false, None, false,
                        AddDebugInformationCharacterPayload::SourceGlyph {
                            cid: 1, decode: babeldoc_ir::UnicodeDecodeStatus::Decoded { text: "A".into() },
                            visual_bbox: ink, scope: main.clone(), render_mode: babeldoc_ir::SourceRenderMode::Fill,
                            visibility: Default::default(),
                        });
                    let source = vec![AddDebugInformationParagraphContent::StyledSourceText {
                        value: AddDebugInformationStyledSourceText::new(false, ink, id, vec![character]),
                    }];
                    if case == "restored" {
                        rows[1] = letters(20);
                        rows[1].is_non_retryable = true;
                        rows[1].fallback_source_content = source;
                    } else {
                        page.paragraphs_mut()[1].set_content(adi_content_to_ts_content(&source));
                    }
                }
                "three rows" => {
                    page.paragraphs_mut().push(row(3, 1, BoundingBox { y: 36., y2: 46., ..lower }, main.clone(), false));
                    rows[1].units.push(formula);
                    rows.push(letters(7));
                }
                _ => {}
            }
            let plans = page_plans(&page, crop, 0, &HashMap::new());
            stage.render_page(&mut page, &mut rows, &FontTable::default(), GraphicStateId(0), &plans).unwrap();
            assert_eq!(*page.paragraphs()[0].optimal_scale(), Some(expected), "{case}");
            assert!(matches!(page.paragraphs()[0].typesetting_outcome(), ParagraphTypesettingOutcome::Fitted { .. }), "{case}");
            for (index, paragraph) in page.paragraphs().iter().enumerate().skip(1) {
                let scale = if case == "three rows" && index == 1 { 0.95 } else { 1. };
                assert_eq!(*paragraph.optimal_scale(), Some(scale), "{case} {index}");
            }
            if case == "restored" {
                assert!(matches!(page.paragraphs()[1].typesetting_outcome(), ParagraphTypesettingOutcome::ExhaustedNoFit { .. }));
                assert_eq!(page.paragraphs()[1].content().len(), 1);
            }
            if matches!(case, "restored power" | "restored gap") {
                assert_eq!(*page.paragraphs()[1].typesetting_outcome(), ParagraphTypesettingOutcome::MissingStyleSkipped);
                assert!(matches!(page.paragraphs()[1].content().as_slice(), [TypesettingParagraphContent::Formula { .. }]));
            }
            if case == "superscript" {
                let TypesettingParagraphContent::RenderedCharacter { value: top } = &page.paragraphs()[0].content()[2] else { panic!() };
                let TypesettingParagraphContent::RenderedCharacter { value: power } = &page.paragraphs()[1].content()[2] else { panic!() };
                assert!(top.bounding_box().x < power.bounding_box().x2 && top.bounding_box().x2 > power.bounding_box().x);
                assert!(top.bounding_box().y > power.bounding_box().y2);
            }
            if case == "collision" {
                let TypesettingParagraphContent::RenderedCharacter { value: base } = &page.paragraphs()[0].content()[2] else { panic!() };
                let TypesettingParagraphContent::RenderedCharacter { value: digit } = &page.paragraphs()[0].content()[3] else { panic!() };
                assert!(digit.bounding_box().y > 55.);
                assert!((base.bounding_box().y - digit.bounding_box().y - 2.5 * expected).abs() < 1e-8);
                assert!((digit.bounding_box().x - base.bounding_box().x - 3.5 * expected).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn short_algorithm_row_uses_clear_shared_width_before_wrapping_down() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
            ParagraphLayoutRole, ParagraphOcrState, TranslationPath, TypesettingLayoutRegion};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()], ..Default::default() };
        let stage = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let mut unit = TypesettingUnit::from_unicode("中".into(), face, 12., LocalStyle {
            font_key: Some("Test".into()), font_size: Some(12.), graphic_state: GraphicStateId(0),
        }, RenderScope::PageMainStream, false);
        let w = unit.width().unwrap();
        let mut styles = StylePool::new();
        let style = styles.push(CharacterStyle { font_key: None, font_size: Some(12.), graphic_state: GraphicStateId(0) });
        let crop = BoundingBox { x: 0., y: 0., x2: 400., y2: 200. };
        let area = BoundingBox { x: 20., y: 30., x2: 220., y2: 160. };
        let bounds = BoundingBox { x: 30., y: 57., x2: 30. + 3.4 * w, y2: 69. };
        let peer = BoundingBox { x: 30.2, y: 125., x2: 30. + 7. * w, y2: 137. };
        let row = |id, layout_id, rect, scope| TypesettingParagraph::new(vec![], ParagraphId(id),
            ParagraphOrigin::DocumentText { debug_id: DebugId("step".into()), layout_id: LayoutId(layout_id),
                layout_role: ParagraphLayoutRole::OtherText { label: crate::shared::layout_helper::ALGORITHM_ROW.into() },
                raw_layout_label: "plain text".into() }, Some(rect), Some(rect), Some(style), vec![], scope,
            Some("中".repeat(4)), None, false, false, None, ParagraphOcrState::VisibleVector, None,
            ParagraphTranslationOutcome::Translated { path: TranslationPath::Ordinary, formulas: FormulaReport::empty() },
            ParagraphTypesettingOutcome::PassthroughPreserved);
        let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop, PageOcrSignals::default(),
            vec![], vec![], styles, FormulaPool::default(),
            vec![TypesettingLayoutRegion::new(LayoutId(1), area, "plain text".into())], vec![], vec![],
            vec![row(1, 1, bounds, RenderScope::PageMainStream), row(2, 1, peer, RenderScope::PageMainStream)],
            vec![], vec![], vec![]);
        let plan = page_plans(&page, crop, 0, &HashMap::new())[0];
        let mut prepared = PreparedParagraphUnits { units: vec![unit; 4], ..Default::default() };
        assert_eq!(stage.measure_paragraph(&mut page, 0, &mut prepared, plan).unwrap(), (1., true));
        assert_eq!(*page.paragraphs()[0].bounding_box(), Some(bounds));
        page.paragraphs_mut()[0].set_optimal_scale(Some(1.));
        stage.render_paragraph(&mut page, 0, &mut prepared, GraphicStateId(0), plan).unwrap();
        let result = &page.paragraphs()[0];
        assert_eq!(result.content().len(), 4);
        assert_eq!(result.bounding_box().unwrap().y, bounds.y);
        for part in result.content() {
            let TypesettingParagraphContent::RenderedCharacter { value } = part else { panic!() };
            assert_eq!(value.bounding_box().y2, bounds.y2);
            assert!(value.bounding_box().x2 <= peer.x2);
        }
        let ruled = ParagraphPlan { column_right: Some(bounds.x2), ruled_step: true, ..plan };
        assert!(stage.wider_step_line(&page, 0, bounds, ruled).is_none());
        let obstacle = BoundingBox { x: bounds.x2 + 3., x2: area.x2, ..bounds };
        page.paragraphs_mut().push(row(3, 2, obstacle, RenderScope::PageMainStream));
        assert!(stage.wider_step_line(&page, 0, bounds, plan).is_none());
        page.paragraphs_mut().pop();
        page.paragraphs_mut()[1] = row(2, 1, BoundingBox { x: peer.x + 20., ..peer }, RenderScope::PageMainStream);
        assert!(stage.wider_step_line(&page, 0, bounds, plan).is_none());
        page.paragraphs_mut()[1] = row(2, 2, peer, RenderScope::PageMainStream);
        assert!(stage.wider_step_line(&page, 0, bounds, plan).is_none());
        page.paragraphs_mut()[1] = row(2, 1, peer, RenderScope::FormXobject { xobj_id: babeldoc_ir::XobjId(1) });
        assert!(stage.wider_step_line(&page, 0, bounds, plan).is_none());
    }

    #[test]
    fn ruled_algorithm_step_wraps_inside_its_own_column() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{CtmId, CurveKind, DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId,
            PageOcrSignals, ParagraphLayoutRole, ParagraphOcrState, TranslationPath, TypesettingLayoutRegion};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()], ..Default::default() };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        // A two-line parameter description, after reserving the gap above Output.
        let crop = BoundingBox { x: 0., y: 0., x2: 595.276, y2: 841.89 };
        let bounds = BoundingBox { x: 110.149, y: 401.446, x2: 470.50358, y2: 423.498 };
        let area = BoundingBox { x: 103., y: 217., x2: 474., y2: 438. };
        let layouts = vec![TypesettingLayoutRegion::new(LayoutId(3), area, "plain text".into())];
        let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop, PageOcrSignals::default(),
            vec![], vec![], StylePool::default(), FormulaPool::default(), layouts, vec![], vec![], vec![],
            vec![], vec![], vec![]);
        for (i, (y, x2)) in [(400.946, 268.685), (437.628, 470.681), (217.758, 470.681)].into_iter().enumerate() {
            let rule = BoundingBox { x: 100.071, y, x2, y2: y };
            page.curves_mut().push(TypesettingCurve::new(rule, GraphicStateId(0), None, RenderScope::PageMainStream,
                RenderOrder::Original { order: i as i64, sub: 0 }, CtmId(i), None,
                CurveKind::Path { fill_background: false, stroke_path: true, evenodd: false, primitive_rect: None,
                    segments: vec![], render_in_normal_mode: true }));
        }
        let text = "中文".repeat(45);
        let units = text.chars().map(|c| TypesettingUnit::from_unicode(c.to_string(), face.clone(), 10.,
            LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) },
            RenderScope::PageMainStream, false)).collect();
        for index in 0..5 {
            let layout_role = if index == 2 { ParagraphLayoutRole::LlmBody } else {
                ParagraphLayoutRole::OtherText { label: crate::shared::layout_helper::ALGORITHM_ROW.into() }
            };
            let scope = if index == 3 { RenderScope::FormXobject { xobj_id: babeldoc_ir::XobjId(1) } }
                else { RenderScope::PageMainStream };
            let layout_id = if index == 4 { LayoutId(4) } else { LayoutId(3) };
            page.paragraphs_mut().push(TypesettingParagraph::new(vec![], ParagraphId(index as u32 + 1),
                ParagraphOrigin::DocumentText { debug_id: DebugId("step".into()), layout_id,
                    layout_role, raw_layout_label: "plain text".into() }, Some(bounds), Some(bounds),
                None, vec![], scope, Some(text.clone()), None, false, false, None,
                ParagraphOcrState::VisibleVector, None, ParagraphTranslationOutcome::Translated {
                    path: TranslationPath::Ordinary, formulas: FormulaReport::empty() },
                ParagraphTypesettingOutcome::PassthroughPreserved));
        }
        let plans = page_plans(&page, crop, 0, &HashMap::new());
        let mut prepared = PreparedParagraphUnits { units, ..Default::default() };
        let (scale, fitted) = typesetter.measure_paragraph(&mut page, 0, &mut prepared, plans[0]).unwrap();
        assert!(fitted, "step scale {scale}, fitted {fitted}");
        page.paragraphs_mut()[0].set_optimal_scale(Some(scale));
        typesetter.render_paragraph(&mut page, 0, &mut prepared, GraphicStateId(0), plans[0]).unwrap();
        let step = &page.paragraphs()[0];
        assert_eq!(step.content().len(), 90);
        for item in step.content() {
            let TypesettingParagraphContent::RenderedCharacter { value } = item else { panic!() };
            assert!(value.bounding_box().x2 <= 470.681 && value.bounding_box().y >= bounds.y, "{:?}", value.bounding_box());
        }
        assert!(scale >= 0.95, "step scale {scale}");
        assert_eq!(plans[0].column_right, Some(470.681));
        assert_eq!(plans[1].column_right, Some(470.681));
        assert!(plans[1].alignment == Alignment::Left);
        assert_eq!(plans[2].column_right, Some(474.));
        assert_eq!(plans[3].column_right, None, "rules in another rendering scope");
        assert_eq!(plans[4].column_right, None, "unrelated layout");
        page.curves_mut()[2].bounding_box_mut().x2 += 3.;
        assert_eq!(page_plans(&page, crop, 0, &HashMap::new())[0].column_right, None, "unequal rules");
        page.curves_mut().pop();
        assert_eq!(page_plans(&page, crop, 0, &HashMap::new())[0].column_right, None);
    }

    #[test]
    fn caption_retries_below_an_overlapping_image_only_when_ink_fits() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{FormPayload, LayoutId, PageNumber, PageObjectId, PageOcrSignals, PdfMatrix,
            TypesettingLayoutRegion};

        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()], script: vec![], fallback: vec![] };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let style = LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) };
        let mut letter = TypesettingUnit::from_unicode("中".into(), face, 10., style, RenderScope::PageMainStream, false);
        let width = letter.width().unwrap();
        let area = BoundingBox { x: 10., y: 40., x2: 10. + 4.25 * width, y2: 100. };
        let crop = BoundingBox { x: 0., y2: 140., ..area };
        let image = BoundingBox { y: 94., y2: 130., ..area };
        let side = BoundingBox { x: area.x + 2. * width, ..image };
        let inner = BoundingBox { y2: 99., ..image };
        let crowded = BoundingBox { y: area.y + 4., ..image };
        let formula = TypesettingLayoutRegion::new(LayoutId(1), BoundingBox { y2: 89., ..area }, "isolate_formula".into());
        for (graphic, count, layouts, expected_top) in [
            (image, 12, vec![], Some(92.)),
            (side, 1, vec![], Some(100.)),
            (inner, 1, vec![], None),
            (crowded, 1, vec![], None),
            (image, 1, vec![formula], None),
        ] {
            let form = TypesettingFormInstance::new(graphic, GraphicStateId(0), None, None,
                PdfMatrix { a: 1., b: 0., c: 0., d: 1., e: 0., f: 0. },
                FormPayload::XobjRef { name: "Image".into(), target_xobj_id: None },
                RenderScope::PageMainStream, RenderOrder::Original { order: 1, sub: 0 }, None);
            let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop, PageOcrSignals::default(),
                vec![], vec![], StylePool::default(), FormulaPool::default(), layouts, vec![], vec![], vec![],
                vec![], vec![], vec![form]);
            let plan = ParagraphPlan { role: Some(Role::Caption), ..Default::default() };
            let mut units = vec![letter.clone(); count];
            let mut initial = 1.;
            for apply in [false, true] {
                let mut expanded = false;
                let (scale, glyphs, fit) = typesetter.optimal_on_box(&mut page, 0, Some(area), false, false,
                    &mut units, initial, true, apply, &mut expanded, &mut false, plan).unwrap();
                assert_eq!(fit, expected_top.is_some(), "image={graphic:?}, apply={apply}");
                assert_eq!(scale, if fit { 1. } else { 0.85 });
                assert!(!expanded);
                assert_eq!(glyphs.len(), if fit && apply { count } else { 0 });
                if let Some(first) = glyphs.first() {
                    assert_eq!(Some(first.bounding_box().y2), expected_top);
                    assert!(glyphs.iter().all(|glyph| glyph.bounding_box().y >= area.y));
                }
                initial = scale;
            }
        }
    }

    #[test]
    fn neighboring_list_rows_share_the_gap_between_short_source_boxes() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
            ParagraphLayoutRole, ParagraphOcrState, TranslationPath};

        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()], script: vec![], fallback: vec![] };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let crop = BoundingBox { x: 0., y: 0., x2: 180., y2: 120. };
        for (spacing, height, full_size) in [(11., 8.8, true), (7., 6.8, false)] {
            let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop, PageOcrSignals::default(),
                vec![], vec![], StylePool::default(), FormulaPool::default(), vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let style = page.styles_mut().push(CharacterStyle { graphic_state: GraphicStateId(0),
                font_key: Some("Test".into()), font_size: Some(10.) });
            for number in 0..3 {
                let top = 95. - spacing * f64::from(number);
                let bounds = BoundingBox { x: 20., y: top - height, x2: 100., y2: top };
                page.paragraphs_mut().push(TypesettingParagraph::new(vec![], ParagraphId(number),
                    ParagraphOrigin::DocumentText { debug_id: DebugId(number.to_string()), layout_id: LayoutId(3),
                        layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: "list_item".into() },
                    Some(bounds), Some(bounds), Some(style), vec![], RenderScope::PageMainStream, Some("中文".into()),
                    None, false, false, None, ParagraphOcrState::VisibleVector, None,
                    ParagraphTranslationOutcome::Translated { path: TranslationPath::Ordinary, formulas: FormulaReport::empty() },
                    ParagraphTypesettingOutcome::PassthroughPreserved));
            }
            let units = "中文".chars().map(|letter| TypesettingUnit::from_unicode(letter.to_string(), face.clone(), 10.,
                LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) },
                RenderScope::PageMainStream, false)).collect();
            let plan = page_plans(&page, crop, 0, &HashMap::new())[1];
            let mut prepared = PreparedParagraphUnits { units, ..Default::default() };
            let (scale, fitted) = typesetter.measure_paragraph(&mut page, 1, &mut prepared, plan).unwrap();
            assert!(fitted);
            assert_eq!(scale == 1., full_size, "spacing {spacing}, scale {scale}");
            for (row, fitted_scale) in page.paragraphs_mut().iter_mut().zip([1., 0.95, 1.]) {
                row.set_optimal_scale(Some(fitted_scale));
            }
            align_list_sizes(&mut page);
            assert!(page.paragraphs().iter().all(|row| *row.optimal_scale() == Some(0.95)));
            for (index, size) in [7.6, 7., 7.2].into_iter().enumerate() {
                let style = page.styles_mut().push(CharacterStyle { graphic_state: GraphicStateId(0),
                    font_key: Some("Test".into()), font_size: Some(size) });
                let row = &page.paragraphs()[index];
                let scanned = TypesettingParagraph::new(vec![], *row.id(), row.origin().clone(),
                    *row.bounding_box(), *row.source_bounding_box(), Some(style), vec![], RenderScope::PageMainStream,
                    Some("中文".into()), Some(0.90), false, false, None, ParagraphOcrState::BackgroundOcr, None,
                    row.translation_outcome().clone(), ParagraphTypesettingOutcome::PassthroughPreserved);
                page.paragraphs_mut()[index] = scanned;
            }
            align_list_sizes(&mut page);
            for row in page.paragraphs() {
                let size = page.styles().get(row.style().unwrap()).font_size.unwrap();
                assert!((size * row.optimal_scale().unwrap() - 6.3).abs() < 0.01);
            }
        }
    }

    #[test]
    fn out_of_order_drafts_keep_repeated_paragraph_ids_on_their_own_pages_and_preserve_references() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
            ParagraphLayoutRole, ParagraphOcrState, PassthroughReason, StylesAndFormulasIrPage,
            StylesAndFormulasParagraph, TranslationParagraphContent, TranslationPath, TranslationStyledUnicodeText};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face], script: vec![], fallback: vec![] };
        let mapper = Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap());
        let stage = || Typesetting::new("zh", mapper.clone(), false, HashMap::new());
        let mut styles = StylePool::new();
        let style = styles.push(CharacterStyle { graphic_state: GraphicStateId(0),
            font_key: Some("Test".into()), font_size: Some(10.) });
        let crop = BoundingBox { x: 0., y: 0., x2: 120., y2: 90. };
        let reference = BoundingBox { x: 10., y: 20., x2: 110., y2: 50. };
        let make = |id, label: &str, bounds| StylesAndFormulasParagraph::new(vec![], ParagraphId(id),
            ParagraphOrigin::DocumentText { debug_id: DebugId(id.to_string()), layout_id: LayoutId(0),
                layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: label.into() },
            Some(bounds), Some(style), vec![], RenderScope::PageMainStream, None, false, false, None,
            ParagraphOcrState::VisibleVector, None, None);
        let body = make(9, "plain text", BoundingBox { x: 10., y: 51., x2: 110., y2: 80. });
        let entry = make(10, "reference_entry:1:0", reference);
        let page = |n| StylesAndFormulasIrPage::new(PageNumber(n), PageObjectId(n + 1), crop,
            PageOcrSignals::default(), vec![], vec![], styles.clone(), FormulaPool::default(), vec![], vec![], vec![],
            vec![body.clone(), entry.clone()], vec![], vec![], vec![]);
        let source = StylesAndFormulasIrDocument::new(vec![page(0), page(1)], vec![PageObjectId(1), PageObjectId(2)], Default::default(),
            Default::default(), Default::default(), Default::default(), Default::default());
        let translated = |length| body.clone().into_translation(vec![TranslationParagraphContent::TranslatedText {
            value: TranslationStyledUnicodeText::new(None, Some(style), "中文".repeat(length)),
        }], vec![], ParagraphTranslationOutcome::Translated { path: TranslationPath::Ordinary,
            formulas: FormulaReport::empty() });
        let worker = stage();
        let mut drafts = worker.draft_context(&source);
        assert!(worker.draft_paragraph(&mut drafts, 1, 0, translated(1)).unwrap());
        assert!(worker.draft_paragraph(&mut drafts, 0, 0, translated(40)).unwrap());
        assert_eq!(drafts.prepared.len(), 2);
        let (scale, fitted) = drafts.prepared[&(PageNumber(0), ParagraphId(9))].1.trial.unwrap();
        assert!(fitted && scale < 1., "trial fitted={fitted} scale={scale}");
        let mut doc = crate::translation::ordinary::skip_translation_to_translation(source);
        for (page, length) in doc.pages_mut().iter_mut().zip([40, 1]) {
            page.set_paragraphs(vec![translated(length), entry.clone().into_translation(vec![], vec![],
                ParagraphTranslationOutcome::Passthrough { reason: PassthroughReason::ProtectedSource,
                    formulas: FormulaReport::empty() })]);
        }
        let mut ctx = StageContext::new(&crate::NoopCancellation, &crate::NoopProgress);
        let serial = stage().process_from_translation(doc.clone(), &mut ctx).unwrap();
        let result = worker.with_drafts(drafts).process_from_translation(doc, &mut ctx).unwrap();
        assert_eq!(serial, result);
        let paragraphs = result.pages()[0].paragraphs();
        assert_eq!(paragraphs[0].content().len(), 80);
        assert_eq!(result.pages()[1].paragraphs()[0].content().len(), 2);
        assert!(!is_reference(&paragraphs[1]));
        assert_eq!(*paragraphs[1].bounding_box(), Some(reference));
        assert_eq!(*paragraphs[1].typesetting_outcome(), ParagraphTypesettingOutcome::PassthroughPreserved);
    }

    #[test]
    fn preserved_references_bound_column_flow_and_keep_their_source_slots() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId,
            PageOcrSignals, ParagraphLayoutRole, ParagraphOcrState, PassthroughReason, TranslationPath};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()],
            script: vec![], fallback: vec![] };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let crop = BoundingBox { x: 0., y: 0., x2: 260., y2: 150. };
        for (length, second_top, fixed_top, expected_scale) in [
            (2, 120., 109., 0.95), (120, 120., 109., 0.85),
            (2, 60., 50., 1.), (60, 60., 50., 1.),
        ] {
            let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop,
                PageOcrSignals::default(), vec![], vec![], StylePool::default(), FormulaPool::default(),
                vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let mut prepared = Vec::new();
            for (left, top, bottom, count) in [(10., 130., second_top, 2), (10., second_top, fixed_top, length),
                (10., fixed_top, fixed_top - 20., 0), (10., fixed_top - 20., fixed_top - 30., 2),
                (10., fixed_top - 30., fixed_top - 49., 0), (150., 130., 110., 2)] {
                let id = prepared.len() as u32;
                let label = format!("reference_entry:{}:0", id + 1);
                let bounds = BoundingBox { x: left, y: bottom, x2: left + 90., y2: top };
                let outcome = if count == 0 {
                    ParagraphTranslationOutcome::Passthrough {
                        reason: PassthroughReason::ProtectedSource, formulas: FormulaReport::empty() }
                } else {
                    ParagraphTranslationOutcome::Translated { path: TranslationPath::Ordinary, formulas: FormulaReport::empty() }
                };
                page.paragraphs_mut().push(TypesettingParagraph::new(vec![], ParagraphId(id),
                    ParagraphOrigin::DocumentText { debug_id: DebugId(label.clone()), layout_id: LayoutId(id),
                        layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: label }, Some(bounds), Some(bounds),
                    None, vec![], RenderScope::PageMainStream, None, None, false, false, None,
                    ParagraphOcrState::VisibleVector, None, outcome, ParagraphTypesettingOutcome::PassthroughPreserved));
                let units = (0..count).map(|_| TypesettingUnit::from_unicode("中".into(), face.clone(), 10.,
                    LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) },
                    RenderScope::PageMainStream, false)).collect();
                prepared.push(PreparedParagraphUnits { units, ..Default::default() });
            }
            let scale = typesetter.render_references(&mut page, &mut prepared, Some(10.), 1., false).unwrap();
            assert_eq!(scale, expected_scale);
            typesetter.render_references(&mut page, &mut prepared, Some(10.), scale, true).unwrap();
            let rows = page.paragraphs();
            for pair in rows[..5].windows(2) {
                assert!(pair[0].bounding_box().unwrap().y >= pair[1].bounding_box().unwrap().y2);
            }
            for index in [2, 4] {
                assert_eq!(rows[index].bounding_box(), rows[index].source_bounding_box());
                assert_eq!(*rows[index].typesetting_outcome(), ParagraphTypesettingOutcome::PassthroughPreserved);
            }
            for index in [0, 3, 5] {
                assert!(matches!(rows[index].typesetting_outcome(), ParagraphTypesettingOutcome::Fitted { .. }));
            }
            assert_eq!(rows[1].bounding_box().unwrap().x, 10.);
            if length == 120 {
                assert_eq!(*rows[1].typesetting_outcome(), ParagraphTypesettingOutcome::ExhaustedNoFit { fallback_scale: 0.85 });
            } else {
                assert!(matches!(rows[1].typesetting_outcome(), ParagraphTypesettingOutcome::Fitted { .. }));
                assert_eq!(rows[1].content().len(), length);
                if second_top == 60. {
                    assert_eq!(rows[1].bounding_box().unwrap().y2, if length == 60 { 118. } else { second_top });
                }
            }
        }
    }

    #[test]
    fn reference_overflow_keeps_numbers_in_the_destination_column_and_link_brackets_on_one_line() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
            ParagraphLayoutRole, ParagraphOcrState, TranslationPath};
        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()], ..Default::default() };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let style = LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) };
        let text = |s: &str| s.chars().map(|c| TypesettingUnit::from_unicode(c.to_string(), face.clone(), 10.,
            style.clone(), RenderScope::PageMainStream, false)).collect::<Vec<_>>();
        let render = |entries: Vec<(u32, u32, BoundingBox, Vec<TypesettingUnit>)>| {
            let crop = BoundingBox { x: 0., y: 0., x2: 260., y2: 150. };
            let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop,
                PageOcrSignals::default(), vec![], vec![], StylePool::default(), FormulaPool::default(),
                vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            let mut prepared = Vec::new();
            for (entry, fragment, bounds, units) in entries {
                let label = format!("reference_entry:{entry}:{fragment}");
                let id = prepared.len() as u32;
                page.paragraphs_mut().push(TypesettingParagraph::new(vec![], ParagraphId(id),
                    ParagraphOrigin::DocumentText { debug_id: DebugId(label.clone()), layout_id: LayoutId(id),
                        layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: label }, Some(bounds), Some(bounds),
                    None, vec![], RenderScope::PageMainStream, None, None, false, false, None,
                    ParagraphOcrState::VisibleVector, None, ParagraphTranslationOutcome::Translated {
                        path: TranslationPath::Ordinary, formulas: FormulaReport::empty() },
                    ParagraphTypesettingOutcome::PassthroughPreserved));
                prepared.push(PreparedParagraphUnits { units, ..Default::default() });
            }
            typesetter.render_references(&mut page, &mut prepared, Some(10.), 1., true).unwrap();
            page.paragraphs().iter().map(|p| p.content().iter().map(|c| {
                let TypesettingParagraphContent::RenderedCharacter { value } = c else { panic!() };
                *value.bounding_box()
            }).collect::<Vec<_>>()).collect::<Vec<_>>()
        };
        let left = BoundingBox { x: 10., y: 120., x2: 100., y2: 130. };
        let right = BoundingBox { x: 150., y: 110., x2: 240., y2: 130. };
        for (count, marker_x, continuation_x) in [(2, 10., 150.), (30, 150., 168.5)] {
            let rows = render(vec![
                (1, 0, left, text(&format!("[1]{}", "中".repeat(25)))),
                (2, 0, BoundingBox { x: 10., y: 10., x2: 161., y2: 20. }, text(&format!("[2]{}", "中".repeat(count)))),
                (2, 1, right, text("中文")),
            ]);
            assert!(rows[0].iter().all(|b| b.x2 < right.x));
            assert_eq!(rows[1][0].x, marker_x);
            assert_eq!(rows[2][0].x, continuation_x);
            if count == 30 {
                assert_eq!(rows[1][3].x, continuation_x);
                assert!(rows[1].last().unwrap().y > rows[2][0].y2);
            }
        }

        let glyph = |c: char, x: f64, anchor| {
            let b = BoundingBox { x, y: 0., x2: x + 5., y2: 10. };
            LocalCharacter {
                source: LocalCharSource::Source {
                    original_style: StyleId(0), cid: 1, decode: babeldoc_ir::UnicodeDecodeStatus::Decoded { text: c.to_string() },
                    visual_bbox: b, scope: RenderScope::PageMainStream, render_mode: babeldoc_ir::SourceRenderMode::Fill,
                    visibility: babeldoc_ir::SourceVisibilitySignals { ca_zero: false, white_text: false, clipped: false, occluded_by_bg: false },
                },
                link_anchor_id: anchor, horizontal_aspect: None, r#box: b, visual_bbox: Some(b), pdf_style: style.clone(),
                char_unicode: Some(c.to_string()), scale: None, vertical: false, advance: 5., is_debug_overlay: false,
                is_passthrough_unit: false,
            }
        };
        let brackets = |s: &str| TypesettingUnit::from_formula(LocalFormula {
            r#box: BoundingBox { x: 0., y: 0., x2: 5. * s.len() as f64, y2: 10. },
            pdf_character: s.chars().enumerate().map(|(i, c)| glyph(c, 5. * i as f64, None)).collect(),
            pdf_curve: vec![], pdf_form: vec![], x_offset: 0., y_offset: 0., x_advance: 0.,
        }, RenderScope::PageMainStream);
        let link = |c, id| TypesettingUnit::from_character(glyph(c, 0., Some(id)), RenderScope::PageMainStream, false);
        for (prefix, paired, wrap) in [(20, true, false), (38, false, true), (46, false, true), (30, true, true)] {
            let mut units = text(&"中".repeat(prefix));
            units.push(brackets("["));
            units.extend("CrossRef".chars().map(|c| link(c, 1)));
            if paired {
                units.push(brackets("] ["));
                units.extend("PubMed".chars().map(|c| link(c, 2)));
            }
            units.push(brackets("]"));
            let rows = render(vec![(31, 0, left, units)]);
            let row = &rows[0];
            assert_eq!(row.len(), prefix + if paired { 19 } else { 10 });
            assert_eq!(row[prefix].y < row[prefix - 1].y, wrap);
            assert!(row[prefix..].iter().all(|b| b.y == row[prefix].y));
        }
    }

    #[test]
    fn numbered_references_share_marker_and_hanging_body_positions_in_each_column() {
        use super::*;
        use babeldoc_font_core::{FontFamily, PrimaryFontFamily};
        use babeldoc_ir::{DebugId, FormulaReport, LayoutId, PageNumber, PageObjectId, PageOcrSignals,
            ParagraphLayoutRole, ParagraphOcrState, TranslationPath};

        let face = FontFace::load("Test", std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/typography-metrics.ttf")).unwrap();
        let family = FontFamily { normal: vec![face.clone()], base: vec![face.clone()],
            script: vec![], fallback: vec![] };
        let typesetter = Typesetting::new("zh", Arc::new(FontMapper::new(family, PrimaryFontFamily::None).unwrap()),
            false, HashMap::new());
        let crop = BoundingBox { x: 0., y: 0., x2: 150., y2: 250. };
        let mut page = TypesettingIrPage::new(PageNumber(0), PageObjectId(1), crop,
            PageOcrSignals { bg_ge50: false, mask_only_ge50: false }, vec![], vec![],
            StylePool::default(), FormulaPool::default(), vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let text = "中文".repeat(20);
        let mut prepared = Vec::new();
        // Real journals often right-align source numbers so [9] and [10] begin at different x.
        for (ordinal, fragment, marker, left, top) in [(9, 0, "[9] ", 24., 240.), (10, 0, "[10] ", 20., 170.),
            (10, 1, "", 32., 100.)] {
            let label = format!("reference_entry:{ordinal}:{fragment}");
            let bounds = BoundingBox { x: left, y: top - 20., x2: 140., y2: top };
            let content = format!("{marker}{text}");
            let units = content.chars().map(|c| TypesettingUnit::from_unicode(c.to_string(), face.clone(), 10.,
                LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) },
                RenderScope::PageMainStream, false)).collect();
            page.paragraphs_mut().push(TypesettingParagraph::new(vec![], ParagraphId(prepared.len() as u32),
                ParagraphOrigin::DocumentText { debug_id: DebugId(label.clone()), layout_id: LayoutId(0),
                    layout_role: ParagraphLayoutRole::LlmBody, raw_layout_label: label }, Some(bounds), Some(bounds),
                None, vec![], RenderScope::PageMainStream, Some(content), None, false, false, None,
                ParagraphOcrState::VisibleVector, None, ParagraphTranslationOutcome::Translated {
                    path: TranslationPath::Ordinary, formulas: FormulaReport::empty() },
                ParagraphTypesettingOutcome::PassthroughPreserved));
            prepared.push(PreparedParagraphUnits { units, fallback_source_content: vec![],
                ..Default::default() });
        }
        // A closing quote followed by a comma must not hang into the next column.
        let mut title: Vec<_> = "中文中文”，".chars().map(|c| TypesettingUnit::from_unicode(
            c.to_string(), face.clone(), 10.,
            LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) },
            RenderScope::PageMainStream, false)).collect();
        let narrow = BoundingBox { x: 0., y: 0., x2: 27., y2: 60. };
        let (mut placed, fit) = typesetter.layout(&mut title, &narrow, None, 1., 1.2,
            LineIndent::Hanging { body_start: 0, width: 5. }, true, Alignment::Left, true, false).unwrap();
        assert!(fit && placed.len() == 6);
        assert!(placed.iter_mut().all(|u| u.box_value().unwrap().x2 <= narrow.x2));
        assert_eq!(placed[3].box_value().unwrap().y, placed[5].box_value().unwrap().y);
        for citation in ["（1998）。", "(2024a).", "[2007],"] {
            let mut entry = format!("{}{}", "文".repeat(8), citation).chars().map(|ch| {
                TypesettingUnit::from_unicode(ch.to_string(), face.clone(), 10.,
                    LocalStyle { font_key: Some("Test".into()), font_size: Some(10.), graphic_state: GraphicStateId(0) },
                    RenderScope::PageMainStream, false)
            }).collect::<Vec<_>>();
            mark_short_spans(&mut entry, true);
            let width = entry[..11].iter_mut().map(|unit| unit.width().unwrap()).sum::<f64>();
            let column = BoundingBox { x2: width, ..narrow };
            for wrap_words in [true, false] {
                let (mut placed, fit) = typesetter.layout(&mut entry, &column, None, 1., 1.2,
                    LineIndent::Hanging { body_start: 0, width: 0. }, wrap_words, Alignment::Left, true, false).unwrap();
                assert!(fit);
                let year_line = placed[8].box_value().unwrap().y;
                assert!(year_line < placed[7].box_value().unwrap().y);
                assert!(placed[8..].iter_mut().all(|unit| unit.box_value().unwrap().y == year_line));
            }
        }
        typesetter.render_references(&mut page, &mut prepared, Some(10.), 1., true).unwrap();
        let mut marker_starts = Vec::new();
        let mut body_starts = Vec::new();
        for paragraph in page.paragraphs() {
            let mut previous_y = None;
            let mut in_label = true;
            let mut lines = 0;
            for content in paragraph.content() {
                let TypesettingParagraphContent::RenderedCharacter { value } = content else { panic!() };
                let TypesettingCharacterPayload::RenderedGlyph { char_unicode, .. } = value.payload() else { panic!() };
                let b = value.bounding_box();
                if char_unicode == "[" { marker_starts.push(b.x); }
                if (in_label || previous_y != Some(b.y)) && (char_unicode == "中" || char_unicode == "文") {
                    body_starts.push(b.x);
                    in_label = false;
                }
                if previous_y != Some(b.y) { lines += 1; }
                previous_y = Some(b.y);
            }
            assert!(lines >= 2, "fixture must wrap");
        }
        assert_eq!(marker_starts, [20., 20.]);
        assert!(body_starts[0] > 20.);
        assert!(body_starts.iter().all(|x| *x == body_starts[0]), "{body_starts:?}");
    }

    #[test]
    fn only_comparable_successful_body_prose_is_clamped_to_the_document_mode() {
        assert!(body_scale_is_comparable(
            Some(Role::Body),
            true,
            true,
            false,
            None,
            24,
        ));
        assert_eq!(clamp_comparable_body_scale(1.0, 0.85, true), 0.85);
        assert_eq!(clamp_comparable_body_scale(0.8, 0.85, true), 0.8);
    }

    #[test]
    fn failed_short_numeric_passthrough_and_overridden_paragraphs_keep_their_scale() {
        for (role, has_translated_prose, fitted, is_passthrough, explicit_scale, characters) in [
            (Some(Role::Body), true, false, false, None, 24),
            (Some(Role::Body), true, true, false, None, 8),
            (Some(Role::Body), false, true, false, None, 0),
            (Some(Role::Body), true, true, true, None, 24),
            (Some(Role::Body), true, true, false, Some(1.1), 24),
            (Some(Role::Caption), true, true, false, None, 24),
            (None, true, true, false, None, 24),
        ] {
            assert!(!body_scale_is_comparable(
                role,
                has_translated_prose,
                fitted,
                is_passthrough,
                explicit_scale,
                characters,
            ));
            assert_eq!(clamp_comparable_body_scale(1.0, 0.85, false), 1.0);
        }
    }

}

// A translated variable or acronym may precede a separately replayed index.
// Keep the pair on one line without enlarging the protected translation span.
fn mark_subscript_base(units: &mut [TypesettingUnit], f: &babeldoc_ir::Formula) {
    if f.protection_reasons != [babeldoc_ir::FormulaProtectionReason::CornerMark]
        || f.y_offset >= 0. || f.continues_previous || !f.curves.is_empty() || !f.forms.is_empty()
    {
        return;
    }
    let Some(index) = f.expression.as_deref() else { return };
    if !index.starts_with(|c: char| c.is_ascii_digit()) || !index.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return;
    }
    let Some((script, preceding)) = units.split_last() else { return };
    let Some(size) = preceding.last().and_then(|u| u.font_size) else { return };
    let Some(formula) = &script.formula else { return };
    let mut glyphs = formula.pdf_character.iter().filter(|ch| !ch.is_synthetic_space()).peekable();
    if glyphs.peek().is_none() || !glyphs.all(|ch| ch.pdf_style.font_size.is_some_and(|s| s < size)) {
        return;
    }
    // Inspect the whole identifier so a suffix of a word never becomes a base.
    let is_identifier = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let len = preceding.iter().rev().take_while(|u| u.try_get_unicode()
        .is_some_and(|s| s.ends_with(is_identifier))).count();
    let start = preceding.len() - len;
    if len == 0 || !preceding[start..].iter().all(|u| u.link_anchor_id.is_none()
        && u.unicode.as_deref().is_some_and(|s| s.len() == 1 && s.starts_with(|c: char|
            c.is_ascii_uppercase() || (len == 1 && c.is_ascii_lowercase())))) {
        return;
    }
    let end = units.len();
    for unit in &mut units[start..] { unit.keep_together_end = Some(end); }
}

fn mark_body_tail(units: &mut [TypesettingUnit]) {
    let Some(end) = units.iter().rposition(|u| !u.calc_is_hung_punctuation() && !u.calc_is_space())
        .map(|i| i + 1) else { return; };
    let tail = units[..end].iter().rev().take(4).take_while(|u| {
        u.keep_together_end.is_none() && u.calc_is_cjk_char()
            && u.unicode.as_deref().is_some_and(|s| s.starts_with(char::is_alphabetic))
    }).count();
    if tail < 2 || end == tail || units[end - tail - 1].calc_is_cannot_appear_in_line_end_punctuation() {
        return;
    }
    for unit in &mut units[end - tail..end] { unit.keep_together_end = Some(end); }
}

fn unit_text_offsets(units: &[TypesettingUnit]) -> (String, Vec<usize>) {
    let mut text = String::new();
    let mut offsets = Vec::with_capacity(units.len() + 1);
    for unit in units.iter() {
        offsets.push(text.len());
        if let Some(value) = unit.try_get_unicode().filter(|s| !s.is_empty()) {
            text.push_str(value);
        } else if let Some(formula) = &unit.formula {
            // A panel number may already be a protected source formula. It stays a
            // single unit. An accepted span must start and end on unit boundaries.
            for ch in &formula.pdf_character {
                text.push_str(ch.char_unicode.as_deref().filter(|s| !s.is_empty()).unwrap_or("\0"));
            }
            if formula.pdf_character.is_empty() { text.push('\0'); }
        } else {
            text.push('\0');
        }
    }
    offsets.push(text.len());
    (text, offsets)
}

fn abbreviation_spans(units: &[TypesettingUnit]) -> Vec<(String, std::ops::Range<usize>)> {
    let (text, offsets) = unit_text_offsets(units);
    abbreviations(&text).filter_map(|found| {
        let word = found.word;
        let start = offsets.binary_search(&word.start()).ok()?;
        let end = offsets.binary_search(&word.end()).ok()?;
        let span = &units[start..end];
        if span.iter().any(|unit| unit.formula.is_some() || unit.link_anchor_id.is_some()) {
            return None;
        }
        Some((word.as_str().to_owned(), start..end))
    }).collect()
}

fn preserve_abbreviation_fonts(source: &[TypesettingUnit], translated: &mut [TypesettingUnit]) {
    let mut originals = abbreviation_spans(source);
    for (word, position) in abbreviation_spans(translated) {
        let Some(index) = originals.iter().position(|(original, _)| *original == word) else { continue };
        let (_, original) = originals.remove(index);
        if original.len() == position.len() && translated[position.clone()].iter().all(|unit| unit.unicode.is_some()) {
            translated[position].clone_from_slice(&source[original]);
        }
    }
}

fn mark_short_spans(units: &mut [TypesettingUnit], bibliography: bool) {
    use std::sync::LazyLock;
    static QUANTITY: LazyLock<Regex> = LazyLock::new(|| {
        let prefixes = "[qryzafpnµμumcdhkMGTPEZYRQ]?";
        let unit = format!("(?:{prefixes}(?:Hz|Pa|mol|rad|bit|eV|W|V|A|Ω|J|N|K|g|m|s|F|H|T|C|L)|dBm?|°[CF]|%|‰)");
        let power = "[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]*";
        Regex::new(&format!(
            r"[+−-]?[0-9]+(?:[.,][0-9]+)?(?:[eE][+−-]?[0-9]+)?[\p{{Zs}}\t]*{unit}{power}(?:[/·]{unit}{power})*"
        )).expect("number with a measurement unit")
    });
    static FIGURE_TABLE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"[图圖表][\p{Zs}\t]*[A-Za-z]?[0-9]+(?:\.[0-9]+)*(?:[\p{Zs}\t]*(?:\([A-Za-z]\)|（[A-Za-z]）)|[A-Za-z])?")
            .expect("figure or table number with an optional panel")
    });
    static YEAR: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"[（(\[［]\s*[0-9]{4}[a-z]?\s*[）)\]］][。.,，;；]?").unwrap()
    });
    let (text, offsets) = unit_text_offsets(units);
    let mut mark = |found: regex::Match<'_>| {
        if let (Ok(start), Ok(end)) = (offsets.binary_search(&found.start()), offsets.binary_search(&found.end())) {
            for unit in &mut units[start..end] {
                unit.keep_together_end = Some(end);
            }
        }
    };
    if bibliography {
        for found in YEAR.find_iter(&text) { mark(found); }
        return;
    }
    for found in abbreviations(&text) {
        mark(found.parentheses);
    }
    for found in QUANTITY.find_iter(&text) {
        let identifier = |c: char| c.is_ascii_alphanumeric() || c == '_';
        if text[..found.start()].ends_with(identifier) || text[found.end()..].starts_with(identifier) {
            continue;
        }
        mark(found);
    }
    for found in FIGURE_TABLE.find_iter(&text) {
        if !text[found.end()..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
            mark(found);
        }
    }
}

fn width_before(units: &mut [TypesettingUnit], scale: f64) -> Result<f64, StageError> {
    if units.is_empty() || units[0].can_break_line() {
        return Ok(0.);
    }
    let mut width = 0.;
    for u in units {
        if u.can_break_line() {
            return Ok(width * scale);
        }
        width += u.width()?;
    }
    Ok(width * scale)
}

fn mode(values: &[f64]) -> Result<f64, StageError> {
    if values.is_empty() {
        return Err(StageError::Failed(
            "statistics.mode: no mode for empty data".into(),
        ));
    }
    let mut counts = Vec::<(f64, usize)>::new();
    for v in values {
        if let Some(e) = counts.iter_mut().find(|(x, _)| x == v) {
            e.1 += 1;
        } else {
            counts.push((*v, 1));
        }
    }
    let max = counts.iter().map(|e| e.1).max().unwrap();
    Ok(counts.into_iter().find(|e| e.1 == max).unwrap().0)
}

