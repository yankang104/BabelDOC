use super::{StageError, TypesettingIrPage, ParagraphOrigin};
use crate::shared::layout_helper::{ALGORITHM_ROW, is_algorithm_row, is_list_item};
use babeldoc_font_core::PrimaryFontFamily;
use serde_json::Value;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Alignment {
    #[default]
    Left,
    Center,
    Right,
    Justify,
}

impl Alignment {
    pub(super) fn starts_at_left(self) -> bool {
        matches!(self, Self::Left | Self::Justify)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Role {
    Title,
    Heading,
    Body,
    Caption,
    Footnote,
}

#[derive(Clone, Copy, Default)]
pub(super) struct RoleStyle {
    /// Explicit multiplier for this paragraph's source font size.
    pub scale: Option<f64>,
    /// Minimum size relative to the page's body text.
    body_ratio: Option<f64>,
    family: Option<PrimaryFontFamily>,
    latin_family: Option<PrimaryFontFamily>,
}

impl RoleStyle {
    pub(super) fn uses_original_latin_font(self) -> bool {
        matches!(self.latin_family.or(self.family), None | Some(PrimaryFontFamily::None))
    }

    fn scale_for(self, font_size: f64, body_size: f64) -> Option<f64> {
        if let Some(scale) = self.scale {
            return Some(scale);
        }
        let ratio = self.body_ratio?;
        if !font_size.is_finite() || font_size <= 0. || !body_size.is_finite() || body_size <= 0. {
            return None;
        }
        Some((ratio * body_size / font_size).clamp(1.0, 1.5))
    }

    pub fn family_for(self, ch: char) -> Option<PrimaryFontFamily> {
        if self.latin_family.is_some() && (ch.is_ascii()
            || matches!(ch as u32, 0x00a0..=0x024f | 0x0300..=0x036f | 0x1e00..=0x1eff)
            || matches!(ch, 'μ' | 'Ω' | '℃' | '℉' | '‰' | '‱' | '−' | '×' | '·' | ' ' | ' '))
        {
            self.latin_family
        } else {
            self.family
        }
    }
}

pub(super) fn styles(value: Option<&Value>) -> Result<HashMap<Role, RoleStyle>, StageError> {
    let mut result = HashMap::new();
    result.insert(
        Role::Title,
        RoleStyle {
            body_ratio: Some(1.5),
            ..RoleStyle::default()
        },
    );
    result.insert(
        Role::Heading,
        RoleStyle {
            body_ratio: Some(1.15),
            ..RoleStyle::default()
        },
    );
    let Some(value) = value.filter(|v| !v.is_null()) else { return Ok(result) };
    let invalid = |message: String| StageError::InvalidConfig(format!("typography: {message}"));
    for (name, value) in value.as_object().ok_or_else(|| invalid("expected an object".into()))? {
        let role = match name.as_str() {
            "title" => Role::Title, "heading" => Role::Heading, "body" => Role::Body,
            "caption" => Role::Caption, "footnote" => Role::Footnote,
            _ => return Err(invalid(format!("unknown role {name}"))),
        };
        let mut style = result.get(&role).copied().unwrap_or_default();
        for (field, v) in value.as_object().ok_or_else(|| invalid(format!("{name} must be an object")))? {
            match field.as_str() {
                "scale" => {
                    style.scale = Some(
                        v.as_f64()
                            .filter(|s| (0.75..=1.5).contains(s))
                            .ok_or_else(|| {
                                invalid(format!("{name}.scale must be between 0.75 and 1.5"))
                            })?,
                    );
                    style.body_ratio = None;
                }
                "family" | "latin_family" => {
                    let label = v.as_str().filter(|s| matches!(*s, "auto" | "serif" | "sans-serif" | "script"))
                        .ok_or_else(|| invalid(format!("{name}.{field} has an unknown family")))?;
                    let family = Some(PrimaryFontFamily::from_option(Some(label)));
                    if field == "family" { style.family = family; } else { style.latin_family = family; }
                }
                _ => return Err(invalid(format!("unknown field {name}.{field}"))),
            }
        }
        result.insert(role, style);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::{Role, styles};

    #[test]
    fn section_headings_default_to_fifteen_percent_larger() {
        let styles = styles(None).unwrap();
        let heading = styles.get(&Role::Heading).copied().unwrap();
        assert_eq!(heading.scale_for(8.0, 8.0), Some(1.15));
    }

    #[test]
    fn paper_titles_default_to_fifty_percent_larger_than_body_text() {
        let styles = styles(None).unwrap();
        let title = styles.get(&Role::Title).copied().unwrap();
        assert_eq!(title.scale_for(8.0, 8.0), Some(1.5));
    }

    #[test]
    fn default_title_does_not_enlarge_a_source_title_that_already_meets_the_body_ratio() {
        let styles = styles(None).unwrap();
        let title = styles.get(&Role::Title).copied().unwrap();
        let source_title_size = 13.4496;
        let body_size = 7.9701;
        let scale = title.scale_for(source_title_size, body_size).unwrap();
        let rendered_title_size = source_title_size * scale;

        assert!(rendered_title_size >= body_size * 1.5);
        assert!(
            rendered_title_size <= source_title_size + f64::EPSILON,
            "the default title scale should preserve an already-large source title"
        );
        assert_eq!(title.scale_for(8.0, 8.0), Some(1.5));
    }

    #[test]
    fn heading_family_override_keeps_the_default_scale() {
        let settings = serde_json::json!({"heading": {"family": "serif"}});
        let styles = styles(Some(&settings)).unwrap();
        assert_eq!(
            styles
                .get(&Role::Heading)
                .copied()
                .and_then(|style| style.scale_for(8.0, 8.0)),
            Some(1.15)
        );
    }

    #[test]
    fn explicit_scale_overrides_the_default_body_ratio() {
        let settings = serde_json::json!({"title": {"scale": 1.2}});
        let styles = styles(Some(&settings)).unwrap();
        let title = styles.get(&Role::Title).copied().unwrap();

        assert_eq!(title.scale_for(13.0, 8.0), Some(1.2));
    }
}

fn body_label(label: &str) -> bool {
    matches!(label, "plain text" | "text" | "content" | "paragraph" | "paragraph_hybrid" | "abstract")
        || label.starts_with("cross_column_body:")
}

fn role(label: &str, first_page: bool, size: f64, body_size: f64) -> Option<Role> {
    match label {
        "doc_title" => Some(Role::Title),
        // Some detectors use `title` for both the paper title and every section heading.
        "title" | "title_hybrid" if first_page && size >= 1.22 * body_size => Some(Role::Title),
        "title" | "title_hybrid" | "paragraph_title" => Some(Role::Heading),
        "figure_caption" | "table_caption" | "caption" | "caption_hybrid"
        | "figure_title" | "chart_title" | "table_title" => Some(Role::Caption),
        "table_footnote" | "footnote" | "footnote_hybrid" => Some(Role::Footnote),
        label if body_label(label) || is_list_item(Some(label)) || label == "fallback_line" => Some(Role::Body),
        _ => None,
    }
}

type Rect = (f64, f64, f64, f64);

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct ParagraphPlan {
    pub byline: bool,
    pub role: Option<Role>,
    pub preferred_scale: Option<f64>,
    pub alignment: Alignment,
    pub column_right: Option<f64>,
    pub ruled_step: bool,
    pub single_line: bool,
}

fn vertical_gap(a: Rect, b: Rect) -> f64 {
    (a.1 - b.3).max(b.1 - a.3).max(0.)
}

fn source_column(source: Rect, body: &[Rect], size: f64, title: bool) -> Option<Rect> {
    let tolerance = size.max(4.);
    let nearby: Vec<_> = body.iter().copied().filter(|b| {
        b.2 - b.0 >= 8. * size && b.3 - b.1 >= 1.7 * size
    }).collect();
    let contained = nearby.iter().copied().filter(|b| {
        source.0 >= b.0 - tolerance && source.2 <= b.2 + tolerance
    }).min_by(|a, b| {
        vertical_gap(source, *a).total_cmp(&vertical_gap(source, *b))
            .then_with(|| (a.2 - a.0).total_cmp(&(b.2 - b.0)))
    });
    if contained.is_some() || !title {
        return contained;
    }
    // A spanning article title can share the outside margins of two columns.
    let distance = nearby.iter().map(|b| vertical_gap(source, *b)).min_by(f64::total_cmp)?;
    let mut columns = nearby.into_iter().filter(|b| {
        vertical_gap(source, *b) <= distance + 2. * size
    });
    let first = columns.next()?;
    let frame = columns.fold(first, |a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)));
    (source.0 >= frame.0 - tolerance && source.2 <= frame.2 + tolerance).then_some(frame)
}

fn source_alignment(source: Rect, physical: &[Rect], column: Option<Rect>, size: f64) -> Alignment {
    let tolerance = (size * 0.5).clamp(2., 6.);
    let points: Vec<_> = physical.iter().filter(|b| {
        let y = (b.1 + b.3) / 2.;
        y >= source.1 && y <= source.3 && b.0 >= source.0 - tolerance && b.2 <= source.2 + size
    }).collect();
    let center = (source.0 + source.2) / 2.;
    let centered_lines = points.iter().all(|b| ((b.0 + b.2) / 2. - center).abs() <= tolerance);
    let right_lines = points.iter().all(|b| (b.2 - source.2).abs() <= tolerance);
    let varied_widths = points.iter().any(|b| (b.2 - b.0) < source.2 - source.0 - 3. * tolerance);
    if points.len() >= 2 && varied_widths {
        if centered_lines { return Alignment::Center; }
        if right_lines { return Alignment::Right; }
    }
    if let Some(column) = column {
        let left = source.0 - column.0;
        let right = column.2 - source.2;
        if left > 2. * tolerance && right > 2. * tolerance && (left - right).abs() <= 2. * tolerance && centered_lines {
            return Alignment::Center;
        }
        if left > 2. * tolerance && right.abs() <= tolerance && right_lines {
            return Alignment::Right;
        }
    }
    Alignment::Left
}

fn rect(b: &babeldoc_ir::BoundingBox) -> Rect { (b.x, b.y, b.x2, b.y2) }

// Pseudocode is split into many paragraphs, all owned by the original layout.
// Only the matching pair of rules establishes a hard right edge for a step.
fn ruled_step_right(page: &TypesettingIrPage, p: &babeldoc_ir::TypesettingParagraph, size: f64) -> Option<f64> {
    let ParagraphOrigin::DocumentText { layout_id, .. } = p.origin() else { return None; };
    let area = page.layouts().iter().find(|l| l.id() == layout_id)?.bounding_box();
    let b = p.bounding_box().as_ref()?;
    let tolerance = (0.5 * size).clamp(2., 6.);
    if b.x < area.x - tolerance || b.x2 > area.x2 + tolerance
        || b.y < area.y - tolerance || b.y2 > area.y2 + tolerance { return None; }
    let paths = page.curves().iter().filter(|c| c.scope() == p.scope())
        .map(|c| (c.bounding_box(), c.kind(), c.scope()));
    let (_, top, bottom) = crate::shared::layout_helper::matching_rules(paths, area, tolerance, tolerance)?;
    Some(top.x2.min(bottom.x2))
}

pub(super) fn page_plans(
    page: &TypesettingIrPage,
    visible_bounds: babeldoc_ir::BoundingBox,
    page_offset: u64,
    styles: &HashMap<Role, RoleStyle>,
) -> Vec<ParagraphPlan> {
    let mut columns = vec![];
    let mut physical = vec![];
    for layout in page.layouts() {
        let label = layout.class_name();
        let list = if body_label(label) { &mut columns } else if label == "fallback_line" { &mut physical } else { continue };
        list.push(rect(layout.bounding_box()));
    }
    let mut sizes = Vec::new();
    let records = page.paragraphs().iter().map(|p| {
        let label = match p.origin() {
            origin if is_algorithm_row(origin) => ALGORITHM_ROW,
            ParagraphOrigin::DocumentText { raw_layout_label, .. } => raw_layout_label.as_str(),
            _ => "",
        };
        let size = p.style().and_then(|id| page.styles().get(id).font_size).filter(|s| s.is_finite() && *s > 0.);
        let byline = matches!(p.translation_outcome(), babeldoc_ir::ParagraphTranslationOutcome::Translated {
            path: babeldoc_ir::TranslationPath::AuthorNames | babeldoc_ir::TranslationPath::PartialAuthorNames, ..
        });
        if !byline && body_label(label) && let Some(s) = size { sizes.push(s); }
        (label, size, p.bounding_box().as_ref().map(rect), *p.vertical(), byline)
    }).collect::<Vec<_>>();
    sizes.sort_by(f64::total_cmp);
    let body_size = sizes.get(sizes.len() / 2).copied().unwrap_or(f64::INFINITY);
    let first_page = page_offset == 0 && page.page_number().0 == 0;
    let crop = rect(&visible_bounds);
    records.into_iter().zip(page.paragraphs()).map(|((label, size, area, vertical, byline), paragraph)| {
        let size = size.unwrap_or(10.);
        if byline {
            return ParagraphPlan {
                byline: true,
                alignment: area.map_or(Alignment::Left, |b| source_alignment(b, &physical,
                    source_column(b, &columns, size, true).or(Some(crop)), size)),
                single_line: area.is_some_and(|b| b.3 - b.1 < 1.6 * size),
                ..Default::default()
            };
        }
        let role = role(label, first_page, size, body_size);
        let preferred_scale = role
            .and_then(|role| styles.get(&role))
            .and_then(|style| style.scale_for(size, body_size));
        let mut plan = ParagraphPlan {
            role,
            preferred_scale,
            alignment: if label == "journal_masthead_title" {
                Alignment::Center
            } else if !vertical && role == Some(Role::Body) && body_label(label) && !is_list_item(Some(label)) {
                Alignment::Justify
            } else {
                Alignment::Left
            },
            single_line: matches!(label, "journal_masthead_label" | "journal_masthead_title"),
            ..Default::default()
        };
        if let Some(area) = area && !vertical {
            if label == ALGORITHM_ROW {
                plan.column_right = ruled_step_right(page, paragraph, size);
                plan.ruled_step = plan.column_right.is_some();
            } else if role.is_some() {
                let column = source_column(area, &columns, size, role == Some(Role::Title));
                plan.column_right = column.map(|b| b.2.max(area.2));
                if matches!(role, Some(Role::Title | Role::Heading | Role::Caption | Role::Footnote)) {
                    plan.alignment = source_alignment(area, &physical, column, size);
                }
            } else {
                let in_footer = matches!(label, "footer" | "page_footer" | "page_footer_hybrid")
                    || (label == "abandon" && area.3 <= crop.1 + 0.10 * (crop.3 - crop.1)
                        && !columns.iter().any(|c| c.0 < area.2 && c.2 > area.0 && c.1 < area.3 && c.3 > area.1));
                if in_footer {
                    plan.alignment = source_alignment(area, &physical, Some(crop), size);
                    if plan.alignment == Alignment::Left {
                        let outside = columns.iter().filter(|c| c.2 - c.0 >= 8. * size && c.3 - c.1 >= 1.7 * size)
                            .map(|c| c.2).max_by(f64::total_cmp);
                        if let Some(right) = outside && right > crop.0 + 0.65 * (crop.2 - crop.0)
                            && source_alignment(area, &physical, Some((crop.0, crop.1, right, crop.3)), size) == Alignment::Right {
                            plan.alignment = Alignment::Right;
                        }
                    }
                }
            }
        }
        plan
    }).collect()
}
