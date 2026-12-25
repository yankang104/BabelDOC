//! Resolve a competing body/margin detection only after physical lines are known.
use super::{WorkingParagraph, preserve_source_text, typical_character_height};
use crate::translation::paragraph_helpers::caption_heading;
use babeldoc_ir::{
    BoundingBox, ParagraphFinderCharacterPayload, ParagraphFinderLayoutRegion,
    RenderOrder, SourceRenderMode, UnicodeDecodeStatus,
};
use regex::Regex;
use std::sync::LazyLock;

fn metadata(text: &str) -> bool {
    static NOTICE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?i)^[\s*∗†‡]*(?:copyright\s*[:©]|©|disclaimer\b|publisher['’]s\s+note\b",
            r"|corresponding\s*author\b|correspondence\b|e-?mail\s*address\b",
            r"|(?:https?://(?:dx\.)?doi\.org/|doi\s*[:\s]|10\.\d{4,9}/)",
            r"|(?:received|revised|accepted|published)\s*(?:[:：]|\d)",
            r"|(?:references|bibliography|acknowledg[e]?ments?|funding|author contributions",
            r"|affiliations?|conflicts? of interest|data availability)(?:\s*[:：]|\s*$)",
            r"|(?:keywords?|index terms|abstract)\s*[:：—–-]|\[\s*\d+\s*\])",
        )).expect("constant publication metadata pattern")
    });
    NOTICE.is_match(text) || preserve_source_text(text) || caption_heading(text)
}

fn numbered_heading(text: &str) -> bool {
    static SECTION: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^\s*(?:[0-9]{1,3}(?:\.[0-9]{1,3})*\.?|[IVXLCDM]+\.)\s+(\p{L}[^\r\n]*)$")
            .expect("constant numbered heading pattern")
    });
    SECTION.captures(text.trim()).is_some_and(|m| {
        let name = m[1].trim();
        !name.ends_with(['.', '!', '?', ':', '。', '！', '？', '：']) && !metadata(name)
    })
}

// This margin applies only to a unique, coincident body/abandon pair.
const MIN_SCORE_LEAD: f64 = 0.15;

fn coincident_body<'a>(
    owner: &ParagraphFinderLayoutRegion,
    layouts: &'a [ParagraphFinderLayoutRegion],
) -> Option<&'a ParagraphFinderLayoutRegion> {
    let excluded = owner.detection().as_ref()?;
    let [x, y, x2, y2] = excluded.xyxy;
    if !excluded.xyxy.iter().all(|v| v.is_finite()) || x >= x2 || y >= y2 {
        return None;
    }
    let mut matches = layouts.iter().filter(|region| {
        region.class_name() == "plain text" && region.bounding_box() == owner.bounding_box()
            && region.detection().is_some_and(|candidate| candidate.xyxy == excluded.xyxy)
    });
    let body = matches.next()?;
    let score = body.detection().as_ref()?.confidence;
    // Relative score is a corroborating signal. It cannot override the
    // paragraph evidence, and nearly tied classes remain protected.
    ((0.0..=1.0).contains(&score) && (0.0..=1.0).contains(&excluded.confidence)
        && score >= excluded.confidence + MIN_SCORE_LEAD && matches.next().is_none()).then_some(body)
}

fn contains_center(region: &BoundingBox, glyph: &BoundingBox) -> bool {
    let x = (glyph.x + glyph.x2) * 0.5;
    let y = (glyph.y + glyph.y2) * 0.5;
    region.x < x && x < region.x2 && region.y < y && y < region.y2
}

fn body_evidence(
    heading: &WorkingParagraph,
    paragraph: &WorkingParagraph,
    body: &ParagraphFinderLayoutRegion,
    layouts: &[ParagraphFinderLayoutRegion],
) -> bool {
    if paragraph.vertical || heading.vertical || paragraph.scope != heading.scope
        || !matches!(heading.raw_layout_label.as_str(), "title" | "paragraph_title" | "title_hybrid")
        || heading.lines.len() != 1 || paragraph.lines.len() < 2
        || !heading.unicode.as_deref().is_some_and(numbered_heading)
    {
        return false;
    }
    let (Some(title), Some(bounds), Some(title_size), Some(size)) = (
        heading.bounding_box, paragraph.bounding_box,
        typical_character_height(heading), typical_character_height(paragraph),
    ) else { return false; };
    let Some(text) = paragraph.unicode.as_deref() else { return false; };
    let width = bounds.x2 - bounds.x;
    if metadata(text) || text.split_whitespace().filter(|word| word.chars().filter(|c| c.is_alphabetic()).count() >= 2).take(12).count() < 12
        || !text.trim_start().starts_with(char::is_uppercase)
        || !(0.85..=1.35).contains(&(title_size / size))
        || !(0.0..=1.8 * size).contains(&(title.y - bounds.y2))
        || (title.x - bounds.x).abs() > size || title.x2 > bounds.x2
        || width < 15.0 * size
        || paragraph.lines.iter().any(|line| (line.bounding_box().x - bounds.x).abs() > 2.0 * size)
        || paragraph.lines.windows(2).any(|lines| {
            let (a, b) = (lines[0].bounding_box(), lines[1].bounding_box());
            a.x2 - a.x < 0.75 * width || !(0.75..=1.85).contains(&((a.y2 - b.y2) / size))
        })
    {
        return false;
    }
    let peers = layouts.iter().filter(|other| {
        let b = other.bounding_box();
        *other.id() != paragraph.layout_id && other.id() != body.id()
            && other.class_name() != "fallback_line"
            && b.x < bounds.x2 && b.x2 > bounds.x && b.y < bounds.y2 && b.y2 > bounds.y
    }).collect::<Vec<_>>();
    std::iter::once((false, &heading.lines[0])).chain(paragraph.lines.iter().map(|line| (true, line)))
        .all(|(is_body, line)| line.characters().iter().all(|glyph| {
        match glyph.payload() {
            ParagraphFinderCharacterPayload::SyntheticSpace { .. } => true,
            ParagraphFinderCharacterPayload::SourceGlyph {
                decode: UnicodeDecodeStatus::Decoded { text }, visual_bbox, scope, render_mode, visibility, ..
            } => {
                if *glyph.vertical() || *scope != paragraph.scope || visibility.has_any_hidden()
                    || matches!(render_mode, SourceRenderMode::Invisible | SourceRenderMode::ClipOnly)
                    || !matches!(glyph.render_order(), RenderOrder::Original { .. })
                {
                    return false;
                }
                !is_body || text.trim().is_empty()
                    || (contains_center(body.bounding_box(), visual_bbox)
                        && peers.iter().all(|other| !contains_center(other.bounding_box(), visual_bbox)))
            }
            _ => false,
        }
    }))
}

pub(super) fn restore(paragraphs: &mut [WorkingParagraph], layouts: &[ParagraphFinderLayoutRegion]) {
    if !layouts.iter().any(|l| l.class_name() == "abandon" && l.detection().is_some()) {
        return;
    }
    for index in 1..paragraphs.len() {
        let paragraph = &paragraphs[index];
        if paragraph.raw_layout_label != "abandon" { continue; }
        let Some(owner) = layouts.iter().find(|layout| {
            *layout.id() == paragraph.layout_id && layout.class_name() == "abandon"
        }) else { continue; };
        let Some(body) = coincident_body(owner, layouts) else { continue; };
        if body_evidence(&paragraphs[index - 1], paragraph, body, layouts) {
            // Keep both model boxes and every glyph unchanged. Only this
            // paragraph changes owner; other text in either box is untouched.
            paragraphs[index].layout_id = *body.id();
            paragraphs[index].raw_layout_label.clone_from(body.class_name());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{layout_role_from_label, masthead_tests::row_at};
    use babeldoc_ir::{LayoutDetection, LayoutId, ParagraphLayoutRole, RenderScope};

    const START: &str = "The experiment demonstrates that the measured signal is stable.";
    const END: &str = "We repeat the measurements using a second calibration procedure.";

    fn sample() -> (Vec<WorkingParagraph>, Vec<ParagraphFinderLayoutRegion>) {
        let heading = WorkingParagraph {
            layout_id: LayoutId(5), raw_layout_label: "title".into(), debug_id: "ABCDE".into(),
            direct_chars: vec![], lines: vec![row_at("2.4 Methods", "", 24., 10., 0.5)],
            bounding_box: Some(BoundingBox { x: 10., y: 24., x2: 15.5, y2: 25. }),
            unicode: Some("2.4 Methods".into()), scope: RenderScope::PageMainStream,
            vertical: false, first_line_indent: false, render_order: None,
        };
        let bbox = BoundingBox { x: 10., y: 20., x2: 42., y2: 23. };
        let prose = WorkingParagraph {
            layout_id: LayoutId(7), raw_layout_label: "abandon".into(),
            lines: vec![row_at(START, "stable.", 22., 10., 0.5), row_at(END, "", 20.8, 10., 0.5)],
            bounding_box: Some(bbox), unicode: Some(format!("{START} {END}")), ..heading.clone()
        };
        let region = |id, label: &str, confidence| ParagraphFinderLayoutRegion::new(
            LayoutId(id), bbox, label.into(), Some(LayoutDetection { xyxy: [10.1, 27.3, 41.7, 29.8], confidence }),
        );
        let layouts = vec![region(7, "abandon", 0.30), region(9, "plain text", 0.77),
            ParagraphFinderLayoutRegion::new(LayoutId(10), bbox, "fallback_line".into(), None)];
        (vec![heading, prose], layouts)
    }

    #[test]
    fn chooses_the_existing_body_box_without_touching_glyphs_or_sibling_paragraphs() {
        for reverse in [true, false] {
            let (mut paragraphs, mut layouts) = sample();
            if reverse { layouts.reverse(); }
            let before = paragraphs[1].clone();
            paragraphs.push(before.clone());
            restore(&mut paragraphs, &layouts);
            let body = &paragraphs[1];
            assert_eq!((body.layout_id, body.raw_layout_label.as_str()), (LayoutId(9), "plain text"));
            assert_eq!(layout_role_from_label(&body.raw_layout_label), ParagraphLayoutRole::LlmBody);
            assert_eq!(body.lines, before.lines);
            assert_eq!(body.bounding_box, before.bounding_box);
            assert_eq!(body.unicode, before.unicode);
            assert_eq!(paragraphs[0].layout_id, LayoutId(5));
            assert_eq!(paragraphs[2].layout_id, LayoutId(7));
        }
    }

    #[test]
    fn no_override_for_uncertain_or_competing_detections() {
        for case in ["rounded", "merged", "missing", "close", "tie", "reversed", "invalid", "third", "caption"] {
            let (mut paragraphs, mut layouts) = sample();
            let mut d = layouts[1].detection().unwrap();
            let mut label = "plain text";
            match case {
                "rounded" => d.xyxy[0] += 0.1,
                "close" => d.confidence = 0.31,
                "tie" => d.confidence = 0.30,
                "reversed" => d.confidence = 0.29,
                "invalid" => d.confidence = f64::NAN,
                "missing" => { layouts.remove(0); }
                "third" => layouts[2].set_class_name("isolate_formula".into()),
                "caption" => label = "figure_caption",
                _ => (),
            }
            if case != "missing" {
                layouts[1] = ParagraphFinderLayoutRegion::new(LayoutId(9), *layouts[1].bounding_box(),
                    label.into(), (case != "merged").then_some(d));
            }
            restore(&mut paragraphs, &layouts);
            assert_eq!(paragraphs[1].layout_id, LayoutId(7), "{case}");
        }
    }

    #[test]
    fn requires_a_nearby_section_heading_and_unambiguous_prose() {
        for case in ["column", "distant", "small", "no number", "list", "other scope", "single", "vertical", "hidden", "intervening"] {
            let (mut paragraphs, layouts) = sample();
            match case {
                "column" => paragraphs[0].bounding_box.as_mut().unwrap().x += 38.,
                "distant" => paragraphs[0].bounding_box.as_mut().unwrap().y += 7.,
                "small" => for line in &mut paragraphs[1].lines {
                    for c in line.characters_mut() { c.bounding_box_mut().y2 -= 0.35; }
                },
                "no number" => paragraphs[0].unicode = Some("Journal name".into()),
                "list" => paragraphs[0].raw_layout_label = "list_item".into(),
                "other scope" => paragraphs[0].scope = RenderScope::FormXobject { xobj_id: babeldoc_ir::XobjId(2) },
                "single" => paragraphs[1].lines.truncate(1),
                "vertical" => paragraphs[1].vertical = true,
                "hidden" => if let ParagraphFinderCharacterPayload::SourceGlyph { visibility, .. } =
                    paragraphs[1].lines[0].characters_mut()[0].payload_mut() { visibility.ca_zero = true; },
                "intervening" => {
                    let mut other = paragraphs[0].clone();
                    other.raw_layout_label = "plain text".into();
                    paragraphs.insert(1, other);
                }
                _ => unreachable!(),
            }
            restore(&mut paragraphs, &layouts);
            assert_eq!(paragraphs.last().unwrap().layout_id, LayoutId(7), "{case}");
        }
    }

    #[test]
    fn metadata_and_captions_stay_protected_even_under_a_heading() {
        for prefix in ["Copyright: © 2023 by the authors.", "Disclaimer/Publisher’s Note:", "Publisher's Note:",
            "∗ Corresponding author.", "E-mail address: editor@example.org", "https://doi.org/10.1016/abc",
            "DOI: 10.1234/xyz", "Figure 2.", "Received 10 May 2024", "[1] A. Brown, J. Smith, 2020."] {
            let (mut paragraphs, layouts) = sample();
            paragraphs[1].unicode = Some(format!("{prefix} {START} {END}"));
            restore(&mut paragraphs, &layouts);
            assert_eq!(paragraphs[1].layout_id, LayoutId(7), "{prefix}");
        }
    }

    #[test]
    fn numbered_titles_and_inline_citations_are_independent_of_page_or_paper() {
        for title in ["1. Introduction", "2 Methods", "2.4 Results", "IV. DISCUSSION"] {
            let (mut ps, layouts) = sample();
            ps[0].unicode = Some(title.into());
            ps[1].unicode = Some(format!("The experiment [1] confirms the measured result. {END}"));
            restore(&mut ps, &layouts);
            assert_eq!(ps[1].layout_id, LayoutId(9), "{title}");
            restore(&mut ps, &layouts);
            assert_eq!(ps[1].layout_id, LayoutId(9), "second pass");
        }
    }

    #[test]
    fn a_score_lead_alone_never_overrides_an_ineligible_region() {
        for case in ["gap", "invalid", "invisible", "references", "zero_width", "double_body"] {
            let (mut ps, mut layouts) = sample();
            let mut det = layouts[1].detection().unwrap();
            match case {
                "gap" => det.confidence = 0.44,
                "invalid" => det.confidence = 1.01,
                "invisible" => if let ParagraphFinderCharacterPayload::SourceGlyph { render_mode, .. } =
                    ps[1].lines[0].characters_mut()[1].payload_mut() { *render_mode = SourceRenderMode::Invisible; },
                "references" => ps[0].unicode = Some("5. References".into()),
                "zero_width" => {
                    det.xyxy[2] = det.xyxy[0];
                    let mut d = layouts[0].detection().unwrap();
                    d.xyxy = det.xyxy;
                    layouts[0] = ParagraphFinderLayoutRegion::new(LayoutId(7), *layouts[0].bounding_box(), "abandon".into(), Some(d));
                }
                "double_body" => layouts.push(ParagraphFinderLayoutRegion::new(
                    LayoutId(12), *layouts[1].bounding_box(), "plain text".into(), Some(det))),
                _ => unreachable!(),
            }
            layouts[1] = ParagraphFinderLayoutRegion::new(LayoutId(9), *layouts[1].bounding_box(), "plain text".into(), Some(det));
            restore(&mut ps, &layouts);
            assert_eq!(ps[1].layout_id, LayoutId(7), "{case}");
            assert_eq!(ps[1].raw_layout_label, "abandon", "{case}");
        }
    }
}
