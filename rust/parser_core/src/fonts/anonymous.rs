//! Recover only unencoded, numerically named Type1C glyphs. A PDF character
//! code, a subset name, and the digits of a glyph name carry no such meaning.
use freetype::{Face, Vector, face::LoadFlag};

pub(super) fn numeric_name(name: &str) -> bool {
    name.strip_prefix('.')
        .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
}

// Require a proper cyclic walk of a rectangle. An outline with the same four
// corners in crossing order, or curves with the same bounds, is not a bar.
fn bar(points: &[Vector]) -> Option<[f64; 4]> {
    let [a, b, c, d] = points else { return None };
    let horizontal = a.y == b.y && b.x == c.x && c.y == d.y && d.x == a.x;
    let vertical = a.x == b.x && b.y == c.y && c.x == d.x && d.y == a.y;
    (horizontal || vertical).then_some([
        a.x.min(c.x) as f64,
        a.y.min(c.y) as f64,
        a.x.max(c.x) as f64,
        a.y.max(c.y) as f64,
    ])
}

pub(super) fn is_equal(face: &Face, name: &str) -> bool {
    let Some(gid) = super::face_name_index(face, name).filter(|&gid| gid != 0) else {
        return false;
    };
    if face
        .load_glyph(gid, LoadFlag::NO_SCALE | LoadFlag::NO_BITMAP)
        .is_err()
    {
        return false;
    }
    let slot = face.glyph();
    let raw = &slot.raw().outline;
    // FreeType permits null data pointers for an empty glyph. Only take slices
    // after checking their lengths and backing storage.
    if raw.n_contours != 2
        || raw.n_points != 8
        || raw.points.is_null()
        || raw.tags.is_null()
        || raw.contours.is_null()
    {
        return false;
    }
    let Some(outline) = slot.outline() else {
        return false;
    };
    if outline.contours() != [3, 7] || outline.tags().iter().any(|t| t & 3 != 1) {
        return false;
    }
    let (first, second) = outline.points().split_at(4);
    let (Some(a), Some(b)) = (bar(first), bar(second)) else {
        return false;
    };
    let (low, high) = if a[1] < b[1] { (a, b) } else { (b, a) };
    let em = f64::from(face.raw().units_per_EM);
    let advance = slot.advance().x as f64;
    let width = low[2] - low[0];
    let thickness = low[3] - low[1];
    let gap = high[1] - low[3];
    let axis = (high[3] + low[1]) / 2.;
    // Two matching strokes on the math axis, separated by visible white space.
    // Reject low lines, very short hyphens and edge-to-edge box drawing rules.
    em > 0. && low[0] == high[0] && low[2] == high[2]
        // Subsetting may round one horizontal edge by a design unit.
        && (thickness - (high[3] - high[1])).abs() <= em / 1000.
        && width > 0.5 * advance
        && low[0] >= 0.01 * em && advance - low[2] >= 0.01 * em
        && (0.40..=0.85).contains(&(width / em))
        && (0.02..=0.11).contains(&(thickness / em))
        && width >= 5. * thickness
        && gap >= 1.2 * thickness && gap <= 0.25 * em
        && (0.17..=0.38).contains(&(axis / em))
}
