//! Allow small fractional changes to the measured word gap in justified text.

pub(super) fn is_word_gap(distance: f64, reference_gap: f64, caption: bool) -> bool {
    let tolerance = if caption { (reference_gap * 0.025).clamp(0.05, 0.12) } else { 0.05 };
    distance > 1. && distance + tolerance >= reference_gap
}

// A full word space between letters in a justified line can be slightly
// narrower than the second-smallest gap. Do not apply this to scripts,
// operator spacing or tracking within a word.
pub(super) fn justified_word_gap(distance: f64, reference_gap: f64, em: f64) -> bool {
    em > 0. && distance > 1.5 && distance >= 0.18 * em
        && distance + (0.035 * reference_gap).min(0.12) >= reference_gap
}

pub(super) fn isolated_letter_gap(
    left: &super::ParagraphFinderCharacter, letter: &super::ParagraphFinderCharacter,
    right: &super::ParagraphFinderCharacter, reference_gap: f64,
) -> bool {
    use super::CharacterLike;
    let a = left.bounding_box();
    let b = letter.bounding_box();
    let em = a.y2 - a.y;
    let gap = (0.2 * em).max(0.9 * reference_gap);
    b.x - a.x2 >= gap && left.style() != letter.style()
        && (b.y - a.y).abs() < 0.05 * em && (b.y2 - a.y2).abs() < 0.05 * em
        && [left, letter].iter().all(|g| !*g.vertical() && g.link_anchor_id().is_none() && g.formula_layout_id().is_none())
        && left.char_unicode_cow().is_some_and(|s| s.ends_with(|c: char| c.is_ascii_lowercase()))
        && letter.char_unicode_cow().is_some_and(|s| s.len() == 1 && s.as_bytes()[0].is_ascii_alphabetic())
        && (right.char_unicode_cow().is_some_and(|s| s.starts_with(char::is_whitespace))
            || right.bounding_box().x - b.x2 >= gap)
}

#[cfg(test)]
mod tests {
    use super::is_word_gap;

    #[test]
    fn accepts_small_fractional_word_gap_variation() {
        assert!(is_word_gap(2.5544, 2.6134, true));
        assert!(!is_word_gap(2.5544, 2.6134, false));
        assert!(super::justified_word_gap(2.0812, 2.133, 9.96));
        assert!(super::justified_word_gap(2.7477, 2.8334, 9.96));
        assert!(!super::justified_word_gap(2.7477, 2.8334, 22.));
        assert!(!super::justified_word_gap(2.4, 2.8334, 9.96));
        for caption in [true, false] {
            assert!(is_word_gap(2.6604, 2.6134, caption));
            assert!(is_word_gap(1.46, 1.5, caption));
            assert!(!is_word_gap(9.8, 10., caption));
            assert!(!is_word_gap(1., 1.01, caption));
            assert!(!is_word_gap(2.3, 2.6134, caption));
        }
    }
}
