//! Evidence for a short final caption row obscured by overlapping symbol ink.

use super::{ParagraphFinderCharacter, char_scope, is_cid_character, space};
use crate::shared::layout_helper::CharacterLike;
use regex::Regex;
use std::sync::LazyLock;

/// Inspect source glyphs in reading order. CID placeholders count as a single
/// glyph regardless of the number of characters in their diagnostic spelling.
pub(super) fn is_short_symbol_tail(glyphs: &[&ParagraphFinderCharacter]) -> bool {
    static SYMBOL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\p{S}+$").unwrap());
    if !(4..=8).contains(&glyphs.len()) { return false; }
    let Some(scope) = char_scope(glyphs[0]) else { return false; };
    if glyphs.iter().any(|g| char_scope(g) != Some(scope)) { return false; }
    let mut ink = glyphs.iter().copied().filter(|g| !g.char_unicode_cow().is_some_and(|s| space(&s)));
    if !ink.next_back().is_some_and(|g| g.char_unicode_cow().as_deref() == Some(".")) { return false; }
    for _ in 0..2 {
        if !ink.next().is_some_and(|g| g.char_unicode_cow().is_some_and(|t| {
            !t.is_empty() && t.chars().all(char::is_alphabetic)
        })) { return false; }
    }
    let symbol = |g: &ParagraphFinderCharacter| {
        is_cid_character(g) || g.char_unicode_cow().is_some_and(|t| SYMBOL.is_match(&t))
    };
    ink.next().is_some_and(symbol) && ink.all(symbol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::masthead_tests::row;

    #[test]
    fn requires_a_real_symbol_between_letters_and_terminal_punctuation() {
        for (text, expected) in [
            ("at ∂.", true), ("by±.", true), ("is.", false), ("is .", false),
            ("is a.", false), ("is???.", false), ("on12.", false), ("at±", false),
            ("at±±±±±±.", false), ("∂by.", false), ("at...", false),
        ] {
            let line = row(text, "", 10.);
            assert_eq!(is_short_symbol_tail(&line.characters().iter().collect::<Vec<_>>()), expected, "{text}");
        }
    }
}
