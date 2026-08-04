//! Offset conversion into UTF-16 code units.
//!
//! This is the correctness crux of the service. Three coordinate systems meet
//! here and none of them agree:
//!
//! * **kiri** reports morpheme `begin`/`end` as **character indices** into the
//!   original text — `input.byte_to_original[node.begin]` maps its internal
//!   normalized-text byte offsets back to original character positions.
//! * **This crate** works in **byte** offsets internally, because that is what
//!   Rust string slicing uses.
//! * **Every consumer is TypeScript** and validates results by slicing a JS
//!   string, which indexes in **UTF-16 code units**:
//!
//! ```js
//! const slice = reading.text.slice(s.begin + t.begin, s.begin + t.end)
//! if (slice !== t.surface) { /* warn and DROP the token */ }
//! ```
//!
//! Getting this wrong is quiet rather than loud: yominoki logs a warning and
//! drops the token, so a reading degrades span by span instead of failing. That
//! is the "kiri offset semantics" drift `token-offsets.ts` warns about.
//!
//! Character index and UTF-16 offset coincide for the entire BMP, so a naive
//! implementation passes every ordinary Japanese test and breaks only on
//! non-BMP characters — rare kanji like 𠮷, and emoji, both of which appear in
//! Bluesky firehose text.

/// Per-character index over one string, mapping either coordinate to UTF-16.
///
/// Built once per string and reused across its morphemes.
pub struct Utf16Map {
    /// `(byte offset, utf16 offset)` at each character boundary, plus a final
    /// entry for the end of the string.
    points: Vec<(usize, usize)>,
}

impl Utf16Map {
    pub fn new(s: &str) -> Self {
        let mut points = Vec::with_capacity(s.len() / 3 + 2);
        let mut units = 0usize;
        for (byte, ch) in s.char_indices() {
            points.push((byte, units));
            units += ch.len_utf16();
        }
        points.push((s.len(), units));
        Self { points }
    }

    /// UTF-16 offset for a **byte** offset. Used for offsets this crate
    /// produces itself, such as sentence boundaries.
    ///
    /// A byte offset landing mid-character has no UTF-16 position, so it clamps
    /// to the start of the character containing it rather than shifting every
    /// later token.
    pub fn from_byte(&self, byte: usize) -> usize {
        match self.points.binary_search_by_key(&byte, |&(b, _)| b) {
            Ok(i) => self.points[i].1,
            Err(i) => self.points[i.saturating_sub(1)].1,
        }
    }

    /// UTF-16 offset for a **character index**. Used for offsets kiri reports.
    ///
    /// Out-of-range indices clamp to the end of the string.
    pub fn from_char_index(&self, chars: usize) -> usize {
        self.points
            .get(chars)
            .or_else(|| self.points.last())
            .map(|&(_, u)| u)
            .unwrap_or(0)
    }

    /// Byte offset for a character index, for slicing the original text.
    ///
    /// Out-of-range indices clamp to the end of the string.
    pub fn byte_of_char_index(&self, chars: usize) -> usize {
        self.points
            .get(chars)
            .or_else(|| self.points.last())
            .map(|&(b, _)| b)
            .unwrap_or(0)
    }

    /// Total length in UTF-16 code units.
    #[cfg(test)]
    pub fn len_utf16(&self) -> usize {
        self.points.last().map(|&(_, u)| u).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_offsets_are_identical() {
        let m = Utf16Map::new("abc");
        assert_eq!(m.from_byte(0), 0);
        assert_eq!(m.from_byte(3), 3);
        assert_eq!(m.from_char_index(2), 2);
        assert_eq!(m.len_utf16(), 3);
    }

    #[test]
    fn japanese_bytes_differ_from_utf16() {
        let s = "日本語";
        let m = Utf16Map::new(s);
        assert_eq!(s.len(), 9); // bytes
        assert_eq!(m.len_utf16(), 3);
        assert_eq!(m.from_byte(3), 1);
        assert_eq!(m.from_byte(9), 3);
    }

    #[test]
    fn char_index_is_not_a_byte_offset() {
        // The bug this API split exists to prevent: kiri reports character
        // indices, and reading them as bytes collapses every span. For "これは",
        // the token "これ" spans characters 0..2 — as bytes that would land
        // inside the first character and clamp to a zero-width span.
        let m = Utf16Map::new("これは");
        assert_eq!(m.from_char_index(0), 0);
        assert_eq!(m.from_char_index(2), 2);
        assert_eq!(m.from_byte(2), 0); // wrong reading, kept here as the contrast
    }

    #[test]
    fn surrogate_pairs_count_as_two_units() {
        // U+20BB7: one character, 4 bytes, but 2 UTF-16 units — the only case
        // where character index and UTF-16 offset diverge, and the reason this
        // conversion cannot be skipped.
        let s = "𠮷野";
        let m = Utf16Map::new(s);
        assert_eq!(m.from_char_index(0), 0);
        assert_eq!(m.from_char_index(1), 2); // 野 starts at UTF-16 index 2
        assert_eq!(m.from_char_index(2), 3);
        assert_eq!(m.len_utf16(), 3);
    }

    #[test]
    fn out_of_range_char_index_clamps_to_end() {
        let m = Utf16Map::new("あい");
        assert_eq!(m.from_char_index(99), 2);
        assert_eq!(m.byte_of_char_index(99), 6);
    }

    #[test]
    fn byte_of_char_index_slices_the_original() {
        // How `surface` is recovered from source text. kiri returns the
        // dictionary-normalized surface (full-width ？ comes back as ASCII ?),
        // which would fail the consumer's slice-equals-surface check, so the
        // span is re-sliced from the original instead.
        let s = "なに？";
        let m = Utf16Map::new(s);
        let (start, stop) = (m.byte_of_char_index(2), m.byte_of_char_index(3));
        assert_eq!(&s[start..stop], "？");
    }

    #[test]
    fn mid_character_byte_offset_clamps_back() {
        let m = Utf16Map::new("日本");
        assert_eq!(m.from_byte(1), 0);
        assert_eq!(m.from_byte(3), 1);
    }
}
