//! Sentence splitting.
//!
//! Deliberately a port of yominoki's `packages/ja-core/src/split-sentences.ts`
//! rather than an improvement on it. That module is the fallback path used when
//! this service is unavailable, so the two must agree — a reading split one way
//! on ingest and another way on re-render would shift every stored offset.
//!
//! The TypeScript is:
//!
//! ```js
//! const BOUNDARY = /([。！？\n]+)/g
//! // slice [cursor, matchEnd), keep the punctuation attached,
//! // skip whitespace-only slices, then take any trailing remainder
//! ```

use crate::offsets::Utf16Map;

const BOUNDARY: [char; 4] = ['。', '！', '？', '\n'];

fn is_boundary(ch: char) -> bool {
    BOUNDARY.contains(&ch)
}

#[derive(Debug, Clone)]
pub struct Sentence {
    pub text: String,
    /// UTF-16 offset of this sentence within the original input.
    pub begin: usize,
    /// UTF-16 offset of the end of this sentence within the original input.
    pub end: usize,
}

/// Split `text` into sentences, keeping terminal punctuation attached.
///
/// Offsets are UTF-16 code units, matching what the TypeScript consumer slices
/// by. See `offsets` for why.
pub fn split_sentences(text: &str) -> Vec<Sentence> {
    let map = Utf16Map::new(text);
    let chars: Vec<(usize, char)> = text.char_indices().collect();

    let mut out = Vec::new();
    let mut cursor = 0usize; // byte offset
    let mut i = 0usize;

    let push = |slice: &str, begin_byte: usize, end_byte: usize, out: &mut Vec<Sentence>| {
        if slice.trim().is_empty() {
            return;
        }
        out.push(Sentence {
            text: slice.to_string(),
            begin: map.from_byte(begin_byte),
            end: map.from_byte(end_byte),
        });
    };

    while i < chars.len() {
        if !is_boundary(chars[i].1) {
            i += 1;
            continue;
        }
        // Consume the whole run of boundary characters, as `+` does.
        while i < chars.len() && is_boundary(chars[i].1) {
            i += 1;
        }
        let end_byte = if i < chars.len() { chars[i].0 } else { text.len() };
        push(&text[cursor..end_byte], cursor, end_byte, &mut out);
        cursor = end_byte;
    }

    if cursor < text.len() {
        push(&text[cursor..], cursor, text.len(), &mut out);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_terminal_punctuation_attached() {
        let s = split_sentences("これはペンです。あれは本です。");
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].text, "これはペンです。");
        assert_eq!(s[1].text, "あれは本です。");
    }

    #[test]
    fn offsets_are_utf16_and_contiguous() {
        let text = "これはペンです。あれは本です。";
        let s = split_sentences(text);
        // 8 UTF-16 units in the first sentence, not 24 bytes.
        assert_eq!(s[0].begin, 0);
        assert_eq!(s[0].end, 8);
        assert_eq!(s[1].begin, 8);
        assert_eq!(s[1].end, 15);
    }

    #[test]
    fn collapses_runs_of_boundaries() {
        let s = split_sentences("なに！？\n\nそう。");
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].text, "なに！？\n\n");
        assert_eq!(s[1].text, "そう。");
    }

    #[test]
    fn drops_whitespace_only_segments() {
        assert!(split_sentences("   \n  ").is_empty());
        assert!(split_sentences("").is_empty());
    }

    #[test]
    fn keeps_unterminated_tail() {
        let s = split_sentences("おわり。つづく");
        assert_eq!(s.len(), 2);
        assert_eq!(s[1].text, "つづく");
        assert_eq!(s[1].end, 7);
    }

    #[test]
    fn slicing_by_reported_offsets_reproduces_the_sentence() {
        // The invariant the consumer actually checks, in UTF-16 space.
        let text = "𠮷野です。次の文。";
        let units: Vec<u16> = text.encode_utf16().collect();
        for s in split_sentences(text) {
            let got = String::from_utf16(&units[s.begin..s.end]).unwrap();
            assert_eq!(got, s.text);
        }
    }
}
