//! Wire types.
//!
//! The field names here are the contract, reconstructed from the two
//! consumers (`packages/ja-core/src/tokenize.ts` and
//! `services/embed-runner/src/drain-tokenize.ts`). They are snake_case on the
//! wire while `kiri_yaiba::Morpheme` is Rust-native, so this module owns the
//! mapping rather than deriving Serialize on the library type.

use serde::{Deserialize, Serialize};

use crate::offsets::Utf16Map;
use crate::split::Sentence;

#[derive(Debug, Serialize)]
pub struct WireMorpheme {
    pub surface: String,
    /// Katakana reading. Null rather than empty string when absent — the
    /// consumer's type is `string | null` and it stores the value directly.
    pub reading_kata: Option<String>,
    pub dictionary_form: Option<String>,
    /// Coarse POS: the first of kiri's six UniDic fields. yominoki classifies
    /// verbs and adjectives by matching 動詞 / 形容詞 / 形状詞 against this.
    pub pos: String,
    /// All six POS fields, comma-joined per Sudachi convention. Stored as an
    /// opaque TEXT column downstream and never parsed.
    pub pos_full: String,
    /// UTF-16 offset within the sentence text.
    pub begin: usize,
    /// UTF-16 offset within the sentence text.
    pub end: usize,
}

#[derive(Debug, Serialize)]
pub struct WireSentence {
    pub text: String,
    /// UTF-16 offset within the original input text.
    pub begin: usize,
    /// UTF-16 offset within the original input text.
    pub end: usize,
    pub tokens: Vec<WireMorpheme>,
}

#[derive(Debug, Serialize)]
pub struct TokenizeResponse {
    pub sentences: Vec<WireSentence>,
}

#[derive(Debug, Deserialize)]
pub struct TokenizeRequest {
    pub text: String,
}

#[derive(Debug, Deserialize)]
pub struct BatchRequest {
    pub texts: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct BatchResponse {
    pub results: Vec<TokenizeResponse>,
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub error: String,
}

/// Empty string → None. kiri returns "" for an absent reading or dictionary
/// form; the consumer's schema distinguishes null from empty.
fn non_empty(s: String) -> Option<String> {
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

impl WireMorpheme {
    /// Convert one library morpheme against the sentence it came from,
    /// translating kiri's character indices into UTF-16 offsets.
    ///
    /// `surface` is re-sliced from the original sentence rather than taken from
    /// `m.surface`. kiri returns the dictionary's **normalized** surface, so
    /// input normalization rewrites the text: a full-width `？` comes back as
    /// ASCII `?`, and NFKC folds width and composition elsewhere too. The
    /// consumer asserts `text.slice(begin, end) === surface` and drops any
    /// token that fails, so the normalized form would silently shed every
    /// full-width punctuation mark in a reading. Slicing the source guarantees
    /// the invariant by construction. The normalized readings remain available
    /// as `dictionary_form` and `reading_kata`.
    pub fn from_morpheme(m: kiri_yaiba::Morpheme, sentence: &str, map: &Utf16Map) -> Self {
        let start = map.byte_of_char_index(m.begin);
        let stop = map.byte_of_char_index(m.end);
        let surface = sentence
            .get(start..stop)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or(m.surface);

        Self {
            surface,
            reading_kata: non_empty(m.reading_form),
            dictionary_form: non_empty(m.dictionary_form),
            pos: m.part_of_speech[0].clone(),
            pos_full: m.part_of_speech.join(","),
            begin: map.from_char_index(m.begin),
            end: map.from_char_index(m.end),
        }
    }
}

impl WireSentence {
    pub fn new(sentence: Sentence, tokens: Vec<WireMorpheme>) -> Self {
        Self {
            text: sentence.text,
            begin: sentence.begin,
            end: sentence.end,
            tokens,
        }
    }
}
