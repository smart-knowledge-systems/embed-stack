use crate::dto::InputKind;

const DEFAULT_TASK: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

/// Wrap text with the appropriate instruction prefix for the given input kind.
///
/// Must remain byte-identical to `llama-embed-server/src/prompt.rs` and the
/// Swift backend's Prompt.swift, or token counts will drift from what the
/// backends actually see and misrouting will occur.
pub fn wrap(text: &str, kind: InputKind) -> String {
    match kind {
        InputKind::Document => text.to_string(),
        InputKind::Query => format!("Instruct: {DEFAULT_TASK}\nQuery: {text}"),
    }
}
