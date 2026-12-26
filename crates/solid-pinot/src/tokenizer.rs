//! Re-exports the shared lossless byte-level BPE tokenizer from `solid-pinot-core`.

pub use solid_pinot_core::{
    PinotTokenizer, PinotTokenizerData, BYTE_TOKEN_OFFSET, FIRST_MERGE_TOKEN, SPECIAL_TOKENS,
    TOK_ASSISTANT, TOK_BOS, TOK_END, TOK_EOS, TOK_SYSTEM, TOK_TOOL_CALL, TOK_TOOL_RESULT, TOK_USER,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_tokenizer_round_trips_code_unicode_and_specials() {
        let tok = PinotTokenizer::from_data(&PinotTokenizerData::solid_default());
        let sample = "fn main() -> solid { let wine = \"Pinot Merlot 🍷\"; }";
        let ids = tok.encode(sample);
        assert!(ids.len() < sample.len(), "BPE should compress common keywords");
        assert_eq!(tok.decode(&ids, false), sample);

        let with_tool = "<|tool_call|>{\"name\":\"calc\",\"args\":{}}<|end|>";
        let tids = tok.encode(with_tool);
        assert_eq!(tids[0], TOK_TOOL_CALL);
        assert_eq!(*tids.last().unwrap(), TOK_END);
        assert_eq!(tok.decode(&tids, false), with_tool);
    }
}
