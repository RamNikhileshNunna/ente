use std::{
    collections::HashMap,
    fs,
    sync::Mutex,
};

use once_cell::sync::Lazy;
use serde::Deserialize;

use crate::ml::error::{MlError, MlResult};

const BOS_TOKEN_ID: i32 = 2;
const EOS_TOKEN_ID: i32 = 1;
const QUERY_PREFIX: &str = "task: search result | query: ";

struct TokenizerState {
    vocab_path: String,
    tokenizer: Gemma2Tokenizer,
}

static TOKENIZER_STATE: Lazy<Mutex<Option<TokenizerState>>> = Lazy::new(|| Mutex::new(None));

pub fn format_search_query(query: &str) -> String {
    if query.starts_with("task:") {
        query.to_string()
    } else {
        format!("{QUERY_PREFIX}{query}")
    }
}

pub fn tokenize_clip_text(text: &str, vocab_path: &str) -> MlResult<Vec<i32>> {
    let mut state = match TOKENIZER_STATE.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            *guard = None;
            guard
        }
    };

    let needs_reload = match state.as_ref() {
        Some(existing) => existing.vocab_path != vocab_path,
        None => true,
    };

    if needs_reload {
        let tokenizer = Gemma2Tokenizer::from_tokenizer_json_path(vocab_path)?;
        *state = Some(TokenizerState {
            vocab_path: vocab_path.to_string(),
            tokenizer,
        });
    }

    let tokenizer = state
        .as_mut()
        .ok_or_else(|| MlError::Runtime("gemma2 tokenizer state unavailable".to_string()))?;
    tokenizer.tokenizer.tokenize(text)
}

#[derive(Deserialize)]
struct TokenizerJson {
    model: TokenizerModelJson,
}

#[derive(Deserialize)]
struct TokenizerModelJson {
    vocab: HashMap<String, i32>,
    merges: Vec<(String, String)>,
}

struct Gemma2Tokenizer {
    vocab: HashMap<String, i32>,
    merges: HashMap<(String, String), usize>,
    cache: HashMap<String, Vec<i32>>,
    unk_id: i32,
}

impl Gemma2Tokenizer {
    fn from_tokenizer_json_path(path: &str) -> MlResult<Self> {
        let raw = fs::read_to_string(path)
            .map_err(|e| MlError::Runtime(format!("failed to read gemma2 tokenizer.json: {e}")))?;
        Self::from_json_str(&raw)
    }

    fn from_json_str(raw: &str) -> MlResult<Self> {
        let parsed: TokenizerJson = serde_json::from_str(raw)
            .map_err(|e| MlError::Runtime(format!("invalid gemma2 tokenizer.json: {e}")))?;

        if parsed.model.vocab.is_empty() || parsed.model.merges.is_empty() {
            return Err(MlError::Runtime(
                "invalid gemma2 tokenizer.json: missing vocab or merges".to_string(),
            ));
        }

        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, pair) in parsed.model.merges.into_iter().enumerate() {
            merges.insert(pair, rank);
        }

        let unk_id = *parsed.model.vocab.get("<unk>").unwrap_or(&3);

        Ok(Self {
            vocab: parsed.model.vocab,
            merges,
            cache: HashMap::new(),
            unk_id,
        })
    }

    fn tokenize(&mut self, text: &str) -> MlResult<Vec<i32>> {
        let mut ids = Vec::new();
        ids.push(BOS_TOKEN_ID);
        if !text.is_empty() {
            if let Some(cached) = self.cache.get(text) {
                ids.extend_from_slice(cached);
            } else {
                let encoded = self.encode_bpe(text);
                if self.cache.len() > 1024 {
                    self.cache.clear();
                }
                self.cache.insert(text.to_string(), encoded.clone());
                ids.extend(encoded);
            }
        }
        ids.push(EOS_TOKEN_ID);
        Ok(ids)
    }

    fn encode_bpe(&self, text: &str) -> Vec<i32> {
        let normalized = text.replace(' ', "\u{2581}");
        let mut symbols: Vec<String> = Vec::with_capacity(normalized.len());
        let mut buf = [0u8; 4];

        for ch in normalized.chars() {
            let s = ch.encode_utf8(&mut buf);
            if self.vocab.contains_key(s) {
                symbols.push(s.to_string());
            } else {
                for &b in s.as_bytes() {
                    symbols.push(format!("<0x{b:02X}>"));
                }
            }
        }

        while symbols.len() > 1 {
            let mut best_rank: Option<usize> = None;
            let mut best_pair: Option<(String, String)> = None;

            for i in 0..symbols.len() - 1 {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key)
                    && best_rank.is_none_or(|r| rank < r)
                {
                    best_rank = Some(rank);
                    best_pair = Some(key);
                }
            }

            let Some((first, second)) = best_pair else {
                break;
            };

            let mut next_symbols = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == first && symbols[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    next_symbols.push(merged);
                    i += 2;
                } else {
                    next_symbols.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = next_symbols;
        }

        symbols
            .into_iter()
            .map(|sym| *self.vocab.get(&sym).unwrap_or(&self.unk_id))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Gemma2Tokenizer, format_search_query};

    #[test]
    fn formats_search_query_once() {
        assert_eq!(
            format_search_query("A temple"),
            "task: search result | query: A temple"
        );
        assert_eq!(
            format_search_query("task: search result | query: A temple"),
            "task: search result | query: A temple"
        );
    }

    #[test]
    fn rejects_invalid_tokenizer_json() {
        let err = match Gemma2Tokenizer::from_json_str("{}") {
            Ok(_) => panic!("expected invalid tokenizer.json to fail"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("invalid gemma2 tokenizer.json"));
    }
}
