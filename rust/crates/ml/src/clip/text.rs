use crate::{
    clip::tokenizer,
    error::{MlError, MlResult},
    models::Model,
    onnx,
    runtime::MlRuntimeView,
    types::ClipResult,
};

use super::finish_embedding;

fn run_clip_text(runtime: &MlRuntimeView<'_>, token_ids: &[i32]) -> MlResult<ClipResult> {
    if token_ids.is_empty() {
        return Err(MlError::InvalidRequest(
            "gemma2 text expects at least one token id".to_string(),
        ));
    }

    let (shape, output) = runtime.run(Model::ClipText, |session| {
        onnx::run_gemma2_text(session, token_ids)
    })?;

    finish_embedding("EmbeddingGemma 2 text", shape, output)
}

pub(crate) fn run_clip_text_query(
    runtime: &MlRuntimeView<'_>,
    query: &str,
    vocab_path: &str,
) -> MlResult<ClipResult> {
    let formatted = tokenizer::format_search_query(query);
    let token_ids = tokenizer::tokenize_clip_text(&formatted, vocab_path)?;
    run_clip_text(runtime, &token_ids)
}
