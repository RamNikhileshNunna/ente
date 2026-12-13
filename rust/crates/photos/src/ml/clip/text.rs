use crate::ml::{
    clip::tokenizer,
    error::{MlError, MlResult},
    onnx,
    runtime::MlRuntimeView,
    types::ClipResult,
};

pub fn run_clip_text(runtime: &MlRuntimeView<'_>, token_ids: &[i32]) -> MlResult<ClipResult> {
    if token_ids.is_empty() {
        return Err(MlError::InvalidRequest(
            "gemma2 text expects at least one token id".to_string(),
        ));
    }

    let ids_i64: Vec<i64> = token_ids.iter().map(|&id| id as i64).collect();
    let clip_text = runtime.clip_text_session()?;
    let mut embedding = onnx::run_gemma2_model(&clip_text, ids_i64, Vec::new(), 0)?;

    normalize_embedding(&mut embedding);
    Ok(ClipResult { embedding })
}

pub fn run_clip_text_query(
    runtime: &MlRuntimeView<'_>,
    query: &str,
    vocab_path: &str,
) -> MlResult<ClipResult> {
    let formatted = tokenizer::format_search_query(query);
    let token_ids = tokenizer::tokenize_clip_text(&formatted, vocab_path)?;
    run_clip_text(runtime, &token_ids)
}

pub(crate) fn normalize_embedding(embedding: &mut [f32]) {
    let mut norm = 0.0f32;
    for value in embedding.iter() {
        norm += value * value;
    }
    let norm = norm.sqrt();
    if norm <= f32::EPSILON {
        return;
    }
    for value in embedding.iter_mut() {
        *value /= norm;
    }
}
