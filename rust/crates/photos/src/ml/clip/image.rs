use crate::ml::{
    clip::text::normalize_embedding,
    error::MlResult,
    onnx, preprocess,
    runtime::MlRuntimeView,
    types::{ClipResult, DecodedImage},
};

const BOS_TOKEN_ID: i64 = 2;
const EOS_TOKEN_ID: i64 = 1;
const BOI_TOKEN_ID: i64 = 255_999;
const IMAGE_TOKEN_ID: i64 = 258_880;
const EOI_TOKEN_ID: i64 = 258_882;
const MOBILE_MAX_SOFT_TOKENS: usize = 280;

pub fn run_clip_image(runtime: &MlRuntimeView<'_>, decoded: &DecodedImage) -> MlResult<ClipResult> {
    let (pixel_values, position_ids, max_patches) =
        preprocess::preprocess_gemma2_image(decoded, MOBILE_MAX_SOFT_TOKENS)?;

    let (num_soft_tokens, image_features) = {
        let vision_session = runtime.clip_image_session()?;
        onnx::run_gemma2_vision(&vision_session, pixel_values, position_ids, max_patches)?
    };

    let mut input_ids = Vec::with_capacity(num_soft_tokens + 4);
    input_ids.push(BOS_TOKEN_ID);
    input_ids.push(BOI_TOKEN_ID);
    input_ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, num_soft_tokens));
    input_ids.push(EOI_TOKEN_ID);
    input_ids.push(EOS_TOKEN_ID);

    let mut embedding = {
        let model_session = runtime.clip_text_session_for_image()?;
        onnx::run_gemma2_model(&model_session, input_ids, image_features, num_soft_tokens)?
    };

    normalize_embedding(&mut embedding);
    Ok(ClipResult { embedding })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::ml::{
        clip::text::run_clip_text_query,
        runtime::{self, ExecutionProviderPolicy, MlRuntimeConfig, ModelPaths},
        types::{DecodedImage, Dimensions},
    };

    use super::run_clip_image;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn gemma2_onnx_text_and_image_match_python_reference() {
        let model_dir = Path::new("/home/hydroavia/.local/share/ente_gemma/models/embeddinggemma-2-onnx");
        let model_path = model_dir.join("onnx/model_q4.onnx");
        let vision_path = model_dir.join("onnx/vision_encoder_q4.onnx");
        let vocab_path = model_dir.join("tokenizer.json");
        if !model_path.exists() || !vision_path.exists() || !vocab_path.exists() {
            return;
        }
        if std::env::var_os("ORT_DYLIB_PATH").is_none() {
            return;
        }

        let cfg = MlRuntimeConfig {
            model_paths: ModelPaths {
                face_detection: String::new(),
                face_embedding: String::new(),
                clip_image: vision_path.to_string_lossy().into_owned(),
                clip_text: model_path.to_string_lossy().into_owned(),
                pet_face_detection: String::new(),
                pet_face_embedding_dog: String::new(),
                pet_face_embedding_cat: String::new(),
                pet_body_detection: String::new(),
                pet_body_embedding_dog: String::new(),
                pet_body_embedding_cat: String::new(),
            },
            provider_policy: ExecutionProviderPolicy {
                prefer_coreml: false,
                prefer_nnapi: false,
                prefer_xnnpack: false,
                allow_cpu_fallback: true,
            },
        };

        runtime::with_runtime(&cfg, |rt| {
            let txt = run_clip_text_query(rt, "A temple", vocab_path.to_str().unwrap())?;
            assert_eq!(txt.embedding.len(), 768);
            let py_txt_head = [-0.009189f32, 0.010066, 0.012235, -0.016808, -0.040785, 0.05015, 0.052521, 0.021189];
            for (a, b) in txt.embedding[..8].iter().zip(py_txt_head.iter()) {
                assert!((a - b).abs() < 1e-4, "text mismatch: {a} vs {b}");
            }

            let mut rgb = Vec::with_capacity(400 * 300 * 3);
            for _ in 0..(400 * 300) {
                rgb.extend_from_slice(&[128u8, 64u8, 32u8]);
            }
            let decoded = DecodedImage {
                dimensions: Dimensions { width: 400, height: 300 },
                rgb,
            };
            let img = run_clip_image(rt, &decoded)?;
            assert_eq!(img.embedding.len(), 768);
            let py_img_head = [-0.033039f32, -0.031192, -0.001873, 0.000971, -0.017896, 0.017041, -0.019177, -0.032696];
            for (a, b) in img.embedding[..8].iter().zip(py_img_head.iter()) {
                assert!((a - b).abs() < 1e-4, "img mismatch: {a} vs {b}");
            }
            let dot = cosine(&txt.embedding, &img.embedding);
            assert!((dot - 0.57325).abs() < 1e-3, "dot mismatch: {dot}");
            Ok(())
        })
        .expect("onnx parity test should succeed");
    }
}
