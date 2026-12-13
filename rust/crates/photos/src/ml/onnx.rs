use ort::{
    CPUExecutionProvider, ExecutionProviderDispatch, GraphOptimizationLevel, Session, Tensor,
    TensorElementType, ValueType, XNNPACKExecutionProvider,
};

// Temporarily disabled on Rust side to avoid iOS duplicate ObjC class collisions
// (`CoreMLExecution`) while Dart ONNXRuntime is still linked in production.
// Re-enable once iOS uses a single shared ORT runtime.
// #[cfg(target_vendor = "apple")]
// use ort::CoreMLExecutionProvider;
#[cfg(target_os = "android")]
use ort::NNAPIExecutionProvider;

use crate::ml::{
    error::{MlError, MlResult},
    runtime::ExecutionProviderPolicy,
};

pub fn build_session(model_path: &str, policy: &ExecutionProviderPolicy) -> MlResult<Session> {
    build_session_with_threads(model_path, policy, 1)
}

pub fn build_session_with_threads(
    model_path: &str,
    policy: &ExecutionProviderPolicy,
    intra_threads: usize,
) -> MlResult<Session> {
    let primary_providers = providers_for_policy(policy, true);
    let mut attempts = vec![primary_providers];

    if policy.allow_cpu_fallback && policy.prefer_xnnpack {
        let providers_without_xnnpack = providers_for_policy(policy, false);
        attempts.push(providers_without_xnnpack);
    }

    if policy.allow_cpu_fallback {
        let cpu_only_policy = ExecutionProviderPolicy {
            prefer_coreml: false,
            prefer_nnapi: false,
            prefer_xnnpack: false,
            allow_cpu_fallback: true,
        };
        let cpu_only_providers = providers_for_policy(&cpu_only_policy, false);
        attempts.push(cpu_only_providers);
    }

    let mut errors = Vec::new();
    for providers in attempts {
        if providers.is_empty() {
            continue;
        }

        match build_session_with_providers(model_path, providers, intra_threads) {
            Ok(session) => return Ok(session),
            Err(error) => errors.push(format!("{error}")),
        }
    }

    if errors.is_empty() {
        return Err(MlError::InvalidRequest(
            "no supported execution provider selected for this platform while CPU fallback is disabled"
                .to_string(),
        ));
    }

    if has_protobuf_parse_failure(&errors) {
        return Err(MlError::CorruptModel(model_path.to_string()));
    }

    Err(MlError::Ort(format!(
        "failed to create ONNX session for model '{model_path}' across EP fallbacks: {}",
        errors.join(" | ")
    )))
}

fn has_protobuf_parse_failure(errors: &[String]) -> bool {
    errors.iter().any(|error| {
        error
            .to_ascii_lowercase()
            .contains("protobuf parsing failed")
    })
}

fn providers_for_policy(
    policy: &ExecutionProviderPolicy,
    include_xnnpack: bool,
) -> Vec<ExecutionProviderDispatch> {
    let mut providers: Vec<ExecutionProviderDispatch> = Vec::new();

    // Temporarily disabled on Rust side. Keep this block for easy re-enable.
    // #[cfg(target_vendor = "apple")]
    // if policy.prefer_coreml {
    //     providers.push(CoreMLExecutionProvider::default().build());
    // }

    #[cfg(target_os = "android")]
    if policy.prefer_nnapi {
        // Prefer NNAPI accelerators and let ORT handle CPU fallback via the added CPU EP.
        providers.push(NNAPIExecutionProvider::default().with_disable_cpu().build());
    }

    if policy.allow_cpu_fallback {
        if include_xnnpack && policy.prefer_xnnpack {
            providers.push(XNNPACKExecutionProvider::default().build());
        }
        providers.push(
            CPUExecutionProvider::default()
                .with_arena_allocator()
                .build(),
        );
    }

    providers
}

fn build_session_with_providers(
    model_path: &str,
    providers: Vec<ExecutionProviderDispatch>,
    intra_threads: usize,
) -> MlResult<Session> {
    let mut builder = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(intra_threads.max(1))?
        .with_inter_threads(1)?;

    builder = builder.with_execution_providers(providers)?;

    let session = builder.commit_from_file(model_path)?;
    Ok(session)
}

/// Returns true if the session's first input expects FP16 tensors.
fn session_expects_f16(session: &Session) -> bool {
    session
        .inputs
        .first()
        .and_then(|i| match &i.input_type {
            ValueType::Tensor { ty, .. } => Some(*ty == TensorElementType::Float16),
            _ => None,
        })
        .unwrap_or(false)
}

/// Run inference accepting f32 data and returning f32 results.
/// Automatically converts inputs/outputs for FP16 models.
pub fn run_f32<const N: usize>(
    session: &Session,
    input: Vec<f32>,
    input_shape: [i64; N],
) -> MlResult<(Vec<i64>, Vec<f32>)> {
    let outputs = if session_expects_f16(session) {
        let f16_input: Vec<half::f16> = input.into_iter().map(half::f16::from_f32).collect();
        let input_tensor = Tensor::<half::f16>::from_array((input_shape, f16_input))?;
        session.run(ort::inputs![input_tensor]?)?
    } else {
        let input_tensor = Tensor::<f32>::from_array((input_shape, input))?;
        session.run(ort::inputs![input_tensor]?)?
    };

    if outputs.is_empty() {
        return Err(MlError::Ort("missing first output tensor".to_string()));
    }
    let output = &outputs[0];

    // Extract output: try f32 first, fall back to f16 with conversion.
    if let Ok(tensor) = output.try_extract_tensor::<f32>() {
        let shape = tensor.shape().iter().map(|d| *d as i64).collect::<Vec<_>>();
        let data = tensor.iter().copied().collect::<Vec<_>>();
        Ok((shape, data))
    } else {
        let tensor = output.try_extract_tensor::<half::f16>()?;
        let shape = tensor.shape().iter().map(|d| *d as i64).collect::<Vec<_>>();
        let data = tensor
            .iter()
            .map(|v: &half::f16| v.to_f32())
            .collect::<Vec<_>>();
        Ok((shape, data))
    }
}

pub fn run_f32_data<const N: usize>(
    session: &Session,
    input: Vec<f32>,
    input_shape: [i64; N],
) -> MlResult<Vec<f32>> {
    let outputs = if session_expects_f16(session) {
        let f16_input: Vec<half::f16> = input.into_iter().map(half::f16::from_f32).collect();
        let input_tensor = Tensor::<half::f16>::from_array((input_shape, f16_input))?;
        session.run(ort::inputs![input_tensor]?)?
    } else {
        let input_tensor = Tensor::<f32>::from_array((input_shape, input))?;
        session.run(ort::inputs![input_tensor]?)?
    };
    if outputs.is_empty() {
        return Err(MlError::Ort("missing first output tensor".to_string()));
    }
    let output = &outputs[0];
    if let Ok(tensor) = output.try_extract_tensor::<f32>() {
        Ok(tensor.iter().copied().collect::<Vec<_>>())
    } else {
        let tensor = output.try_extract_tensor::<half::f16>()?;
        Ok(tensor
            .iter()
            .map(|v: &half::f16| v.to_f32())
            .collect::<Vec<_>>())
    }
}

pub fn run_i32_f32<const N: usize>(
    session: &Session,
    input: Vec<i32>,
    input_shape: [i64; N],
) -> MlResult<(Vec<i64>, Vec<f32>)> {
    let input_tensor = Tensor::<i32>::from_array((input_shape, input))?;
    let outputs = session.run(ort::inputs![input_tensor]?)?;
    if outputs.is_empty() {
        return Err(MlError::Ort("missing first output tensor".to_string()));
    }
    let output = &outputs[0];
    let tensor = output.try_extract_tensor::<f32>()?;
    let shape = tensor.shape().iter().map(|d| *d as i64).collect::<Vec<_>>();
    let data = tensor.iter().copied().collect::<Vec<_>>();
    Ok((shape, data))
}

pub fn run_gemma2_vision(
    session: &Session,
    pixel_values: Vec<f32>,
    pixel_position_ids: Vec<i64>,
    max_patches: usize,
) -> MlResult<(usize, Vec<f32>)> {
    let pv_tensor = Tensor::<f32>::from_array(([1usize, max_patches, 768], pixel_values))?;
    let pos_tensor = Tensor::<i64>::from_array(([1usize, max_patches, 2], pixel_position_ids))?;
    let outputs = session.run(ort::inputs![
        "pixel_values" => pv_tensor,
        "pixel_position_ids" => pos_tensor,
    ]?)?;
    let output = outputs
        .get("image_features")
        .or_else(|| outputs.iter().next().map(|(_, v)| v))
        .ok_or_else(|| MlError::Ort("missing image_features output".to_string()))?;
    let tensor = output.try_extract_tensor::<f32>()?;
    let shape = tensor.shape();
    if shape.len() != 2 || shape[1] != 512 {
        return Err(MlError::Postprocess(format!(
            "unexpected vision_encoder image_features shape {shape:?}"
        )));
    }
    Ok((shape[0], tensor.iter().copied().collect::<Vec<_>>()))
}

pub fn run_gemma2_model(
    session: &Session,
    input_ids: Vec<i64>,
    image_features: Vec<f32>,
    num_image_tokens: usize,
) -> MlResult<Vec<f32>> {
    let seq_len = input_ids.len();
    let attention_mask = vec![1i64; seq_len];
    let ids_tensor = Tensor::<i64>::from_array(([1usize, seq_len], input_ids))?;
    let mask_tensor = Tensor::<i64>::from_array(([1usize, seq_len], attention_mask))?;
    let img_array = ndarray::Array2::from_shape_vec((num_image_tokens, 512), image_features)
        .map_err(|e| MlError::Preprocess(format!("invalid image_features shape: {e}")))?;
    let img_tensor = Tensor::<f32>::from_array(img_array)?;
    let vid_tensor = Tensor::<f32>::from_array(ndarray::Array2::<f32>::zeros((0, 512)))?;
    let aud_tensor = Tensor::<f32>::from_array(ndarray::Array2::<f32>::zeros((0, 512)))?;

    let outputs = session.run(ort::inputs![
        "input_ids" => ids_tensor,
        "attention_mask" => mask_tensor,
        "image_features" => img_tensor,
        "video_features" => vid_tensor,
        "audio_features" => aud_tensor,
    ]?)?;

    let output = outputs
        .get("sentence_embedding")
        .or_else(|| outputs.iter().last().map(|(_, v)| v))
        .ok_or_else(|| MlError::Ort("missing sentence_embedding output".to_string()))?;
    let tensor = output.try_extract_tensor::<f32>()?;
    let shape = tensor.shape();
    if shape != [1, 768] && shape != [768] {
        return Err(MlError::Postprocess(format!(
            "unexpected sentence_embedding shape {shape:?}"
        )));
    }
    Ok(tensor.iter().copied().collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::has_protobuf_parse_failure;

    #[test]
    fn detects_protobuf_parse_failure() {
        assert!(has_protobuf_parse_failure(&[String::from(
            "Load model failed:Protobuf parsing failed.",
        )]));
    }

    #[test]
    fn ignores_other_onnx_errors() {
        assert!(!has_protobuf_parse_failure(&[String::from(
            "Load model failed: missing initializer",
        )]));
    }
}
