use fast_image_resize::{
    FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    images::{Image as FirImage, ImageRef as FirImageRef},
};

use crate::ml::{
    error::{MlError, MlResult},
    types::DecodedImage,
};

const YOLO_INPUT_WIDTH: usize = 640;
const YOLO_INPUT_HEIGHT: usize = 640;
const CLIP_INPUT_WIDTH: usize = 256;
const CLIP_INPUT_HEIGHT: usize = 256;
const PAD_VALUE: f32 = 114.0;

pub fn preprocess_yolo(decoded: &DecodedImage) -> MlResult<(Vec<f32>, usize, usize, usize, usize)> {
    if decoded.dimensions.width == 0 || decoded.dimensions.height == 0 {
        return Err(MlError::Preprocess(
            "image dimensions cannot be zero".to_string(),
        ));
    }

    let src_w = decoded.dimensions.width as f32;
    let src_h = decoded.dimensions.height as f32;
    let scale = (YOLO_INPUT_WIDTH as f32 / src_w).min(YOLO_INPUT_HEIGHT as f32 / src_h);
    let scaled_width = (src_w * scale).round().clamp(1.0, YOLO_INPUT_WIDTH as f32) as u32;
    let scaled_height = (src_h * scale).round().clamp(1.0, YOLO_INPUT_HEIGHT as f32) as u32;

    let src_image = FirImageRef::new(
        decoded.dimensions.width,
        decoded.dimensions.height,
        decoded.rgb.as_slice(),
        PixelType::U8x3,
    )
    .map_err(|e| MlError::Preprocess(format!("failed to create FIR source image: {e}")))?;

    let mut resized_image = FirImage::new(scaled_width, scaled_height, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Interpolation(FilterType::Bilinear));
    resizer
        .resize(&src_image, &mut resized_image, Some(&options))
        .map_err(|e| MlError::Preprocess(format!("failed to resize YOLO image input: {e}")))?;

    let scaled_width_usize = scaled_width as usize;
    let scaled_height_usize = scaled_height as usize;
    let pad_left = (YOLO_INPUT_WIDTH.saturating_sub(scaled_width_usize)) / 2;
    let pad_top = (YOLO_INPUT_HEIGHT.saturating_sub(scaled_height_usize)) / 2;

    let pad_norm = PAD_VALUE / 255.0;
    let mut output = vec![pad_norm; 3 * YOLO_INPUT_WIDTH * YOLO_INPUT_HEIGHT];
    let green_offset = YOLO_INPUT_WIDTH * YOLO_INPUT_HEIGHT;
    let blue_offset = 2 * YOLO_INPUT_WIDTH * YOLO_INPUT_HEIGHT;
    let resized = resized_image.buffer();

    for y in 0..scaled_height_usize {
        for x in 0..scaled_width_usize {
            let src_idx = (y * scaled_width_usize + x) * 3;
            let dst_x = x + pad_left;
            let dst_y = y + pad_top;
            let dst_idx = dst_y * YOLO_INPUT_WIDTH + dst_x;

            output[dst_idx] = resized[src_idx] as f32 / 255.0;
            output[dst_idx + green_offset] = resized[src_idx + 1] as f32 / 255.0;
            output[dst_idx + blue_offset] = resized[src_idx + 2] as f32 / 255.0;
        }
    }

    Ok((
        output,
        scaled_width_usize,
        scaled_height_usize,
        pad_left,
        pad_top,
    ))
}

pub fn preprocess_clip(decoded: &DecodedImage) -> MlResult<Vec<f32>> {
    if decoded.dimensions.width == 0 || decoded.dimensions.height == 0 {
        return Err(MlError::Preprocess(
            "image dimensions cannot be zero".to_string(),
        ));
    }

    let src_w = decoded.dimensions.width as f32;
    let src_h = decoded.dimensions.height as f32;
    let scale = (CLIP_INPUT_WIDTH as f32 / src_w).max(CLIP_INPUT_HEIGHT as f32 / src_h);
    let scaled_width = (src_w * scale).round().max(CLIP_INPUT_WIDTH as f32) as u32;
    let scaled_height = (src_h * scale).round().max(CLIP_INPUT_HEIGHT as f32) as u32;

    let src_image = FirImageRef::new(
        decoded.dimensions.width,
        decoded.dimensions.height,
        decoded.rgb.as_slice(),
        PixelType::U8x3,
    )
    .map_err(|e| MlError::Preprocess(format!("failed to create FIR source image: {e}")))?;

    let mut resized_image = FirImage::new(scaled_width, scaled_height, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    resizer
        .resize(&src_image, &mut resized_image, Some(&options))
        .map_err(|e| MlError::Preprocess(format!("failed to resize CLIP image input: {e}")))?;

    let resized = resized_image.buffer();
    let start_x = ((scaled_width as i32 - CLIP_INPUT_WIDTH as i32) / 2).max(0) as usize;
    let start_y = ((scaled_height as i32 - CLIP_INPUT_HEIGHT as i32) / 2).max(0) as usize;
    let scaled_width_usize = scaled_width as usize;

    let mut output = vec![0f32; 3 * CLIP_INPUT_WIDTH * CLIP_INPUT_HEIGHT];
    let green_offset = CLIP_INPUT_WIDTH * CLIP_INPUT_HEIGHT;
    let blue_offset = 2 * CLIP_INPUT_WIDTH * CLIP_INPUT_HEIGHT;

    for y in 0..CLIP_INPUT_HEIGHT {
        for x in 0..CLIP_INPUT_WIDTH {
            let src_x = start_x + x;
            let src_y = start_y + y;
            let src_idx = (src_y * scaled_width_usize + src_x) * 3;
            let dst_idx = y * CLIP_INPUT_WIDTH + x;
            output[dst_idx] = resized[src_idx] as f32 / 255.0;
            output[dst_idx + green_offset] = resized[src_idx + 1] as f32 / 255.0;
            output[dst_idx + blue_offset] = resized[src_idx + 2] as f32 / 255.0;
        }
    }

    Ok(output)
}

pub fn gemma2_aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> MlResult<(u32, u32)> {
    if height == 0 || width == 0 {
        return Err(MlError::Preprocess(
            "image dimensions cannot be zero".to_string(),
        ));
    }
    let total_px = (height as f64) * (width as f64);
    let target_px = (max_patches * patch_size * patch_size) as f64;
    let factor = (target_px / total_px).sqrt();
    let ideal_height = factor * (height as f64);
    let ideal_width = factor * (width as f64);
    let side_mult = (pooling_kernel_size * patch_size) as f64;

    let mut target_height = (ideal_height / side_mult).floor() as usize * (pooling_kernel_size * patch_size);
    let mut target_width = (ideal_width / side_mult).floor() as usize * (pooling_kernel_size * patch_size);

    if target_height == 0 && target_width == 0 {
        return Err(MlError::Preprocess(
            "resized gemma2 image collapsed to 0x0".to_string(),
        ));
    }

    let side_mult_usize = pooling_kernel_size * patch_size;
    let max_side_length = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult_usize;
    if target_height == 0 {
        target_height = side_mult_usize;
        target_width = ((width as f64 / height as f64).floor() as usize * side_mult_usize).min(max_side_length);
    } else if target_width == 0 {
        target_width = side_mult_usize;
        target_height = ((height as f64 / width as f64).floor() as usize * side_mult_usize).min(max_side_length);
    }

    Ok((target_height as u32, target_width as u32))
}

pub fn preprocess_gemma2_image(
    decoded: &DecodedImage,
    max_soft_tokens: usize,
) -> MlResult<(Vec<f32>, Vec<i64>, usize)> {
    const PATCH_SIZE: usize = 16;
    const POOLING_KERNEL: usize = 3;
    let max_patches = max_soft_tokens * POOLING_KERNEL * POOLING_KERNEL;

    let (target_h, target_w) = gemma2_aspect_ratio_preserving_size(
        decoded.dimensions.height as usize,
        decoded.dimensions.width as usize,
        PATCH_SIZE,
        max_patches,
        POOLING_KERNEL,
    )?;

    let resized_buf: Vec<u8> = if target_w == decoded.dimensions.width && target_h == decoded.dimensions.height {
        decoded.rgb.clone()
    } else {
        let src_image = FirImageRef::new(
            decoded.dimensions.width,
            decoded.dimensions.height,
            decoded.rgb.as_slice(),
            PixelType::U8x3,
        )
        .map_err(|e| MlError::Preprocess(format!("failed to create FIR source image: {e}")))?;

        let mut resized_image = FirImage::new(target_w, target_h, PixelType::U8x3);
        let mut resizer = Resizer::new();
        let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
        resizer
            .resize(&src_image, &mut resized_image, Some(&options))
            .map_err(|e| MlError::Preprocess(format!("failed to resize gemma2 image: {e}")))?;
        resized_image.into_vec()
    };

    let h = target_h as usize;
    let w = target_w as usize;
    let patches_h = h / PATCH_SIZE;
    let patches_w = w / PATCH_SIZE;
    let patch_dim = PATCH_SIZE * PATCH_SIZE * 3;

    let mut pixel_values = vec![0.0f32; max_patches * patch_dim];
    let mut position_ids = vec![-1i64; max_patches * 2];

    for py_idx in 0..patches_h {
        for px_idx in 0..patches_w {
            let patch_idx = py_idx * patches_w + px_idx;
            position_ids[patch_idx * 2] = px_idx as i64;
            position_ids[patch_idx * 2 + 1] = py_idx as i64;

            let dst_base = patch_idx * patch_dim;
            for dy in 0..PATCH_SIZE {
                let img_y = py_idx * PATCH_SIZE + dy;
                for dx in 0..PATCH_SIZE {
                    let img_x = px_idx * PATCH_SIZE + dx;
                    let src_px = (img_y * w + img_x) * 3;
                    let dst_px = dst_base + (dy * PATCH_SIZE + dx) * 3;
                    pixel_values[dst_px] = resized_buf[src_px] as f32 * (1.0 / 255.0);
                    pixel_values[dst_px + 1] = resized_buf[src_px + 1] as f32 * (1.0 / 255.0);
                    pixel_values[dst_px + 2] = resized_buf[src_px + 2] as f32 * (1.0 / 255.0);
                }
            }
        }
    }

    Ok((pixel_values, position_ids, max_patches))
}
