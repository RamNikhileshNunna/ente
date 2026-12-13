import os from "node:os";
import path from "node:path";
import * as ort from "onnxruntime-node";

export const GEMMA2_PATCH_SIZE = 16;
export const GEMMA2_POOLING_KERNEL = 3;
export const GEMMA2_SOFT_TOKEN_BUDGETS_CUDA = [1120, 560, 280] as const;
export const GEMMA2_SOFT_TOKEN_BUDGET_CPU = 280;
export const BOS_TOKEN_ID = 2;
export const EOS_TOKEN_ID = 1;
export const BOI_TOKEN_ID = 255999n;
export const IMAGE_TOKEN_ID = 258880n;
export const EOI_TOKEN_ID = 258882n;

export interface ActiveInferenceSession {
    session: ort.InferenceSession;
    device: "cuda" | "cpu";
}

export interface SessionLogger {
    info: (msg: string) => void;
    warn: (msg: string, err?: unknown) => void;
}

export const interactiveCpuThreads = () =>
    Math.min(8, Math.max(2, Math.floor(os.cpus().length / 2)));

/**
 * Create an ONNX Runtime session on CUDA (with CPU fallback) or strictly on CPU.
 * Callers passing `preferCuda: false` never load CUDA providers or allocate VRAM.
 */
export const createInferenceSessionWithDevice = async (
    modelPath: string,
    {
        preferCuda = true,
        cpuThreads = 1,
        logger,
    }: {
        preferCuda?: boolean;
        cpuThreads?: number;
        logger?: SessionLogger;
    } = {},
): Promise<ActiveInferenceSession> => {
    const modelLabel = path.basename(modelPath);
    if (preferCuda && process.env.ENTE_DISABLE_CUDA !== "1") {
        try {
            const session = await ort.InferenceSession.create(modelPath, {
                executionProviders: ["cuda"],
                logSeverityLevel: 3,
            });
            logger?.info(`ONNX CUDA session active for ${modelLabel}`);
            return { session, device: "cuda" };
        } catch (err) {
            logger?.warn(
                `CUDA ONNX session unavailable for ${modelLabel}, falling back to CPU`,
                err,
            );
        }
    }

    const session = await ort.InferenceSession.create(modelPath, {
        executionProviders: ["cpu"],
        intraOpNumThreads: cpuThreads,
        enableCpuMemArena: false,
        logSeverityLevel: 3,
    });
    logger?.info(
        `ONNX CPU session active for ${modelLabel} (${cpuThreads} threads)`,
    );
    return { session, device: "cpu" };
};

export const l2NormalizeFloat32 = (
    vec: Float32Array,
): Float32Array<ArrayBuffer> => {
    let sumSq = 0;
    for (const v of vec) {
        sumSq += v * v;
    }
    const invNorm = sumSq > 0 ? 1 / Math.sqrt(sumSq) : 1;
    const out = new Float32Array(vec.length);
    for (let i = 0; i < vec.length; i++) {
        out[i] = vec[i]! * invNorm;
    }
    return out;
};

const gemma2AspectRatioPreservingSize = (
    height: number,
    width: number,
    maxSoftTokens: number,
): { targetHeight: number; targetWidth: number; maxPatches: number } => {
    if (height <= 0 || width <= 0) {
        throw new Error(`Invalid image dimensions: ${width}x${height}`);
    }
    const maxPatches =
        maxSoftTokens * GEMMA2_POOLING_KERNEL * GEMMA2_POOLING_KERNEL;
    const totalPx = height * width;
    const targetPx = maxPatches * GEMMA2_PATCH_SIZE * GEMMA2_PATCH_SIZE;
    const factor = Math.sqrt(targetPx / totalPx);
    const idealHeight = factor * height;
    const idealWidth = factor * width;
    const sideMult = GEMMA2_POOLING_KERNEL * GEMMA2_PATCH_SIZE;

    let targetHeight = Math.floor(idealHeight / sideMult) * sideMult;
    let targetWidth = Math.floor(idealWidth / sideMult) * sideMult;

    if (targetHeight === 0 && targetWidth === 0) {
        throw new Error(
            `Resized Gemma2 image collapsed to 0x0 from ${width}x${height}`,
        );
    }

    const maxSideLength =
        Math.floor(
            maxPatches / (GEMMA2_POOLING_KERNEL * GEMMA2_POOLING_KERNEL),
        ) * sideMult;
    if (targetHeight === 0) {
        targetHeight = sideMult;
        targetWidth = Math.min(
            Math.floor(width / height) * sideMult,
            maxSideLength,
        );
    } else if (targetWidth === 0) {
        targetWidth = sideMult;
        targetHeight = Math.min(
            Math.floor(height / width) * sideMult,
            maxSideLength,
        );
    }

    return { targetHeight, targetWidth, maxPatches };
};

const cubicKernelWeight = (x: number): number => {
    const ax = Math.abs(x);
    if (ax < 1) {
        return (1.5 * ax - 2.5) * ax * ax + 1;
    }
    if (ax < 2) {
        return ((-0.5 * ax + 2.5) * ax - 4) * ax + 2;
    }
    return 0;
};

interface ResampleWeights {
    starts: Int32Array;
    counts: Int32Array;
    weights: Float32Array;
    stride: number;
}

const buildAntialiasedBicubicWeights = (
    srcSize: number,
    dstSize: number,
): ResampleWeights => {
    const scale = srcSize / dstSize;
    const filterScale = scale > 1 ? scale : 1;
    const support = 2 * filterScale;
    const stride = Math.ceil(support * 2) + 2;
    const starts = new Int32Array(dstSize);
    const counts = new Int32Array(dstSize);
    const weights = new Float32Array(dstSize * stride);

    for (let dstIdx = 0; dstIdx < dstSize; dstIdx++) {
        const center = (dstIdx + 0.5) * scale - 0.5;
        let xmin = Math.floor(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        let xmax = Math.ceil(center + support + 0.5);
        if (xmax > srcSize) xmax = srcSize;
        const count = Math.max(1, xmax - xmin);
        starts[dstIdx] = xmin;
        counts[dstIdx] = count;

        let weightSum = 0;
        const base = dstIdx * stride;
        for (let k = 0; k < count; k++) {
            const w = cubicKernelWeight((xmin + k - center) / filterScale);
            weights[base + k] = w;
            weightSum += w;
        }
        const inv = weightSum !== 0 ? 1 / weightSum : 1;
        for (let k = 0; k < count; k++) {
            weights[base + k] = weights[base + k]! * inv;
        }
    }

    return { starts, counts, weights, stride };
};

/**
 * Antialiased bicubic resize + 16x16 patchification matching EmbeddingGemma 2
 * SigLIP vision input preprocessing.
 */
export const preprocessGemma2ImageRgb = (
    rgb: Uint8Array,
    srcWidth: number,
    srcHeight: number,
    maxSoftTokens: number,
): {
    pixelValues: Float32Array;
    positionIds: BigInt64Array;
    maxPatches: number;
    numSoftTokens: number;
} => {
    const { targetHeight, targetWidth, maxPatches } =
        gemma2AspectRatioPreservingSize(srcHeight, srcWidth, maxSoftTokens);

    let resizedRgb: Uint8Array;
    if (targetWidth === srcWidth && targetHeight === srcHeight) {
        resizedRgb = rgb;
    } else {
        const horiz = buildAntialiasedBicubicWeights(srcWidth, targetWidth);
        const vert = buildAntialiasedBicubicWeights(srcHeight, targetHeight);
        const tmp = new Float32Array(srcHeight * targetWidth * 3);

        for (let y = 0; y < srcHeight; y++) {
            const srcRowOffset = y * srcWidth * 3;
            const tmpRowOffset = y * targetWidth * 3;
            for (let x = 0; x < targetWidth; x++) {
                const start = horiz.starts[x]!;
                const count = horiz.counts[x]!;
                const wBase = x * horiz.stride;
                let r = 0,
                    g = 0,
                    b = 0;
                for (let k = 0; k < count; k++) {
                    const w = horiz.weights[wBase + k]!;
                    const sIdx = srcRowOffset + (start + k) * 3;
                    r += rgb[sIdx]! * w;
                    g += rgb[sIdx + 1]! * w;
                    b += rgb[sIdx + 2]! * w;
                }
                const dIdx = tmpRowOffset + x * 3;
                tmp[dIdx] = r;
                tmp[dIdx + 1] = g;
                tmp[dIdx + 2] = b;
            }
        }

        resizedRgb = new Uint8Array(targetHeight * targetWidth * 3);
        for (let y = 0; y < targetHeight; y++) {
            const start = vert.starts[y]!;
            const count = vert.counts[y]!;
            const wBase = y * vert.stride;
            const dstRowOffset = y * targetWidth * 3;
            for (let x = 0; x < targetWidth; x++) {
                let r = 0,
                    g = 0,
                    b = 0;
                for (let k = 0; k < count; k++) {
                    const w = vert.weights[wBase + k]!;
                    const sIdx = ((start + k) * targetWidth + x) * 3;
                    r += tmp[sIdx]! * w;
                    g += tmp[sIdx + 1]! * w;
                    b += tmp[sIdx + 2]! * w;
                }
                const dIdx = dstRowOffset + x * 3;
                resizedRgb[dIdx] = Math.max(0, Math.min(255, Math.round(r)));
                resizedRgb[dIdx + 1] = Math.max(
                    0,
                    Math.min(255, Math.round(g)),
                );
                resizedRgb[dIdx + 2] = Math.max(
                    0,
                    Math.min(255, Math.round(b)),
                );
            }
        }
    }

    const patchesH = targetHeight / GEMMA2_PATCH_SIZE;
    const patchesW = targetWidth / GEMMA2_PATCH_SIZE;
    const activePatches = patchesH * patchesW;
    const numSoftTokens =
        activePatches / (GEMMA2_POOLING_KERNEL * GEMMA2_POOLING_KERNEL);
    const patchDim = GEMMA2_PATCH_SIZE * GEMMA2_PATCH_SIZE * 3;
    const pixelValues = new Float32Array(maxPatches * patchDim);
    const positionIds = new BigInt64Array(maxPatches * 2).fill(-1n);
    const inv255 = 1 / 255;

    for (let py = 0; py < patchesH; py++) {
        for (let px = 0; px < patchesW; px++) {
            const patchIdx = py * patchesW + px;
            positionIds[patchIdx * 2] = BigInt(px);
            positionIds[patchIdx * 2 + 1] = BigInt(py);
            const dstBase = patchIdx * patchDim;
            for (let dy = 0; dy < GEMMA2_PATCH_SIZE; dy++) {
                const imgY = py * GEMMA2_PATCH_SIZE + dy;
                for (let dx = 0; dx < GEMMA2_PATCH_SIZE; dx++) {
                    const imgX = px * GEMMA2_PATCH_SIZE + dx;
                    const srcPx = (imgY * targetWidth + imgX) * 3;
                    const dstPx = dstBase + (dy * GEMMA2_PATCH_SIZE + dx) * 3;
                    pixelValues[dstPx] = resizedRgb[srcPx]! * inv255;
                    pixelValues[dstPx + 1] = resizedRgb[srcPx + 1]! * inv255;
                    pixelValues[dstPx + 2] = resizedRgb[srcPx + 2]! * inv255;
                }
            }
        }
    }

    return { pixelValues, positionIds, maxPatches, numSoftTokens };
};
