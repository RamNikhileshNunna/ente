/**
 * @file ML related tasks. This code runs in a utility process.
 *
 * The ML runtime we use for inference is [ONNX](https://onnxruntime.ai). Models
 * for various tasks are not shipped with the app but are downloaded on demand.
 */

// See [Note: Using Electron APIs in UtilityProcess] about what we can and
// cannot import.

import { expose } from "comlink";
import { net } from "electron/main";
import { existsSync, statSync } from "fs";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import * as ort from "onnxruntime-node";
import { z } from "zod";
import log from "../log-worker";
import { messagePortMainEndpoint } from "../utils/comlink";
import { wait } from "../utils/common";
import { writeStream } from "../utils/stream";
import { fsStatMtime } from "./fs";

log.debugString("Started ML utility process");

process.on("uncaughtException", (e, origin) => log.error(origin, e));

process.parentPort.once("message", (e) => {
    // Initialize ourselves with the data we got from our parent.
    parseInitData(e.data);
    void cachedCLIPTextRuntime().catch((err: unknown) => {
        log.warn("Failed to pre-warm EmbeddingGemma 2 text runtime", err);
    });
    // Expose an instance of `ElectronMLWorker` on the port we got from our
    // parent.
    expose(
        {
            fsStatMtime,
            getCLIPRuntimeStatus,
            computeCLIPImageEmbedding,
            computeCLIPTextEmbeddingIfAvailable,
            detectFaces,
            computeFaceEmbeddings,
        },
        messagePortMainEndpoint(e.ports[0]!),
    );
});

/**
 * We cannot access Electron's {@link app} object within a utility process, so
 * we pass the value of `app.getPath("userData")` during initialization, and it
 * can be subsequently retrieved from here.
 */
let _userDataPath: string | undefined;

/** Equivalent to app.getPath("userData") */
const userDataPath = () => _userDataPath!;

const MLWorkerInitData = z.object({ userDataPath: z.string() });

const parseInitData = (data: unknown) => {
    _userDataPath = MLWorkerInitData.parse(data).userDataPath;
};

/**
 * Return a function that can be used to trigger a download of the specified
 * model, and the creating of an ONNX inference session initialized using it.
 *
 * Multiple parallel calls to the returned function are fine, it ensures that
 * the the model will be downloaded and the session created using it only once.
 * All pending calls to it meanwhile will just await on the same promise.
 *
 * And once the promise is resolved, the create ONNX inference session will be
 * cached, so subsequent calls to the returned function will just reuse the same
 * session.
 *
 * {@link makeCachedInferenceSession} can itself be called anytime, it doesn't
 * actively trigger a download until the returned function is called.
 *
 * @param modelName The name of the model to download.
 *
 * @param modelByteSize The size in bytes that we expect the model to have. If
 * the size of the downloaded model does not match the expected size, then we
 * will redownload it.
 *
 * @returns a function. calling that function returns a promise to an ONNX
 * session.
 */
const makeCachedInferenceSession = (
    modelName: string,
    modelByteSize: number,
    sessionOptions?: InferenceSessionOptions,
) => {
    let session: Promise<ort.InferenceSession> | undefined;

    const download = () =>
        modelPathDownloadingIfNeeded(modelName, modelByteSize);

    const createSession = (modelPath: string) =>
        createInferenceSession(modelPath, sessionOptions);

    const cachedInferenceSession = () =>
        (session ??= download().then(createSession));

    return cachedInferenceSession;
};

const ENTE_MODELS_BASE_URL = "https://models.ente.com";
const GEMMA2_MODEL_BASE_URL =
    "https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/main";

interface ModelAssetSpec {
    localRelativePath: string;
    downloadUrl: string;
    expectedByteSize: number;
}

const GEMMA2_TEXT_MODEL: ModelAssetSpec = {
    localRelativePath: path.join("embeddinggemma2", "model.onnx"),
    downloadUrl: `${GEMMA2_MODEL_BASE_URL}/onnx/model.onnx`,
    expectedByteSize: 421421,
};

const GEMMA2_TEXT_MODEL_DATA: ModelAssetSpec = {
    localRelativePath: path.join("embeddinggemma2", "model.onnx_data"),
    downloadUrl: `${GEMMA2_MODEL_BASE_URL}/onnx/model.onnx_data`,
    expectedByteSize: 1084170240,
};

const GEMMA2_VISION_MODEL: ModelAssetSpec = {
    localRelativePath: path.join("embeddinggemma2", "vision_encoder.onnx"),
    downloadUrl: `${GEMMA2_MODEL_BASE_URL}/onnx/vision_encoder.onnx`,
    expectedByteSize: 121253,
};

const GEMMA2_VISION_MODEL_DATA: ModelAssetSpec = {
    localRelativePath: path.join("embeddinggemma2", "vision_encoder.onnx_data"),
    downloadUrl: `${GEMMA2_MODEL_BASE_URL}/onnx/vision_encoder.onnx_data`,
    expectedByteSize: 671026176,
};

const GEMMA2_Q4_TEXT_MODEL: ModelAssetSpec = {
    localRelativePath: path.join("embeddinggemma2", "model_q4.onnx"),
    downloadUrl: `${GEMMA2_MODEL_BASE_URL}/onnx/model_q4.onnx`,
    expectedByteSize: 490742,
};

const GEMMA2_Q4_TEXT_MODEL_DATA: ModelAssetSpec = {
    localRelativePath: path.join("embeddinggemma2", "model_q4.onnx_data"),
    downloadUrl: `${GEMMA2_MODEL_BASE_URL}/onnx/model_q4.onnx_data`,
    expectedByteSize: 174028800,
};

const GEMMA2_TOKENIZER: ModelAssetSpec = {
    localRelativePath: path.join("embeddinggemma2", "tokenizer.json"),
    downloadUrl: `${GEMMA2_MODEL_BASE_URL}/tokenizer.json`,
    expectedByteSize: 32170510,
};

/**
 * Download the asset described by {@link spec} if missing or size-mismatched.
 */
const ensureAsset = async (spec: ModelAssetSpec): Promise<string> => {
    const assetPath = modelSavePath(spec.localRelativePath);

    if (!existsSync(assetPath)) {
        log.info(`ML asset not found (${spec.localRelativePath}), downloading`);
        await downloadModel(
            assetPath,
            spec.downloadUrl,
            spec.localRelativePath,
        );
    } else {
        const size = (await fs.stat(assetPath)).size;
        if (size !== spec.expectedByteSize) {
            log.error(
                `The size ${size} of asset ${spec.localRelativePath} does not match expected ${spec.expectedByteSize}, downloading again`,
            );
            await downloadModel(
                assetPath,
                spec.downloadUrl,
                spec.localRelativePath,
            );
        }
    }

    return assetPath;
};

/**
 * Download the model named {@link modelName} if we don't already have it.
 *
 * Also verify that the size of the model we get matches {@link expectedByteSize}
 * (if not, redownload it).
 *
 * @returns the path to the model on the local machine.
 */
const modelPathDownloadingIfNeeded = async (
    modelName: string,
    expectedByteSize: number,
) => {
    await cleanupOldModelsIfNeeded();
    return ensureAsset({
        localRelativePath: modelName,
        downloadUrl: `${ENTE_MODELS_BASE_URL}/${modelName}`,
        expectedByteSize,
    });
};

/**
 * Cleanup old models.
 *
 * This code runs whenever we need to download a new model, which usually
 * happens when we update a model, so this is a great time to go through the
 * list of previously existent but now unused models, and delete them if they
 * exist to clean up the user's disk space.
 */
const cleanupOldModelsIfNeeded = async () => {
    const oldModelNames = [
        "clip-image-vit-32-float32.onnx",
        "clip-text-vit-32-uint8.onnx",
        "mobileclip_s2_image.onnx",
        "mobileclip_s2_image_opset18_rgba_sim.onnx",
        "mobileclip_s2_image_opset18_rgba_opt.onnx",
        "mobileclip_s2_text_int32.onnx",
        "mobileclip_s2_text_opset18_quant.onnx",
        path.join("embeddinggemma2", "vision_encoder_q4.onnx"),
        path.join("embeddinggemma2", "vision_encoder_q4.onnx_data"),
        "yolov5s_face_640_640_dynamic.onnx",
        "yolov5s_face_opset18_rgba_opt.onnx",
    ];

    for (const modelName of oldModelNames) {
        const modelPath = modelSavePath(modelName);
        if (existsSync(modelPath)) {
            log.info(`Removing unused ML model at ${modelPath}`);
            await fs.rm(modelPath);
        }
    }
};

/** Return the path where the given {@link modelName} is meant to be saved */
const modelSavePath = (modelName: string) =>
    path.join(userDataPath(), "models", modelName);

const downloadModel = async (
    saveLocation: string,
    url: string,
    displayName: string,
) => {
    // `mkdir -p` the directory where we want to save the model.
    const saveDir = path.dirname(saveLocation);
    await fs.mkdir(saveDir, { recursive: true });
    // Download into a temporary file then rename atomically on completion.
    log.info(`Downloading ML model ${displayName}`);
    const res = await net.fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
    const body = res.body;
    if (!body) throw new Error(`Received a null response for ${url}`);
    const tmpLocation = `${saveLocation}.tmp`;
    await writeStream(tmpLocation, body);
    await fs.rename(tmpLocation, saveLocation);
    log.info(`Downloaded ML model ${displayName}`);
};

const hasValidLocalAsset = (spec: ModelAssetSpec): boolean => {
    const assetPath = modelSavePath(spec.localRelativePath);
    if (!existsSync(assetPath)) return false;
    try {
        return statSync(assetPath).size === spec.expectedByteSize;
    } catch {
        return false;
    }
};

const areCLIPTextAssetsReadyLocally = (): boolean =>
    hasValidLocalAsset(GEMMA2_TEXT_MODEL) &&
    hasValidLocalAsset(GEMMA2_TEXT_MODEL_DATA) &&
    hasValidLocalAsset(GEMMA2_TOKENIZER);

const areCLIPQ4TextAssetsReadyLocally = (): boolean =>
    hasValidLocalAsset(GEMMA2_Q4_TEXT_MODEL) &&
    hasValidLocalAsset(GEMMA2_Q4_TEXT_MODEL_DATA) &&
    hasValidLocalAsset(GEMMA2_TOKENIZER);

interface InferenceSessionOptions {
    preferCuda?: boolean;
    cpuThreads?: number;
}

interface ActiveInferenceSession {
    session: ort.InferenceSession;
    device: "cuda" | "cpu";
}

const interactiveCpuThreads = () =>
    Math.min(8, Math.max(2, Math.floor(os.cpus().length / 2)));

/**
 * Create an ONNX {@link InferenceSession}, preferring CUDA when available and
 * falling back cleanly to CPU.
 */
const createInferenceSessionWithDevice = async (
    modelPath: string,
    { preferCuda = true, cpuThreads = 1 }: InferenceSessionOptions = {},
): Promise<ActiveInferenceSession> => {
    const modelLabel = path.basename(modelPath);
    if (preferCuda && process.env.ENTE_DISABLE_CUDA !== "1") {
        try {
            const session = await ort.InferenceSession.create(modelPath, {
                executionProviders: ["cuda"],
                logSeverityLevel: 3,
            });
            log.info(`ONNX CUDA session active for ${modelLabel}`);
            return { session, device: "cuda" };
        } catch (err) {
            log.warn(
                `CUDA ONNX session unavailable for ${modelLabel}, falling back to CPU`,
                err,
            );
        }
    }

    const session = await ort.InferenceSession.create(modelPath, {
        executionProviders: ["cpu"],
        intraOpNumThreads: cpuThreads,
        enableCpuMemArena: cpuThreads > 1,
        logSeverityLevel: 3,
    });
    log.info(`ONNX CPU session active for ${modelLabel} (${cpuThreads} threads)`);
    return { session, device: "cpu" };
};

const createInferenceSession = async (
    modelPath: string,
    options?: InferenceSessionOptions,
): Promise<ort.InferenceSession> =>
    (await createInferenceSessionWithDevice(modelPath, options)).session;

const GEMMA2_PATCH_SIZE = 16;
const GEMMA2_POOLING_KERNEL = 3;
const GEMMA2_SOFT_TOKEN_BUDGETS_CUDA = [1120, 560, 280] as const;
const GEMMA2_SOFT_TOKEN_BUDGET_CPU = 280;
const BOI_TOKEN_ID = 255999n;
const IMAGE_TOKEN_ID = 258880n;
const EOI_TOKEN_ID = 258882n;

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
 * Resize RGBA bytes to normalized [0, 1] RGB tensor patches matching
 * Google EmbeddingGemma 2 (`Gemma4ImageProcessor`, PIL BICUBIC + antialias).
 */
export const preprocessGemma2Image = (
    rgba: Uint8ClampedArray,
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
        resizedRgb = new Uint8Array(targetWidth * targetHeight * 3);
        for (let i = 0, p = 0; p < targetWidth * targetHeight; p++, i += 4) {
            const d = p * 3;
            resizedRgb[d] = rgba[i]!;
            resizedRgb[d + 1] = rgba[i + 1]!;
            resizedRgb[d + 2] = rgba[i + 2]!;
        }
    } else {
        const horiz = buildAntialiasedBicubicWeights(srcWidth, targetWidth);
        const vert = buildAntialiasedBicubicWeights(srcHeight, targetHeight);
        const tmp = new Float32Array(srcHeight * targetWidth * 3);

        for (let y = 0; y < srcHeight; y++) {
            const srcRowOffset = y * srcWidth * 4;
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
                    const sIdx = srcRowOffset + (start + k) * 4;
                    r += rgba[sIdx]! * w;
                    g += rgba[sIdx + 1]! * w;
                    b += rgba[sIdx + 2]! * w;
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

interface CLIPImageRuntime {
    visionSession: ort.InferenceSession;
    visionDevice: "cuda" | "cpu";
    modelSession: ort.InferenceSession;
    modelDevice: "cuda" | "cpu";
}

let _clipImageRuntimePromise: Promise<CLIPImageRuntime> | undefined;
let _clipImageInferenceQueue: Promise<unknown> = Promise.resolve();
let _cudaSoftTokenBudgetIndex = 0;
let _lastVisionDevice: "cuda" | "cpu" | undefined;
let _lastTextDevice: "cuda" | "cpu" | undefined;
let _lastTextPrecision: "FP32" | "Q4" = "FP32";
let _lastImageMs: number | undefined;
let _lastTextMs: number | undefined;

export const getCLIPRuntimeStatus = async () => {
    const softTokens =
        _lastVisionDevice === "cpu" || _lastTextDevice === "cpu"
            ? GEMMA2_SOFT_TOKEN_BUDGET_CPU
            : (GEMMA2_SOFT_TOKEN_BUDGETS_CUDA[_cudaSoftTokenBudgetIndex] ??
              GEMMA2_SOFT_TOKEN_BUDGET_CPU);
    return {
        model: `EmbeddingGemma 2 (${_lastTextPrecision})`,
        textDevice: _lastTextDevice ?? "loading",
        visionDevice: _lastVisionDevice ?? _lastTextDevice ?? "idle",
        softTokens,
        lastImageMs: _lastImageMs,
        lastTextMs: _lastTextMs,
    };
};

const cachedCLIPImageRuntime = (): Promise<CLIPImageRuntime> =>
    (_clipImageRuntimePromise ??= (async () => {
        await cleanupOldModelsIfNeeded();
        const [visionPath, , textRuntime] = await Promise.all([
            ensureAsset(GEMMA2_VISION_MODEL),
            ensureAsset(GEMMA2_VISION_MODEL_DATA),
            cachedCLIPTextRuntime(),
        ]);
        const vision = await createInferenceSessionWithDevice(visionPath, {
            preferCuda: true,
            cpuThreads: interactiveCpuThreads(),
        });
        return {
            visionSession: vision.session,
            visionDevice: vision.device,
            modelSession: textRuntime.session,
            modelDevice: textRuntime.device,
        };
    })().catch((e: unknown) => {
        _clipImageRuntimePromise = undefined;
        throw e;
    }));

const isCudaOomError = (error: unknown): boolean => {
    const msg = error instanceof Error ? error.message : String(error);
    return (
        msg.includes("BFCArena") ||
        msg.includes("out of memory") ||
        msg.includes("AllocateRawInternal")
    );
};

const enqueueCLIPImageInference = <T>(task: () => Promise<T>): Promise<T> => {
    const next = _clipImageInferenceQueue.then(task, task);
    _clipImageInferenceQueue = next.catch(() => {});
    return next;
};

/**
 * Compute full-precision (FP32) EmbeddingGemma 2 image embeddings on GPU (CUDA)
 * or CPU fallback.
 */
export const computeCLIPImageEmbedding = async (
    input: Uint8ClampedArray,
    inputShape: number[],
): Promise<Float32Array> => {
    const height = inputShape[0] ?? 0;
    const width = inputShape[1] ?? 0;
    const channels = inputShape[2] ?? 0;
    if (channels !== 4 || height <= 0 || width <= 0) {
        throw new Error(
            `Expected [H, W, 4] RGBA input for CLIP image embedding, got ${JSON.stringify(inputShape)}`,
        );
    }

    return enqueueCLIPImageInference(async () => {
        const runtime = await cachedCLIPImageRuntime();
        const useCuda =
            runtime.visionDevice === "cuda" && runtime.modelDevice === "cuda";
        const budgets = useCuda
            ? GEMMA2_SOFT_TOKEN_BUDGETS_CUDA.slice(_cudaSoftTokenBudgetIndex)
            : [GEMMA2_SOFT_TOKEN_BUDGET_CPU];
        const emptyFeatures = new Float32Array(0);
        const emptyTensor = new ort.Tensor("float32", emptyFeatures, [0, 512]);

        let lastError: unknown;
        for (let b = 0; b < budgets.length; b++) {
            const maxSoftTokens = budgets[b]!;
            const { pixelValues, positionIds, maxPatches } =
                preprocessGemma2Image(input, width, height, maxSoftTokens);
            const t = Date.now();
            try {
                const visionOut = await runtime.visionSession.run({
                    pixel_values: new ort.Tensor("float32", pixelValues, [
                        1,
                        maxPatches,
                        768,
                    ]),
                    pixel_position_ids: new ort.Tensor("int64", positionIds, [
                        1,
                        maxPatches,
                        2,
                    ]),
                });
                const imageFeatures =
                    visionOut.image_features ?? Object.values(visionOut)[0];
                if (!imageFeatures) {
                    throw new Error(
                        "EmbeddingGemma 2 vision encoder produced no output tensor",
                    );
                }
                const numTokens = imageFeatures.dims[0] ?? 0;
                const inputIds = new BigInt64Array(numTokens + 4);
                inputIds[0] = BigInt(BOS_TOKEN_ID);
                inputIds[1] = BOI_TOKEN_ID;
                inputIds.fill(IMAGE_TOKEN_ID, 2, 2 + numTokens);
                inputIds[2 + numTokens] = EOI_TOKEN_ID;
                inputIds[3 + numTokens] = BigInt(EOS_TOKEN_ID);
                const attentionMask = new BigInt64Array(inputIds.length).fill(
                    1n,
                );

                const modelOut = await runtime.modelSession.run({
                    input_ids: new ort.Tensor("int64", inputIds, [
                        1,
                        inputIds.length,
                    ]),
                    attention_mask: new ort.Tensor("int64", attentionMask, [
                        1,
                        inputIds.length,
                    ]),
                    image_features: imageFeatures,
                    video_features: emptyTensor,
                    audio_features: emptyTensor,
                });
                const outputTensor =
                    modelOut.sentence_embedding ?? Object.values(modelOut)[0];
                if (!outputTensor) {
                    throw new Error(
                        "EmbeddingGemma 2 session produced no output tensor",
                    );
                }
                const elapsedMs = Date.now() - t;
                _lastVisionDevice = runtime.visionDevice;
                _lastImageMs = elapsedMs;
                log.debugString(
                    `ONNX/EmbeddingGemma2 FP32 image (${maxSoftTokens} tokens, ${runtime.visionDevice}) took ${elapsedMs} ms`,
                );
                return l2NormalizeFloat32(outputTensor.data as Float32Array);
            } catch (err) {
                lastError = err;
                if (useCuda && isCudaOomError(err) && b + 1 < budgets.length) {
                    _cudaSoftTokenBudgetIndex = Math.min(
                        GEMMA2_SOFT_TOKEN_BUDGETS_CUDA.length - 1,
                        _cudaSoftTokenBudgetIndex + 1,
                    );
                    log.warn(
                        `Reducing EmbeddingGemma 2 CUDA soft tokens after allocation failure to ${budgets[b + 1]}`,
                    );
                    continue;
                }
                throw err;
            }
        }

        throw lastError instanceof Error
            ? lastError
            : new Error("Failed to compute EmbeddingGemma 2 image embedding");
    });
};

const BOS_TOKEN_ID = 2;
const EOS_TOKEN_ID = 1;
const QUERY_PREFIX = "task: search result | query: ";

const formatGemma2SearchQuery = (query: string) =>
    query.startsWith("task:") ? query : `${QUERY_PREFIX}${query}`;

class Gemma2Tokenizer {
    private readonly vocab: Map<string, number>;
    private readonly merges: Map<string, Map<string, number>>;
    private readonly cache = new Map<string, number[]>();
    private readonly unkId: number;

    private constructor(
        vocab: Map<string, number>,
        merges: Map<string, Map<string, number>>,
        unkId: number,
    ) {
        this.vocab = vocab;
        this.merges = merges;
        this.unkId = unkId;
    }

    static async fromTokenizerJsonPath(
        filePath: string,
    ): Promise<Gemma2Tokenizer> {
        const raw = await fs.readFile(filePath, "utf8");
        const parsed = JSON.parse(raw) as
            | {
                  model?: {
                      vocab?: Record<string, number>;
                      merges?: [string, string][];
                  };
              }
            | null
            | undefined;
        const rawVocab = parsed?.model?.vocab;
        const rawMerges = parsed?.model?.merges;
        if (!rawVocab || !Array.isArray(rawMerges) || rawMerges.length === 0) {
            throw new Error(
                "Invalid EmbeddingGemma 2 tokenizer.json: missing vocab or merges",
            );
        }

        const vocab = new Map<string, number>(Object.entries(rawVocab));
        if (vocab.size === 0) {
            throw new Error(
                "Invalid EmbeddingGemma 2 tokenizer.json: empty vocab",
            );
        }

        const merges = new Map<string, Map<string, number>>();
        for (let rank = 0; rank < rawMerges.length; rank++) {
            const pair = rawMerges[rank]!;
            const first = pair[0];
            const second = pair[1];
            let secondMap = merges.get(first);
            if (!secondMap) {
                secondMap = new Map<string, number>();
                merges.set(first, secondMap);
            }
            secondMap.set(second, rank);
        }

        const unkId = vocab.get("<unk>") ?? 3;
        return new Gemma2Tokenizer(vocab, merges, unkId);
    }

    tokenize(text: string): number[] {
        const ids: number[] = [BOS_TOKEN_ID];
        if (text.length > 0) {
            const cached = this.cache.get(text);
            if (cached) {
                ids.push(...cached);
            } else {
                const encoded = this.encodeBpe(text);
                if (this.cache.size > 1024) {
                    this.cache.clear();
                }
                this.cache.set(text, encoded);
                ids.push(...encoded);
            }
        }
        ids.push(EOS_TOKEN_ID);
        return ids;
    }

    private encodeBpe(text: string): number[] {
        const normalized = text.replace(/ /g, "\u2581");
        let symbols: string[] = [];

        for (const ch of normalized) {
            if (this.vocab.has(ch)) {
                symbols.push(ch);
            } else {
                const utf8Bytes = Buffer.from(ch, "utf8");
                for (const b of utf8Bytes) {
                    symbols.push(
                        `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`,
                    );
                }
            }
        }

        while (symbols.length > 1) {
            let bestRank: number | undefined;
            let bestFirst: string | undefined;
            let bestSecond: string | undefined;

            for (let i = 0; i < symbols.length - 1; i++) {
                const first = symbols[i]!;
                const second = symbols[i + 1]!;
                const rank = this.merges.get(first)?.get(second);
                if (
                    rank !== undefined &&
                    (bestRank === undefined || rank < bestRank)
                ) {
                    bestRank = rank;
                    bestFirst = first;
                    bestSecond = second;
                }
            }

            if (bestFirst === undefined || bestSecond === undefined) {
                break;
            }

            const nextSymbols: string[] = [];
            let i = 0;
            while (i < symbols.length) {
                if (
                    i + 1 < symbols.length &&
                    symbols[i] === bestFirst &&
                    symbols[i + 1] === bestSecond
                ) {
                    nextSymbols.push(bestFirst + bestSecond);
                    i += 2;
                } else {
                    nextSymbols.push(symbols[i]!);
                    i += 1;
                }
            }
            symbols = nextSymbols;
        }

        return symbols.map((sym) => this.vocab.get(sym) ?? this.unkId);
    }
}

interface CLIPTextRuntime {
    session: ort.InferenceSession;
    device: "cuda" | "cpu";
    tokenizer: Gemma2Tokenizer;
}

let _clipTextRuntimePromise: Promise<CLIPTextRuntime> | undefined;
let _clipQ4TextRuntimePromise: Promise<CLIPTextRuntime> | undefined;

const cachedCLIPTextRuntime = (): Promise<CLIPTextRuntime> =>
    (_clipTextRuntimePromise ??= (async () => {
        await cleanupOldModelsIfNeeded();
        const [modelPath, , tokenizerPath] = await Promise.all([
            ensureAsset(GEMMA2_TEXT_MODEL),
            ensureAsset(GEMMA2_TEXT_MODEL_DATA),
            ensureAsset(GEMMA2_TOKENIZER),
        ]);
        const [active, tokenizer] = await Promise.all([
            createInferenceSessionWithDevice(modelPath, {
                preferCuda: true,
                cpuThreads: interactiveCpuThreads(),
            }),
            Gemma2Tokenizer.fromTokenizerJsonPath(tokenizerPath),
        ]);
        _lastTextDevice = active.device;
        _lastTextPrecision = "FP32";
        return {
            session: active.session,
            device: active.device,
            tokenizer,
        };
    })().catch((e: unknown) => {
        _clipTextRuntimePromise = undefined;
        throw e;
    }));

const cachedCLIPQ4TextRuntime = (): Promise<CLIPTextRuntime> =>
    (_clipQ4TextRuntimePromise ??= (async () => {
        const modelPath = modelSavePath(GEMMA2_Q4_TEXT_MODEL.localRelativePath);
        const tokenizerPath = modelSavePath(GEMMA2_TOKENIZER.localRelativePath);
        const [active, tokenizer] = await Promise.all([
            createInferenceSessionWithDevice(modelPath, {
                preferCuda: true,
                cpuThreads: interactiveCpuThreads(),
            }),
            Gemma2Tokenizer.fromTokenizerJsonPath(tokenizerPath),
        ]);
        _lastTextDevice = active.device;
        _lastTextPrecision = "FP32";
        return {
            session: active.session,
            device: active.device,
            tokenizer,
        };
    })().catch((e: unknown) => {
        _clipQ4TextRuntimePromise = undefined;
        throw e;
    }));

const l2NormalizeFloat32 = (vec: Float32Array): Float32Array => {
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

/**
 * Compute text search query embeddings using ONNX Runtime with Google
 * EmbeddingGemma 2 ONNX Q4 (768-dim).
 */
export const computeCLIPTextEmbeddingIfAvailable = async (text: string) => {
    const runtime = areCLIPTextAssetsReadyLocally()
        ? await cachedCLIPTextRuntime()
        : await Promise.race([
              cachedCLIPTextRuntime(),
              wait(50).then(() => 1 as const),
          ]);

    let activeRuntime: CLIPTextRuntime | undefined =
        typeof runtime === "number" ? undefined : runtime;

    // If FP32 weights are still downloading on a slow connection, serve text
    // search immediately from local Q4 weights if present instead of blocking.
    if (!activeRuntime && areCLIPQ4TextAssetsReadyLocally()) {
        activeRuntime = await cachedCLIPQ4TextRuntime();
        _lastTextPrecision = "Q4";
        _lastTextDevice = activeRuntime.device;
    }

    // Don't wait for an active download to complete.
    if (!activeRuntime) {
        log.info(
            "Ignoring CLIP text embedding request because EmbeddingGemma 2 download is pending",
        );
        return undefined;
    }

    const { session, tokenizer } = activeRuntime;
    _lastTextDevice = activeRuntime.device;
    const formatted = formatGemma2SearchQuery(text);
    const tokenIds = tokenizer.tokenize(formatted);
    const seqLen = tokenIds.length;
    const inputIds = BigInt64Array.from(tokenIds, (id) => BigInt(id));
    const attentionMask = new BigInt64Array(seqLen).fill(1n);
    const emptyFeatures = new Float32Array(0);

    const feeds = {
        input_ids: new ort.Tensor("int64", inputIds, [1, seqLen]),
        attention_mask: new ort.Tensor("int64", attentionMask, [1, seqLen]),
        image_features: new ort.Tensor("float32", emptyFeatures, [0, 512]),
        video_features: new ort.Tensor("float32", emptyFeatures, [0, 512]),
        audio_features: new ort.Tensor("float32", emptyFeatures, [0, 512]),
    };

    const t = Date.now();
    const results = await session.run(feeds);
    const elapsedMs = Date.now() - t;
    _lastTextMs = elapsedMs;
    log.debugString(`ONNX/EmbeddingGemma2 text embedding took ${elapsedMs} ms`);
    const outputTensor =
        results.sentence_embedding ?? Object.values(results)[0];
    if (!outputTensor) {
        throw new Error("EmbeddingGemma 2 session produced no output tensor");
    }
    return l2NormalizeFloat32(outputTensor.data as Float32Array);
};

const cachedFaceDetectionSession = makeCachedInferenceSession(
    "yolov5s_face_opset18_rgba_opt_nosplits.onnx",
    28952651 /* 29 MB */,
);

/**
 * Face detection with the YOLO model and ONNX runtime.
 */
export const detectFaces = async (
    input: Uint8ClampedArray,
    inputShape: number[],
) => {
    const session = await cachedFaceDetectionSession();
    const inputArray = new Uint8Array(input.buffer);
    const feeds = { input: new ort.Tensor("uint8", inputArray, inputShape) };
    const t = Date.now();
    const results = await session.run(feeds);
    log.debugString(`ONNX/YOLO face detection took ${Date.now() - t} ms`);
    return results.output!.data;
};

const cachedFaceEmbeddingSession = makeCachedInferenceSession(
    "mobilefacenet_opset15.onnx",
    5286998 /* 5 MB */,
);

/**
 * Face embedding with the MobileFaceNet model and ONNX runtime.
 */
export const computeFaceEmbeddings = async (input: Float32Array) => {
    // Dimension of each face (alias)
    const mobileFaceNetFaceSize = 112;
    // Smaller alias
    const z = mobileFaceNetFaceSize;
    // Size of each face's data in the batch
    const n = Math.round(input.length / (z * z * 3));
    const inputTensor = new ort.Tensor("float32", input, [n, z, z, 3]);

    const session = await cachedFaceEmbeddingSession();
    const feeds = { img_inputs: inputTensor };
    const t = Date.now();
    const results = await session.run(feeds);
    log.debugString(`ONNX/MFNT face embedding took ${Date.now() - t} ms`);
    /* Need these model specific casts to extract and type the result */
    return (results.embeddings as unknown as Record<string, unknown>)
        .cpuData as Float32Array;
};
