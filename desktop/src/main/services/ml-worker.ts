import { expose } from "comlink";
import { net } from "electron/main";
import { existsSync, statSync } from "fs";
import { fork, type ChildProcess } from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";
import * as ort from "onnxruntime-node";
import { z } from "zod";
import log from "../log-worker";
import { messagePortMainEndpoint } from "../utils/comlink";
import { wait } from "../utils/common";
import { writeStream } from "../utils/stream";
import type {
    ClipImageWorkerRequest,
    EncodeImageWorkerResponse,
} from "./ml-clip-cuda-worker";
import {
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    GEMMA2_SOFT_TOKEN_BUDGET_CPU,
    GEMMA2_SOFT_TOKEN_BUDGETS_CUDA,
    createInferenceSessionWithDevice,
    interactiveCpuThreads,
    l2NormalizeFloat32,
} from "./ml-gemma2-common";
import { fsStatMtime } from "./fs";

// require(paths.addon) loads this module; the import supplies only its types.
import type * as MLNativeModule from "../../../rust-bindings";
import type { MLNativePaths } from "./ml-native";

log.debugString("Started ML utility process");

process.on("uncaughtException", (e, origin) => log.error(origin, e));

process.parentPort.once("message", (e) => {
    const { mlNativePaths } = parseInitData(e.data);
    loadMLNative(mlNativePaths);

    expose(
        {
            fsStatMtime,
            getCLIPRuntimeStatus,
            analyzeImage,
            releaseMLRuntime,
            computeCLIPTextEmbeddingIfAvailable,
        },
        messagePortMainEndpoint(e.ports[0]!),
    );
});

let _userDataPath: string | undefined;

const userDataPath = () => _userDataPath!;

const MLWorkerInitData = z.object({
    userDataPath: z.string(),
    mlNativePaths: z.object({
        addon: z.string(),
        onnxRuntimeLibrary: z.string(),
    }),
});

const parseInitData = (data: unknown) => {
    const initData = MLWorkerInitData.parse(data);
    _userDataPath = initData.userDataPath;
    return initData;
};

type MLNative = typeof MLNativeModule;

let _native: MLNative | undefined;
let _assetStore: MLNativeModule.AssetStore | undefined;
let _nativeLoadError: string | undefined;

const loadMLNative = (paths: MLNativePaths) => {
    try {
        // eslint-disable-next-line @typescript-eslint/no-require-imports
        const native = require(paths.addon) as MLNative;
        native.initLogging(logRustEntry);
        native.initOrt(paths.onnxRuntimeLibrary);
        // Enables WebGPU where supported; macOS continues to use CoreML.
        native.setMlExecutionConfig(true);
        _assetStore = new native.AssetStore(
            path.join(userDataPath(), "assets"),
            path.join(userDataPath(), "models"),
        );
        _native = native;
    } catch (e) {
        _nativeLoadError = e instanceof Error ? e.message : String(e);
        log.error(`Failed to load ML addon at ${paths.addon}`, e);
    }
};

const logRustEntry = (level: string, target: string, message: string) => {
    const line = `[rust][${target}] ${message}`;
    switch (level) {
        case "ERROR":
            log.error(line);
            break;
        case "WARN":
            log.warn(line);
            break;
        case "INFO":
            log.info(line);
            break;
    }
};

const mlNative = () => {
    if (_native) return _native;
    throw mlInitError(`ML is unavailable: ${_nativeLoadError ?? "not loaded"}`);
};

const assetStore = () => {
    if (_assetStore) return _assetStore;
    throw mlInitError(
        `ML is unavailable: ${_nativeLoadError ?? "asset store not loaded"}`,
    );
};

const mlInitError = (message: string) => {
    const error = new Error(message);
    error.name = "ml_init";
    return error;
};

const _indexingModelPaths = new Map<
    number,
    Promise<MLNativeModule.ModelPaths>
>();

const indexingModelPaths = (
    runFaces: boolean,
    runClip: boolean,
    runPets: boolean,
) => {
    const key =
        Number(runFaces) | (Number(runClip) << 1) | (Number(runPets) << 2);
    let promise = _indexingModelPaths.get(key);
    if (!promise) {
        promise = assetStore()
            .indexingModelPaths(runFaces, runClip, runPets)
            .catch((e: unknown) => {
                _indexingModelPaths.delete(key);
                throw e;
            });
        _indexingModelPaths.set(key, promise);
    }
    return promise;
};

let _preparedRuntimeKey: string | undefined;

const ensureMLRuntime = (
    native: MLNative,
    modelPaths: MLNativeModule.ModelPaths,
) => {
    const key = JSON.stringify(modelPaths);
    if (_preparedRuntimeKey == key) return;
    native.initMlRuntime(modelPaths);
    _preparedRuntimeKey = key;
};

const CLIP_IMAGE_IDLE_RELEASE_MS = 15_000;
const TEXT_RUNTIME_IDLE_RELEASE_MS = 30_000;
const NATIVE_IDLE_RELEASE_MS = 15_000;

let _nativeIdleTimer: ReturnType<typeof setTimeout> | undefined;

const scheduleNativeIdleRelease = () => {
    if (_nativeIdleTimer) clearTimeout(_nativeIdleTimer);
    _nativeIdleTimer = setTimeout(() => {
        _nativeIdleTimer = undefined;
        if (_native) {
            _native.releaseMlRuntime();
            _preparedRuntimeKey = undefined;
        }
    }, NATIVE_IDLE_RELEASE_MS);
    _nativeIdleTimer.unref?.();
};

export const releaseMLRuntime = async () => {
    if (_nativeIdleTimer) {
        clearTimeout(_nativeIdleTimer);
        _nativeIdleTimer = undefined;
    }
    if (_native) {
        _native.releaseMlRuntime();
        _preparedRuntimeKey = undefined;
    }
    await Promise.all([releaseClipImageWorker(), releaseTextRuntimes()]);
};

export interface MLWorkerAnalyzeImageRequest {
    fileID: number;
    bytes: Uint8Array;
    runFaces: boolean;
    runClip: boolean;
    runPets: boolean;
    generateFaceCrops: boolean;
}

const emptyModelPaths = (): MLNativeModule.ModelPaths => ({
    faceDetection: "",
    faceEmbedding: "",
    clipImage: "",
    clipText: "",
    petFaceDetection: "",
    petFaceEmbeddingDog: "",
    petFaceEmbeddingCat: "",
    petBodyDetection: "",
    petBodyEmbeddingDog: "",
    petBodyEmbeddingCat: "",
});

export const analyzeImage = async (req: MLWorkerAnalyzeImageRequest) => {
    const native = mlNative();
    const imageBytes = uint8ArrayToBuffer(req.bytes);

    let nativeResult: MLNativeModule.AnalyzeImageResult | undefined;
    if (req.runFaces || req.runPets) {
        if (_nativeIdleTimer) {
            clearTimeout(_nativeIdleTimer);
            _nativeIdleTimer = undefined;
        }
        const modelPaths = await indexingModelPaths(
            req.runFaces,
            false,
            req.runPets,
        );
        ensureMLRuntime(native, modelPaths);
        nativeResult = await native.analyzeImage({
            fileId: req.fileID,
            imageBytes,
            runFaces: req.runFaces,
            runClip: false,
            runPets: req.runPets,
            generateFaceCrops: req.generateFaceCrops,
            modelPaths,
        });
        scheduleNativeIdleRelease();
    } else if (!req.runClip) {
        const modelPaths = emptyModelPaths();
        return {
            fileId: req.fileID,
            decodedImageSize: { width: 0, height: 0 },
            usedCoreml: false,
            usedWebgpu: false,
            modelPaths,
        };
    }

    let clip: { embedding: Float32Array<ArrayBuffer> } | undefined;
    let decodedSize = nativeResult?.decodedImageSize;
    if (req.runClip) {
        let decoded: MLNativeModule.DecodedImageRgb;
        try {
            decoded = native.decodeImageRgb(imageBytes);
        } catch (err) {
            const msg = err instanceof Error ? err.message : String(err);
            const error = new Error(msg);
            error.name = "ml_decode";
            throw error;
        }
        decodedSize ??= { width: decoded.width, height: decoded.height };
        const embedding = await computeGemma2ImageEmbeddingRgb(
            new Uint8Array(
                decoded.rgb.buffer,
                decoded.rgb.byteOffset,
                decoded.rgb.byteLength,
            ),
            decoded.width,
            decoded.height,
        );
        clip = { embedding };
    }

    return {
        fileId: nativeResult?.fileId ?? req.fileID,
        decodedImageSize: decodedSize ?? { width: 0, height: 0 },
        faces: nativeResult?.faces,
        faceCrops: nativeResult?.faceCrops,
        clip,
        petFaces: nativeResult?.petFaces,
        petBodies: nativeResult?.petBodies,
        usedCoreml: nativeResult?.usedCoreml ?? false,
        usedWebgpu: nativeResult?.usedWebgpu ?? false,
    };
};

// Buffer.from(bytes) would copy the image.
const uint8ArrayToBuffer = (bytes: Uint8Array) =>
    Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);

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

const modelSavePath = (modelName: string) =>
    path.join(userDataPath(), "models", modelName);

const downloadModel = async (
    saveLocation: string,
    url: string,
    displayName: string,
) => {
    const saveDir = path.dirname(saveLocation);
    await fs.mkdir(saveDir, { recursive: true });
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

const cleanupOldGemmaAssetsIfNeeded = async () => {
    for (const stale of [
        path.join("embeddinggemma2", "vision_encoder_q4.onnx"),
        path.join("embeddinggemma2", "vision_encoder_q4.onnx_data"),
    ]) {
        const p = modelSavePath(stale);
        if (existsSync(p)) {
            await fs.rm(p, { force: true });
        }
    }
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

const QUERY_PREFIX = "task: search result | query: ";

const ortLogger = {
    info: (msg: string) => log.info(msg),
    warn: (msg: string, err?: unknown) => log.warn(msg, err),
};

interface PendingImageEncode {
    resolve: (res: EncodeImageWorkerResponse) => void;
    reject: (err: Error) => void;
}

let _clipImageChild: ChildProcess | undefined;
let _clipImagePending = new Map<number, PendingImageEncode>();
let _clipImageNextReqId = 1;
let _clipImageIdleTimer: ReturnType<typeof setTimeout> | undefined;
let _clipImageInferenceQueue: Promise<unknown> = Promise.resolve();
let _cudaSoftTokenBudgetIndex = 0;
let _lastVisionDevice: "cuda" | "cpu" | undefined;
let _lastTextPrecision: "FP32" | "Q4" = "FP32";
let _lastImageMs: number | undefined;
let _lastTextMs: number | undefined;

export const getCLIPRuntimeStatus = async () => {
    const softTokens =
        _lastVisionDevice === "cpu"
            ? GEMMA2_SOFT_TOKEN_BUDGET_CPU
            : (GEMMA2_SOFT_TOKEN_BUDGETS_CUDA[_cudaSoftTokenBudgetIndex] ??
              GEMMA2_SOFT_TOKEN_BUDGET_CPU);
    return {
        model: `EmbeddingGemma 2 (${_lastTextPrecision})`,
        textDevice:
            _textRuntimeLoaded || _q4TextRuntimeLoaded
                ? ("cpu" as const)
                : ("idle" as const),
        visionDevice: _clipImageChild
            ? (_lastVisionDevice ?? ("cuda" as const))
            : ("idle" as const),
        softTokens,
        lastImageMs: _lastImageMs,
        lastTextMs: _lastTextMs,
    };
};

const rejectPendingClipImageRequests = (reason: string) => {
    for (const [id, pending] of _clipImagePending) {
        pending.reject(new Error(reason));
        _clipImagePending.delete(id);
    }
};

const ensureClipImageChild = (): ChildProcess => {
    if (_clipImageChild && _clipImageChild.connected) {
        return _clipImageChild;
    }

    const workerScript = path.join(__dirname, "ml-clip-cuda-worker.js");
    const child = fork(workerScript, [], {
        env: { ...process.env, ELECTRON_RUN_AS_NODE: "1" },
        serialization: "advanced",
        stdio: ["ignore", "pipe", "pipe", "ipc"],
    });

    child.stdout?.on("data", (chunk: Buffer) =>
        log.info(`[ml-clip-cuda] ${String(chunk).trimEnd()}`),
    );
    child.stderr?.on("data", (chunk: Buffer) =>
        log.warn(`[ml-clip-cuda] ${String(chunk).trimEnd()}`),
    );
    child.on("message", (msg: EncodeImageWorkerResponse) => {
        if (!msg || typeof msg.id !== "number") return;
        const pending = _clipImagePending.get(msg.id);
        if (!pending) return;
        _clipImagePending.delete(msg.id);
        pending.resolve(msg);
    });
    child.on("exit", (code, signal) => {
        if (_clipImageChild === child) {
            _clipImageChild = undefined;
        }
        rejectPendingClipImageRequests(
            `CLIP CUDA worker exited unexpectedly (code=${code}, signal=${signal})`,
        );
    });
    child.on("error", (err) => {
        if (_clipImageChild === child) {
            _clipImageChild = undefined;
        }
        rejectPendingClipImageRequests(
            `CLIP CUDA worker error: ${err instanceof Error ? err.message : String(err)}`,
        );
    });

    _clipImageChild = child;
    return child;
};

const releaseClipImageWorker = async () => {
    if (_clipImageIdleTimer) {
        clearTimeout(_clipImageIdleTimer);
        _clipImageIdleTimer = undefined;
    }
    const child = _clipImageChild;
    if (!child) return;
    _clipImageChild = undefined;
    rejectPendingClipImageRequests("CLIP CUDA worker released");

    await new Promise<void>((resolve) => {
        let settled = false;
        const finish = () => {
            if (settled) return;
            settled = true;
            resolve();
        };
        child.once("exit", finish);
        try {
            if (child.connected) {
                const msg: ClipImageWorkerRequest = { type: "release" };
                child.send(msg);
            }
        } catch {
            // Fall through to force kill.
        }
        const forceTimer = setTimeout(() => {
            try {
                child.kill("SIGKILL");
            } catch {
                // Ignore if already exited.
            }
            finish();
        }, 500);
        forceTimer.unref?.();
    });
};

const scheduleClipImageIdleRelease = () => {
    if (_clipImageIdleTimer) clearTimeout(_clipImageIdleTimer);
    _clipImageIdleTimer = setTimeout(() => {
        _clipImageIdleTimer = undefined;
        void releaseClipImageWorker().catch((err: unknown) => {
            log.warn("Failed to release idle CLIP CUDA worker", err);
        });
    }, CLIP_IMAGE_IDLE_RELEASE_MS);
    _clipImageIdleTimer.unref?.();
};

const killClipImageWorkerSynchronously = () => {
    if (_clipImageChild) {
        try {
            _clipImageChild.kill("SIGKILL");
        } catch {
            // Ignore exit errors.
        }
        _clipImageChild = undefined;
    }
};

process.once("exit", killClipImageWorkerSynchronously);
process.once("SIGTERM", killClipImageWorkerSynchronously);
process.once("SIGINT", killClipImageWorkerSynchronously);

const enqueueCLIPImageInference = <T>(task: () => Promise<T>): Promise<T> => {
    const next = _clipImageInferenceQueue.then(task, task);
    _clipImageInferenceQueue = next.catch(() => {});
    return next;
};

const computeGemma2ImageEmbeddingRgb = async (
    rgb: Uint8Array,
    width: number,
    height: number,
): Promise<Float32Array<ArrayBuffer>> => {
    return enqueueCLIPImageInference(async () => {
        if (_clipImageIdleTimer) {
            clearTimeout(_clipImageIdleTimer);
            _clipImageIdleTimer = undefined;
        }
        await cleanupOldGemmaAssetsIfNeeded();
        const [visionPath, , modelPath] = await Promise.all([
            ensureAsset(GEMMA2_VISION_MODEL),
            ensureAsset(GEMMA2_VISION_MODEL_DATA),
            ensureAsset(GEMMA2_TEXT_MODEL),
            ensureAsset(GEMMA2_TEXT_MODEL_DATA),
        ]);

        const child = ensureClipImageChild();
        const id = _clipImageNextReqId++;

        const response = await new Promise<EncodeImageWorkerResponse>(
            (resolve, reject) => {
                _clipImagePending.set(id, { resolve, reject });
                const req: ClipImageWorkerRequest = {
                    type: "encode-image",
                    id,
                    visionPath,
                    modelPath,
                    rgb,
                    width,
                    height,
                    cudaBudgetIndex: _cudaSoftTokenBudgetIndex,
                };
                child.send(req, (err) => {
                    if (err) {
                        _clipImagePending.delete(id);
                        reject(err);
                    }
                });
            },
        );

        scheduleClipImageIdleRelease();

        if (response.error || !response.embedding) {
            throw new Error(
                response.error ??
                    "CLIP CUDA worker failed to return an image embedding",
            );
        }

        if (typeof response.cudaBudgetIndex === "number") {
            _cudaSoftTokenBudgetIndex = response.cudaBudgetIndex;
        }
        _lastVisionDevice = response.device ?? "cuda";
        _lastImageMs = response.elapsedMs;
        log.debugString(
            `ONNX/EmbeddingGemma2 FP32 image (${response.softTokens ?? GEMMA2_SOFT_TOKEN_BUDGET_CPU} tokens, ${_lastVisionDevice}) took ${response.elapsedMs ?? 0} ms`,
        );

        const out = new Float32Array(response.embedding.length);
        out.set(response.embedding);
        return out;
    });
};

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
        const symbols: string[] = [];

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

        let current = symbols;
        while (current.length > 1) {
            let bestRank: number | undefined;
            let bestFirst: string | undefined;
            let bestSecond: string | undefined;

            for (let i = 0; i < current.length - 1; i++) {
                const first = current[i]!;
                const second = current[i + 1]!;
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
            while (i < current.length) {
                if (
                    i + 1 < current.length &&
                    current[i] === bestFirst &&
                    current[i + 1] === bestSecond
                ) {
                    nextSymbols.push(bestFirst + bestSecond);
                    i += 2;
                } else {
                    nextSymbols.push(current[i]!);
                    i += 1;
                }
            }
            current = nextSymbols;
        }

        return current.map((sym) => this.vocab.get(sym) ?? this.unkId);
    }
}

interface CLIPTextRuntime {
    session: ort.InferenceSession;
    device: "cpu";
    tokenizer: Gemma2Tokenizer;
}

let _clipTextRuntimePromise: Promise<CLIPTextRuntime> | undefined;
let _clipQ4TextRuntimePromise: Promise<CLIPTextRuntime> | undefined;
let _textRuntimeLoaded = false;
let _q4TextRuntimeLoaded = false;
let _textIdleTimer: ReturnType<typeof setTimeout> | undefined;

const releaseTextRuntimes = async () => {
    if (_textIdleTimer) {
        clearTimeout(_textIdleTimer);
        _textIdleTimer = undefined;
    }
    const fp32Promise = _clipTextRuntimePromise;
    const q4Promise = _clipQ4TextRuntimePromise;
    _clipTextRuntimePromise = undefined;
    _clipQ4TextRuntimePromise = undefined;
    _textRuntimeLoaded = false;
    _q4TextRuntimeLoaded = false;

    const results = await Promise.allSettled([
        fp32Promise?.then((rt) => rt.session.release()),
        q4Promise?.then((rt) => rt.session.release()),
    ]);
    for (const r of results) {
        if (r.status === "rejected") {
            log.warn("Error releasing text query ONNX session", r.reason);
        }
    }
};

const scheduleTextRuntimeIdleRelease = () => {
    if (_textIdleTimer) clearTimeout(_textIdleTimer);
    _textIdleTimer = setTimeout(() => {
        _textIdleTimer = undefined;
        void releaseTextRuntimes();
    }, TEXT_RUNTIME_IDLE_RELEASE_MS);
    _textIdleTimer.unref?.();
};

/**
 * Load the FP32 EmbeddingGemma 2 query encoder strictly on CPU (never CUDA).
 */
const cachedCLIPTextRuntime = (): Promise<CLIPTextRuntime> =>
    (_clipTextRuntimePromise ??= (async () => {
        await cleanupOldGemmaAssetsIfNeeded();
        const [modelPath, , tokenizerPath] = await Promise.all([
            ensureAsset(GEMMA2_TEXT_MODEL),
            ensureAsset(GEMMA2_TEXT_MODEL_DATA),
            ensureAsset(GEMMA2_TOKENIZER),
        ]);
        const [active, tokenizer] = await Promise.all([
            createInferenceSessionWithDevice(modelPath, {
                preferCuda: false,
                cpuThreads: interactiveCpuThreads(),
                logger: ortLogger,
            }),
            Gemma2Tokenizer.fromTokenizerJsonPath(tokenizerPath),
        ]);
        _lastTextPrecision = "FP32";
        _textRuntimeLoaded = true;
        return {
            session: active.session,
            device: "cpu" as const,
            tokenizer,
        };
    })().catch((e: unknown) => {
        _clipTextRuntimePromise = undefined;
        _textRuntimeLoaded = false;
        throw e;
    }));

const cachedCLIPQ4TextRuntime = (): Promise<CLIPTextRuntime> =>
    (_clipQ4TextRuntimePromise ??= (async () => {
        const modelPath = modelSavePath(GEMMA2_Q4_TEXT_MODEL.localRelativePath);
        const tokenizerPath = modelSavePath(GEMMA2_TOKENIZER.localRelativePath);
        const [active, tokenizer] = await Promise.all([
            createInferenceSessionWithDevice(modelPath, {
                preferCuda: false,
                cpuThreads: interactiveCpuThreads(),
                logger: ortLogger,
            }),
            Gemma2Tokenizer.fromTokenizerJsonPath(tokenizerPath),
        ]);
        _q4TextRuntimeLoaded = true;
        return {
            session: active.session,
            device: "cpu" as const,
            tokenizer,
        };
    })().catch((e: unknown) => {
        _clipQ4TextRuntimePromise = undefined;
        _q4TextRuntimeLoaded = false;
        throw e;
    }));

export const computeCLIPTextEmbeddingIfAvailable = async (text: string) => {
    if (_textIdleTimer) {
        clearTimeout(_textIdleTimer);
        _textIdleTimer = undefined;
    }
    const runtime = areCLIPTextAssetsReadyLocally()
        ? await cachedCLIPTextRuntime()
        : await Promise.race([
              cachedCLIPTextRuntime(),
              wait(50).then(() => 1 as const),
          ]);

    let activeRuntime: CLIPTextRuntime | undefined =
        typeof runtime === "number" ? undefined : runtime;

    if (!activeRuntime && areCLIPQ4TextAssetsReadyLocally()) {
        activeRuntime = await cachedCLIPQ4TextRuntime();
        _lastTextPrecision = "Q4";
    }

    if (!activeRuntime) {
        log.info(
            "Ignoring CLIP text embedding request because EmbeddingGemma 2 download is pending",
        );
        return undefined;
    }

    const { session, tokenizer } = activeRuntime;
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
    scheduleTextRuntimeIdleRelease();
    log.debugString(
        `ONNX/EmbeddingGemma2 CPU text embedding took ${elapsedMs} ms`,
    );
    const outputTensor =
        results.sentence_embedding ?? Object.values(results)[0];
    if (!outputTensor) {
        throw new Error("EmbeddingGemma 2 session produced no output tensor");
    }
    return l2NormalizeFloat32(outputTensor.data as Float32Array);
};
