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
    localRelativePath: path.join("embeddinggemma2", "model_q4.onnx"),
    downloadUrl: `${GEMMA2_MODEL_BASE_URL}/onnx/model_q4.onnx`,
    expectedByteSize: 490742,
};

const GEMMA2_TEXT_MODEL_DATA: ModelAssetSpec = {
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

interface InferenceSessionOptions {
    preferCuda?: boolean;
    cpuThreads?: number;
}

const interactiveCpuThreads = () =>
    Math.min(8, Math.max(2, Math.floor(os.cpus().length / 2)));

/**
 * Create an ONNX {@link InferenceSession}, preferring CUDA when available and
 * falling back cleanly to CPU.
 */
const createInferenceSession = async (
    modelPath: string,
    { preferCuda = true, cpuThreads = 1 }: InferenceSessionOptions = {},
): Promise<ort.InferenceSession> => {
    const modelLabel = path.basename(modelPath);
    if (preferCuda && process.env.ENTE_DISABLE_CUDA !== "1") {
        try {
            const session = await ort.InferenceSession.create(modelPath, {
                executionProviders: ["cuda", "cpu"],
                logSeverityLevel: 3,
            });
            log.info(`ONNX CUDA session active for ${modelLabel}`);
            return session;
        } catch (err) {
            log.warn(
                `CUDA ONNX session unavailable for ${modelLabel}, falling back to CPU`,
                err,
            );
        }
    }

    return ort.InferenceSession.create(modelPath, {
        executionProviders: ["cpu"],
        intraOpNumThreads: cpuThreads,
        enableCpuMemArena: cpuThreads > 1,
        logSeverityLevel: 3,
    });
};

/**
 * Local CLIP image embedding generation is intentionally disabled on desktop;
 * 768-dim EmbeddingGemma 2 image embeddings are synced from remote mldata.
 */
export const computeCLIPImageEmbedding = (): Promise<Float32Array> =>
    Promise.reject(
        new Error(
            "Local CLIP image embedding generation is disabled; embeddings are synced from remote mldata",
        ),
    );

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
    tokenizer: Gemma2Tokenizer;
}

let _clipTextRuntimePromise: Promise<CLIPTextRuntime> | undefined;
const cachedCLIPTextRuntime = (): Promise<CLIPTextRuntime> =>
    (_clipTextRuntimePromise ??= (async () => {
        await cleanupOldModelsIfNeeded();
        const [modelPath, , tokenizerPath] = await Promise.all([
            ensureAsset(GEMMA2_TEXT_MODEL),
            ensureAsset(GEMMA2_TEXT_MODEL_DATA),
            ensureAsset(GEMMA2_TOKENIZER),
        ]);
        const [session, tokenizer] = await Promise.all([
            createInferenceSession(modelPath, {
                preferCuda: true,
                cpuThreads: interactiveCpuThreads(),
            }),
            Gemma2Tokenizer.fromTokenizerJsonPath(tokenizerPath),
        ]);
        return { session, tokenizer };
    })().catch((e: unknown) => {
        _clipTextRuntimePromise = undefined;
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

    // Don't wait for an active download to complete.
    if (typeof runtime === "number") {
        log.info(
            "Ignoring CLIP text embedding request because EmbeddingGemma 2 download is pending",
        );
        return undefined;
    }

    const { session, tokenizer } = runtime;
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
    log.debugString(
        `ONNX/EmbeddingGemma2 text embedding took ${Date.now() - t} ms`,
    );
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
