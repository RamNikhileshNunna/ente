/**
 * Dedicated child-process worker for FP32 EmbeddingGemma 2 image indexing on CUDA.
 * Isolating CUDA sessions in this child ensures that releasing / exiting it
 * immediately returns 100% of GPU VRAM (including the CUDA driver context) and
 * model weights back to the OS once indexing finishes.
 */
import * as ort from "onnxruntime-node";
import {
    BOI_TOKEN_ID,
    BOS_TOKEN_ID,
    EOI_TOKEN_ID,
    EOS_TOKEN_ID,
    GEMMA2_SOFT_TOKEN_BUDGET_CPU,
    GEMMA2_SOFT_TOKEN_BUDGETS_CUDA,
    IMAGE_TOKEN_ID,
    createInferenceSessionWithDevice,
    interactiveCpuThreads,
    l2NormalizeFloat32,
    preprocessGemma2ImageRgb,
} from "./ml-gemma2-common";

export interface EncodeImageWorkerRequest {
    type: "encode-image";
    id: number;
    visionPath: string;
    modelPath: string;
    rgb: Uint8Array;
    width: number;
    height: number;
    cudaBudgetIndex: number;
}

export interface ReleaseWorkerRequest {
    type: "release";
}

export type ClipImageWorkerRequest =
    | EncodeImageWorkerRequest
    | ReleaseWorkerRequest;

export interface EncodeImageWorkerResponse {
    id: number;
    embedding?: Float32Array;
    device?: "cuda" | "cpu";
    cudaBudgetIndex?: number;
    softTokens?: number;
    elapsedMs?: number;
    error?: string;
}

interface LoadedRuntime {
    visionPath: string;
    modelPath: string;
    visionSession: ort.InferenceSession;
    visionDevice: "cuda" | "cpu";
    modelSession: ort.InferenceSession;
    modelDevice: "cuda" | "cpu";
}

let _runtime: LoadedRuntime | undefined;
let _runtimePromise: Promise<LoadedRuntime> | undefined;
let _queue: Promise<unknown> = Promise.resolve();

const isCudaOomError = (error: unknown): boolean => {
    const msg = error instanceof Error ? error.message : String(error);
    return (
        msg.includes("BFCArena") ||
        msg.includes("out of memory") ||
        msg.includes("AllocateRawInternal")
    );
};

const logger = {
    info: (msg: string) => console.info(`[ml-clip-cuda] ${msg}`),
    warn: (msg: string, err?: unknown) =>
        console.warn(`[ml-clip-cuda] ${msg}`, err ?? ""),
};

const ensureRuntime = async (
    visionPath: string,
    modelPath: string,
): Promise<LoadedRuntime> => {
    if (
        _runtime &&
        _runtime.visionPath === visionPath &&
        _runtime.modelPath === modelPath
    ) {
        return _runtime;
    }
    if (_runtimePromise) return _runtimePromise;

    _runtimePromise = (async () => {
        const threads = interactiveCpuThreads();
        const [vision, model] = await Promise.all([
            createInferenceSessionWithDevice(visionPath, {
                preferCuda: true,
                cpuThreads: threads,
                logger,
            }),
            createInferenceSessionWithDevice(modelPath, {
                preferCuda: true,
                cpuThreads: threads,
                logger,
            }),
        ]);
        _runtime = {
            visionPath,
            modelPath,
            visionSession: vision.session,
            visionDevice: vision.device,
            modelSession: model.session,
            modelDevice: model.device,
        };
        return _runtime;
    })().catch((err: unknown) => {
        _runtimePromise = undefined;
        throw err;
    });

    return _runtimePromise;
};

const releaseAndExit = async () => {
    const rt = _runtime;
    _runtime = undefined;
    _runtimePromise = undefined;
    if (rt) {
        await Promise.allSettled([
            rt.visionSession.release(),
            rt.modelSession.release(),
        ]);
    }
    process.exit(0);
};

const runEncode = async (
    req: EncodeImageWorkerRequest,
): Promise<EncodeImageWorkerResponse> => {
    const runtime = await ensureRuntime(req.visionPath, req.modelPath);
    const useCuda =
        runtime.visionDevice === "cuda" && runtime.modelDevice === "cuda";
    let budgetIndex = useCuda
        ? Math.min(
              Math.max(0, req.cudaBudgetIndex),
              GEMMA2_SOFT_TOKEN_BUDGETS_CUDA.length - 1,
          )
        : 0;
    const budgets = useCuda
        ? GEMMA2_SOFT_TOKEN_BUDGETS_CUDA.slice(budgetIndex)
        : [GEMMA2_SOFT_TOKEN_BUDGET_CPU];

    const emptyFeatures = new Float32Array(0);
    const emptyTensor = new ort.Tensor("float32", emptyFeatures, [0, 512]);

    let lastError: unknown;
    for (let b = 0; b < budgets.length; b++) {
        const maxSoftTokens = budgets[b]!;
        const { pixelValues, positionIds, maxPatches } =
            preprocessGemma2ImageRgb(
                req.rgb,
                req.width,
                req.height,
                maxSoftTokens,
            );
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
            const attentionMask = new BigInt64Array(inputIds.length).fill(1n);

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
            return {
                id: req.id,
                embedding: l2NormalizeFloat32(outputTensor.data as Float32Array),
                device: useCuda ? "cuda" : "cpu",
                cudaBudgetIndex: budgetIndex,
                softTokens: maxSoftTokens,
                elapsedMs: Date.now() - t,
            };
        } catch (err) {
            lastError = err;
            if (useCuda && isCudaOomError(err) && b + 1 < budgets.length) {
                budgetIndex = Math.min(
                    GEMMA2_SOFT_TOKEN_BUDGETS_CUDA.length - 1,
                    budgetIndex + 1,
                );
                logger.warn(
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
};

process.on("message", (msg: ClipImageWorkerRequest) => {
    if (msg?.type === "release") {
        void releaseAndExit();
        return;
    }
    if (msg?.type !== "encode-image") return;

    const run = async () => {
        try {
            const response = await runEncode(msg);
            process.send?.(response);
        } catch (err) {
            const message = err instanceof Error ? err.message : String(err);
            process.send?.({ id: msg.id, error: message });
        }
    };
    _queue = _queue.then(run, run);
});

process.on("disconnect", () => {
    void releaseAndExit();
});
