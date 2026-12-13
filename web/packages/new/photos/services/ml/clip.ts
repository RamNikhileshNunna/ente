import type { ElectronMLWorker } from "ente-base/types/ipc";
import type { ImageBitmapAndData } from "./blob";
import { savedCLIPIndexes } from "./db";
import { norm } from "./math";
import type { CLIPMatches } from "./worker-types";

/**
 * The version of the CLIP indexing pipeline implemented by the current client.
 */
export const clipIndexingVersion = 2;
export const clipEmbeddingDimension = 768;

/**
 * The CLIP embedding for a file (and some metadata).
 *
 * See {@link FaceIndex} for a similar structure with more comprehensive
 * documentation.
 *
 * ---
 *
 * [Note: Natural language search using CLIP]
 *
 * CLIP (Contrastive Language-Image Pretraining) is a neural network trained on
 * (image, text) pairs. It can be thought of as two separate (but jointly
 * trained) encoders - one for images, and one for text - that both map to the
 * same embedding space.
 *
 * We use this for natural language search (aka "magic search") within the app:
 *
 * 1. Pre-compute an embedding for each image.
 *
 * 2. When the user searches, compute an embedding for the search term.
 *
 * 3. Use cosine similarity to find the find the image (embedding) closest to
 *    the text (embedding).
 *
 * More details are in our [blog
 * post](https://ente.com/blog/image-search-with-clip-ggml/) that describes the
 * initial launch of this feature using the GGML runtime.
 *
 * Since the initial launch, we've switched over to another runtime,
 * [ONNX](https://onnxruntime.ai), started using Apple's
 * [MobileCLIP](https://github.com/apple/ml-mobileclip/) as the model and have
 * made other implementation changes, but the overall gist remains the same.
 *
 * Note that we don't train the neural network - we only use one of the publicly
 * available pre-trained neural networks for inference. These neural networks
 * are wholly defined by their connectivity and weights. ONNX, our ML runtimes,
 * loads these weights and instantiates a running network that we can use to
 * compute the embeddings.
 *
 * Theoretically, the same CLIP model can be loaded by different frameworks /
 * runtimes, but in practice each runtime has its own preferred format, and
 * there are also quantization tradeoffs. So there is a specific model (a binary
 * encoding of weights) tied to our current runtime that we use.
 *
 * To ensure that the embeddings, for the most part, can be shared, whenever
 * possible we try to ensure that all the preprocessing steps, and the model
 * itself, is the same across clients - web and mobile.
 */
export interface CLIPIndex {
    /**
     * The CLIP embedding.
     *
     * This is an array of 768 floating point values (Google EmbeddingGemma 2)
     * that represent the embedding of the image in the same space where we'll
     * embed the text so that both of them can be compared using cosine similarity.
     */
    embedding: number[];
}

export type RemoteCLIPIndex = CLIPIndex & {
    /** An integral version number of the indexing algorithm / pipeline. */
    version: number;
    /** The UA for the client which generated this embedding. */
    client: string;
};

/** Only compare embeddings produced by this model and indexing pipeline. */
export const isCompatibleCLIPIndex = (
    index: RemoteCLIPIndex | undefined,
): index is RemoteCLIPIndex =>
    index?.version === clipIndexingVersion &&
    index.embedding.length === clipEmbeddingDimension &&
    index.embedding.every(Number.isFinite);

export type LocalCLIPIndex = CLIPIndex & {
    /** The ID of the {@link EnteFile} whose index this is. */
    fileID: number;
};

/**
 * Compute the CLIP embedding of a given {@link image}.
 *
 * This function is the third and fourth stage of the CLIP indexing pipeline.
 * The file goes through various stages:
 *
 * 1. Download the original (if needed).
 * 2. Convert (if needed) to obtain an image bitmap.
 * 3. Preprocess the image bitmap.
 * 4. Compute embeddings of this preprocessed image using ONNX/CLIP.
 *
 * Once all of it is done, it CLIP embedding (wrapped as a {@link CLIPIndex} so
 * that it can be saved locally and also uploaded to the user's remote storage
 * for use on their other devices).
 *
 * @param image The image bitmap (and its associated data) of the image file
 * whose CLIP embedding we're computing.
 *
 * @param electron The {@link ElectronMLWorker} instance that allows us to call
 * our Node.js layer to run the ONNX inference.
 */
export const indexCLIP = async (
    image: ImageBitmapAndData,
    electron: ElectronMLWorker,
): Promise<CLIPIndex> => ({
    embedding: Array.from(await computeEmbedding(image.data, electron)),
});

const computeEmbedding = async (
    imageData: ImageData,
    electron: ElectronMLWorker,
): Promise<Float32Array> => {
    // The image pre-preprocessing happens within the model itself, using ONNX
    // primitives. This is more performant and also saves us from having to
    // reinvent (say) the antialiasing wheels.
    const { height, width, data: pixelData } = imageData;
    const inputShape = [height, width, 4]; // [H, W, C]
    return normalized(
        await electron.computeCLIPImageEmbedding(pixelData, inputShape),
    );
};

const normalized = (embedding: Float32Array) => {
    const n = norm(embedding);
    return embedding.map((v) => v / n);
};

/**
 * Find the files whose CLIP embedding "matches" the given {@link searchPhrase}.
 *
 * The result can also be `undefined`, which indicates that the download for the
 * ML model is still in progress (trying again later should succeed).
 */
export const _clipMatches = async (
    searchPhrase: string,
    electron: ElectronMLWorker,
): Promise<CLIPMatches | undefined> => {
    const t = await electron.computeCLIPTextEmbeddingIfAvailable(searchPhrase);
    if (!t) return undefined;

    const textEmbedding = normalized(t);
    const matches = new Map<number, number>();
    if (textEmbedding.length !== clipEmbeddingDimension) return matches;

    const { count, fileIDs, embeddings } = await cachedOrReadCLIPIndexes();
    const dim = clipEmbeddingDimension;
    for (let i = 0; i < count; i++) {
        const offset = i * dim;
        let score = 0;
        for (let j = 0; j < dim; j++) {
            score += embeddings[offset + j]! * textEmbedding[j]!;
        }
        if (score >= 0.63) {
            matches.set(fileIDs[i]!, score);
        }
    }
    return matches;
};

interface PackedCLIPIndexes {
    count: number;
    capacity: number;
    fileIDs: number[];
    embeddings: Float32Array;
    indexByFileID: Map<number, number>;
}

let _cachedCLIPIndexes: PackedCLIPIndexes | undefined;
let _cachedCLIPIndexesPromise: Promise<PackedCLIPIndexes> | undefined;

const packCLIPIndexes = (items: LocalCLIPIndex[]): PackedCLIPIndexes => {
    const valid = items.filter(
        ({ embedding }) => embedding.length === clipEmbeddingDimension,
    );
    const count = valid.length;
    const capacity = Math.max(count, 1024);
    const fileIDs = new Array<number>(count);
    const embeddings = new Float32Array(capacity * clipEmbeddingDimension);
    const indexByFileID = new Map<number, number>();

    for (let i = 0; i < count; i++) {
        const item = valid[i]!;
        fileIDs[i] = item.fileID;
        embeddings.set(item.embedding, i * clipEmbeddingDimension);
        indexByFileID.set(item.fileID, i);
    }

    return { count, capacity, fileIDs, embeddings, indexByFileID };
};

const applyCLIPIndexUpserts = (
    cache: PackedCLIPIndexes,
    indexes: LocalCLIPIndex[],
) => {
    let added = 0;
    for (const item of indexes) {
        if (
            item.embedding.length === clipEmbeddingDimension &&
            !cache.indexByFileID.has(item.fileID)
        ) {
            added++;
        }
    }
    if (cache.count + added > cache.capacity) {
        const newCapacity = Math.max(
            cache.count + added,
            Math.ceil(cache.capacity * 1.25),
        );
        const grown = new Float32Array(newCapacity * clipEmbeddingDimension);
        grown.set(
            cache.embeddings.subarray(0, cache.count * clipEmbeddingDimension),
        );
        cache.embeddings = grown;
        cache.capacity = newCapacity;
    }
    for (const item of indexes) {
        if (item.embedding.length !== clipEmbeddingDimension) continue;
        const existingIdx = cache.indexByFileID.get(item.fileID);
        if (existingIdx !== undefined) {
            cache.embeddings.set(
                item.embedding,
                existingIdx * clipEmbeddingDimension,
            );
        } else {
            const idx = cache.count++;
            cache.fileIDs[idx] = item.fileID;
            cache.embeddings.set(item.embedding, idx * clipEmbeddingDimension);
            cache.indexByFileID.set(item.fileID, idx);
        }
    }
};

/**
 * Load and pack the local CLIP index vectors once, deduplicating concurrent
 * reads and keeping them in contiguous Float32Array memory.
 */
const cachedOrReadCLIPIndexes = async (): Promise<PackedCLIPIndexes> => {
    if (_cachedCLIPIndexes) return _cachedCLIPIndexes;
    if (!_cachedCLIPIndexesPromise) {
        _cachedCLIPIndexesPromise = savedCLIPIndexes()
            .then((items) => {
                const packed = packCLIPIndexes(items);
                _cachedCLIPIndexes = packed;
                return packed;
            })
            .catch((e: unknown) => {
                _cachedCLIPIndexesPromise = undefined;
                throw e;
            });
    }
    return _cachedCLIPIndexesPromise;
};

export const warmCachedCLIPIndexes = () => {
    void cachedOrReadCLIPIndexes().catch(() => {});
};

export const upsertCachedCLIPIndexes = (indexes: LocalCLIPIndex[]) => {
    if (!indexes.length) return;
    if (_cachedCLIPIndexes) {
        applyCLIPIndexUpserts(_cachedCLIPIndexes, indexes);
    } else if (_cachedCLIPIndexesPromise) {
        void _cachedCLIPIndexesPromise
            .then((packed) => applyCLIPIndexUpserts(packed, indexes))
            .catch(() => {});
    }
};

export const clearCachedCLIPIndexes = () => {
    _cachedCLIPIndexes = undefined;
    _cachedCLIPIndexesPromise = undefined;
};
