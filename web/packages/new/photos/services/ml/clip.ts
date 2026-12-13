import type { ElectronMLWorker } from "ente-base/types/ipc";
import { savedCLIPIndexes } from "./db";
import { norm } from "./math";
import type { CLIPMatches } from "./worker-types";

export const clipIndexingVersion = 2;
export const clipEmbeddingDimension = 768;

// Remote indexes are shared across clients.
// Keep model and preprocessing compatible.
export interface CLIPIndex {
    embedding: number[];
}

export type RemoteCLIPIndex = CLIPIndex & {
    version: number;
    client: string;
    flags: number;
};

/** Only compare embeddings produced by EmbeddingGemma 2 (768-dim, v2). */
export const isCompatibleCLIPIndex = (
    index: RemoteCLIPIndex | undefined,
): index is RemoteCLIPIndex =>
    index?.version === clipIndexingVersion &&
    index.embedding.length === clipEmbeddingDimension &&
    index.embedding.every(Number.isFinite);

export type LocalCLIPIndex = CLIPIndex & { fileID: number };

const normalized = (embedding: Float32Array) => {
    const n = norm(embedding);
    return embedding.map((v) => v / n);
};

export const _clipMatches = async (
    searchPhrase: string,
    electron: ElectronMLWorker,
): Promise<CLIPMatches | undefined> => {
    const t = await electron.computeCLIPTextEmbeddingIfAvailable(searchPhrase);
    // Undefined means the text model is still downloading or initializing.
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
            // Both embeddings are normalized, so dot product equals cosine similarity.
            score += embeddings[offset + j]! * textEmbedding[j]!;
        }
        // Heuristic cosine similarity threshold calibrated for EmbeddingGemma 2.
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

// Reusing packed contiguous Float32Arrays avoids conversion inside every search.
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
