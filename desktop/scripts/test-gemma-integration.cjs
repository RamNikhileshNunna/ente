const fs = require("node:fs"),
    vm = require("node:vm"),
    assert = require("node:assert/strict");
const ts = require("typescript");
const path = require("node:path");
const root =
    path.resolve(__dirname, "../../web/packages/new/photos/services/ml") + "/";
const indexes = new Map(),
    requested = [],
    uploadedMLData = new Map(),
    queuedMissingClip = [];
const vector = (dim = 768) =>
    Array.from({ length: dim }, (_, i) => (i === 0 ? 1 : 0));
const valid = {
    version: 2,
    client: "embeddinggemma2-fp32/1.0",
    embedding: vector(),
};
const noop = () => {};
const log = { info: noop, warn: noop, debug: noop, error: noop };
const files = [
    ...[1, 2, 3, 4].map((id) => ({ id, metadata: { fileType: 0 } })),
    { id: 5, metadata: { fileType: 1 } },
];
const remote = new Map([
    [1, { parsed: { clip: valid } }],
    [2, { parsed: { clip: { ...valid, version: 3 } } }],
    [3, { parsed: { clip: { ...valid, embedding: vector(512) } } }],
    [
        4,
        {
            raw: {
                face: {
                    version: 1,
                    client: "mobile",
                    width: 100,
                    height: 100,
                    faces: [],
                },
                custom: { keep: 1 },
            },
            parsed: {
                face: {
                    version: 1,
                    client: "mobile",
                    width: 100,
                    height: 100,
                    faces: [],
                },
                clip: {
                    ...valid,
                    embedding: vector().map((x, i) => (i === 1 ? NaN : x)),
                },
            },
            updatedAt: 42,
        },
    ],
]);
let savedCLIPReads = 0;
let nextIndexableIDs = [];
const db = {
    savedCLIPIndexes: async () => {
        savedCLIPReads++;
        return [...indexes.values()];
    },
    savedCLIPFileIDs: async () => [...indexes.keys()],
    saveCLIPIndexes: async (xs) => xs.forEach((x) => indexes.set(x.fileID, x)),
    markFilesIndexableForMissingCLIP: async (ids) => {
        queuedMissingClip.push(...ids);
    },
    markIndexingFailed: async () => {},
    updateAssumingLocalFiles: async () => {},
    readNextIndexableFileIDs: async () => {
        const out = nextIndexableIDs;
        nextIndexableIDs = [];
        return out;
    },
    savedFaceIndexes: async () => [],
    saveIndexes: async (_face, clipIdx) => {
        if (clipIdx) indexes.set(clipIdx.fileID, clipIdx);
    },
};
const modules = {
    comlink: { expose: noop, wrap: noop },
    "ente-base/app": { clientIdentifier: "desktop-fp32-test" },
    "ente-base/assert": {
        assertionFailed: () => {
            throw Error("Assertion failed");
        },
    },
    "ente-base/http": {
        isHTTP4xxError: () => false,
        isHTTPErrorWithStatus: () => false,
    },
    "ente-base/log": log,
    "ente-base/log-web": { logUnhandledErrorsAndRejectionsInWorker: noop },
    "ente-gallery/services/download": { isNetworkDownloadError: () => false },
    "ente-media/file": { fileLogID: (f) => `file:${f.id}` },
    "ente-media/file-type": { FileType: { image: 0, video: 1, livePhoto: 2 } },
    "ente-new/photos/services/trash": {
        savedTrashItemFileIDs: async () => new Set(),
    },
    "ente-utils/promise": { wait: async () => {} },
    "../photos-fdb": { savedCollectionFiles: async () => files },
    "./blob": {
        fetchRenderableBlob: async () => ({ size: 1 }),
        createImageBitmapAndData: async () => ({
            bitmap: { close: noop },
            data: {
                width: 48,
                height: 48,
                data: new Uint8ClampedArray(48 * 48 * 4).fill(128),
            },
        }),
    },
    "./cluster": {},
    "./crop": { saveFaceCrops: async () => {} },
    "./db": db,
    "./face": {
        faceIndexingVersion: 1,
        indexFaces: async () => ({ width: 48, height: 48, faces: [] }),
    },
    "./ml-data": {
        fetchMLData: async (batch) => {
            requested.push([...batch.keys()]);
            return new Map([...remote].filter(([id]) => batch.has(id)));
        },
        putMLData: async (file, raw, updatedAt) => {
            uploadedMLData.set(file.id, { raw, updatedAt });
        },
    },
    "./people": {},
    "./math": {
        norm: (v) => Math.hypot(...v),
        dotProduct: (a, b) => a.reduce((s, v, i) => s + v * b[i], 0),
    },
};
function load(name) {
    const code = ts.transpileModule(
        fs.readFileSync(root + name + ".ts", "utf8"),
        {
            compilerOptions: {
                target: ts.ScriptTarget.ES2022,
                module: ts.ModuleKind.CommonJS,
                esModuleInterop: true,
            },
        },
    ).outputText;
    const exports = {};
    vm.runInNewContext(
        code,
        {
            exports,
            require: (n) => {
                if (!(n in modules)) throw Error("Unexpected import " + n);
                return modules[n];
            },
            self: { navigator: { onLine: true } },
            setTimeout,
            clearTimeout,
            Date,
            Number,
            Float32Array,
            Map,
            Set,
            Promise,
            IDBKeyRange: { only: (x) => x },
        },
        { filename: name + ".js" },
    );
    return exports;
}
(async () => {
    const clip = load("clip");
    modules["./clip"] = clip;
    assert.equal(clip.isCompatibleCLIPIndex(valid), true);
    for (const id of [2, 3, 4])
        assert.equal(
            clip.isCompatibleCLIPIndex(remote.get(id).parsed.clip),
            false,
        );
    const { MLWorker } = load("worker");
    const worker = new MLWorker();
    await worker.hydrateRemoteCLIPIndexes();
    assert.deepEqual([...indexes.keys()], [1]);
    assert.deepEqual(requested, [[1, 2, 3, 4, 5]]);
    // Missing-CLIP queue includes unindexed images [2, 3, 4] and excludes video [5].
    assert.deepEqual(queuedMissingClip, [2, 3, 4]);
    // File 1 is returned despite having no pending face work; a face failure cannot hide it.
    const result = await clip._clipMatches("test", {
        computeCLIPTextEmbeddingIfAvailable: async () =>
            Float32Array.from(vector()),
    });
    assert.equal(result.size, 1);
    assert.equal(result.get(1), 1);
    assert.equal(savedCLIPReads, 1);
    // Incremental upsert adds searchable vectors without re-reading IndexedDB.
    const vec2 = Array.from({ length: 768 }, (_, i) => (i === 1 ? 1 : 0));
    clip.upsertCachedCLIPIndexes([{ fileID: 99, embedding: vec2 }]);
    const result2 = await clip._clipMatches("test2", {
        computeCLIPTextEmbeddingIfAvailable: async () =>
            Float32Array.from(vec2),
    });
    assert.equal(result2.size, 1);
    assert.equal(result2.get(99), 1);
    assert.equal(savedCLIPReads, 1);
    await worker.hydrateRemoteCLIPIndexes();
    assert.equal(requested.length, 1);
    // Desktop local CLIP indexing for a face-indexed image computes FP32 CLIP,
    // preserves existing face + unknown fields, uploads mldata, and makes it searchable.
    const vec4 = Array.from({ length: 768 }, (_, i) => (i === 2 ? 1 : 0));
    worker.electron = {
        getCLIPRuntimeStatus: async () => ({
            model: "EmbeddingGemma 2 (FP32)",
            textDevice: "cuda",
            visionDevice: "cuda",
            softTokens: 1120,
            lastImageMs: 638,
            lastTextMs: 88,
        }),
        computeCLIPImageEmbedding: async () => Float32Array.from(vec4),
    };
    const runtimeStatus = await worker.getRuntimeStatus();
    assert.equal(runtimeStatus.model, "EmbeddingGemma 2 (FP32)");
    assert.equal(runtimeStatus.visionDevice, "cuda");
    assert.equal(runtimeStatus.softTokens, 1120);
    worker.state = "idle";
    nextIndexableIDs = [4];
    const processedCount = await worker.index();
    clearTimeout(worker.idleTimeout);
    assert.equal(processedCount, 1);
    assert.equal(worker.activity.stage, "idle");
    assert.equal(uploadedMLData.get(4).updatedAt, 42);
    assert.equal(uploadedMLData.get(4).raw.custom.keep, 1);
    assert.equal(uploadedMLData.get(4).raw.face.client, "mobile");
    assert.equal(uploadedMLData.get(4).raw.clip.version, 2);
    assert.equal(uploadedMLData.get(4).raw.clip.embedding.length, 768);
    assert.equal(indexes.has(4), true);
    const result4 = await clip._clipMatches("test4", {
        computeCLIPTextEmbeddingIfAvailable: async () =>
            Float32Array.from(vec4),
    });
    assert.equal(result4.get(4), 1);
    assert.equal(savedCLIPReads, 1);
    // Exercise real parsing with concurrent decryptions, one corrupt payload,
    // and one unknown file. One bad item must not discard its healthy siblings.
    const encrypted = Array.from({ length: 20 }, (_, i) => ({
        fileID: i + 1,
        updatedAt: i,
    }));
    const known = new Map(
        encrypted
            .slice(0, 19)
            .map((e) => [e.fileID, { id: e.fileID, key: "test" }]),
    );
    let active = 0,
        peak = 0;
    modules["zod"] = require(
        require.resolve("zod", {
            paths: [path.resolve(__dirname, "../../web")],
        }),
    );
    modules["ente-utils/transform"] = {
        nullToUndefined: (x) => x ?? undefined,
    };
    modules["ente-gallery/services/file-data"] = {
        fetchFilesData: async () => encrypted,
    };
    modules["ente-base/crypto"] = {
        decryptBlobBytes: async (entry) => {
            active++;
            peak = Math.max(peak, active);
            await new Promise((r) => setTimeout(r, 1));
            active--;
            if (entry.fileID === 3) throw Error("Corrupt encrypted payload");
            return JSON.stringify({
                clip: valid,
                unknown: { preserved: true },
            });
        },
    };
    modules["../../utils/gzip"] = { gunzip: async (bytes) => bytes };
    const decrypted = await load("ml-data").fetchMLData(known);
    assert.equal(decrypted.size, 18);
    assert.equal(decrypted.has(3), false);
    assert.equal(decrypted.has(20), false);
    assert.ok(peak > 1 && peak <= 8);
    assert.equal(decrypted.get(1).raw.unknown.preserved, true);
    assert.equal(decrypted.get(1).parsed.clip.embedding.length, 768);
    console.log(
        JSON.stringify({
            regressions: "passed",
            checks: [
                "independent vector hydration",
                "already indexed face coverage",
                "future model rejection",
                "legacy dimension rejection",
                "nonfinite rejection",
                "local cosine search",
                "incremental cache upsert without reload",
                "sync throttling",
                "missing CLIP image requeue excludes videos",
                "local FP32 image indexing and mldata upload",
                "bounded parallel decryption",
                "corrupt item isolation",
                "unknown ML fields preserved",
            ],
        }),
    );
})().catch((e) => {
    console.error(e.stack);
    process.exitCode = 1;
});
