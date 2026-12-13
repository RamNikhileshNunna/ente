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
    flags: 0,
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
                    flags: 0,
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
                    flags: 0,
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
    "ente-base/error": {
        isNamedError: () => false,
        namedError: (name, message) => {
            const e = new Error(message);
            e.name = name;
            return e;
        },
    },
    "ente-base/file-name": { lowercaseExtension: () => "jpg" },
    "ente-base/http": {
        isHTTP4xxError: () => false,
        isHTTPErrorWithStatus: () => false,
    },
    "ente-base/log": log,
    "ente-base/log-web": { logUnhandledErrorsAndRejectionsInWorker: noop },
    "ente-gallery/services/download": { isNetworkDownloadError: () => false },
    "ente-media/file": { fileLogID: (f) => `file:${f.id}` },
    "ente-media/file-metadata": { fileFileName: (f) => `photo-${f.id}.jpg` },
    "ente-media/file-type": { FileType: { image: 0, video: 1, livePhoto: 2 } },
    "ente-media/formats": { needsJPEGConversion: () => false },
    "ente-new/photos/services/trash": {
        savedTrashItemFileIDs: async () => new Set(),
    },
    "ente-utils/promise": { wait: async () => {} },
    "../photos-fdb": { savedCollectionFiles: async () => files },
    "./blob": {
        fetchIndexableImageSource: async () => ({
            bytes: new Uint8Array([1, 2, 3]),
        }),
        renderableImageBytes: async () => new Uint8Array([1, 2, 3]),
    },
    "./cluster": {},
    "./crop": { saveFaceCropBlobs: async () => {} },
    "./db": db,
    "./face": { faceIndexingVersion: 1 },
    "./index-flags": { mlIndexFlagsForRustResult: () => 0 },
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
    ).outputText.replace(/import\.meta\.url/g, '"file:///ml/"');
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
    assert.deepEqual(queuedMissingClip, [2, 3, 4]);
    const result = await clip._clipMatches("test", {
        computeCLIPTextEmbeddingIfAvailable: async () =>
            Float32Array.from(vector()),
    });
    assert.equal(result.size, 1);
    assert.equal(result.get(1), 1);
    assert.equal(savedCLIPReads, 1);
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

    const vec4 = Array.from({ length: 768 }, (_, i) => (i === 2 ? 1 : 0));
    worker.electron = {
        getCLIPRuntimeStatus: async () => ({
            model: "EmbeddingGemma 2",
            imagePrecision: "fp32",
            textPrecision: "fp32",
            imageExecutionProvider: "cuda",
            textExecutionProvider: "cuda",
            lastImageTokenBudget: 1120,
            lastImageMs: 638,
            lastTextMs: 18,
            imageModelPresent: true,
            textFp32ModelPresent: true,
            textQ4ModelPresent: true,
            tokenizerPresent: true,
        }),
        analyzeImage: async ({ runClip }) => ({
            decodedImageSize: { width: 48, height: 48 },
            appliedOrientation: false,
            clip: runClip ? { embedding: Float32Array.from(vec4) } : undefined,
        }),
        releaseMLRuntime: async () => {},
    };
    const runtimeStatus = await worker.getRuntimeStatus();
    assert.equal(runtimeStatus.model, "EmbeddingGemma 2");
    assert.equal(runtimeStatus.imageExecutionProvider, "cuda");
    assert.equal(runtimeStatus.lastImageTokenBudget, 1120);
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
    modules["../../utils/gzip"] = {
        gunzip: async (bytes) => bytes,
        gunzipWithLimit: async (bytes) => bytes,
    };
    const decrypted = await load("ml-data").fetchMLData(known);
    assert.equal(decrypted.size, 18);
    assert.equal(decrypted.has(3), false);
    assert.equal(decrypted.has(20), false);
    assert.ok(peak > 1 && peak <= 8);
    assert.equal(decrypted.get(1).raw.unknown.preserved, true);
    assert.equal(decrypted.get(1).parsed.clip.embedding.length, 768);
    const { stripEmbeddingsFromMLData } = load("ml-data");
    const stripped = stripEmbeddingsFromMLData({
        face: { version: 1 },
        clip: valid,
        unknown: { preserved: true },
    });
    assert.equal(stripped.changed, true);
    assert.equal("face" in stripped.stripped, false);
    assert.equal("clip" in stripped.stripped, false);
    assert.equal(stripped.stripped.unknown.preserved, true);
    assert.equal(stripEmbeddingsFromMLData(stripped.stripped).changed, false);

    const localStorageMap = new Map([["mlEnabled", "1"]]);
    const localStorageMock = {
        getItem: (k) => localStorageMap.get(k) ?? null,
        setItem: (k, v) => localStorageMap.set(k, String(v)),
        removeItem: (k) => localStorageMap.delete(k),
    };
    const serverMLStore = new Map([
        [1, { raw: { face: { version: 1 }, clip: valid, custom: { a: 1 } }, updatedAt: 10 }],
        [2, { raw: { face: { version: 1 }, clip: valid }, updatedAt: 20 }],
        [3, { raw: { customOnly: true }, updatedAt: 30 }],
    ]);
    let workerIndexCalls = 0;
    let clearDBCalls = 0;
    let clearBlobCacheCalls = 0;
    const conflictOnce = new Set([2]);
    const indexModules = {
        ...modules,
        comlink: { proxy: (x) => x, transfer: (x) => x },
        "ente-accounts/services/user": { ensureLocalUser: () => ({ id: 1 }) },
        "ente-base/app": { isDesktop: true },
        "ente-base/blob-cache": {
            blobCache: async () => ({ has: async () => false }),
            clearBlobCache: async () => {
                clearBlobCacheCalls++;
            },
        },
        "ente-base/electron": { ensureElectron: () => ({}) },
        "ente-new/photos/services/account-keys": {
            ensureMasterKeyFromSession: async () => "key",
        },
        "ente-base/worker/comlink-worker": {
            ComlinkWorker: class {
                constructor() {
                    this.remote = Promise.resolve({
                        init: async () => {},
                        index: async () => {
                            workerIndexCalls++;
                            return 0;
                        },
                        clusterFaces: async () => {},
                        clusteringProgress: Promise.resolve(undefined),
                        state: Promise.resolve("idle"),
                        activity: Promise.resolve({ stage: "idle", activeItemsCount: 0 }),
                        getRuntimeStatus: async () => ({
                            model: "EmbeddingGemma 2",
                            imagePrecision: "fp32",
                            textPrecision: "fp32",
                            imageExecutionProvider: "cuda",
                            textExecutionProvider: "cuda",
                            lastImageTokenBudget: 1120,
                            imageModelPresent: true,
                            textFp32ModelPresent: true,
                            textQ4ModelPresent: true,
                            tokenizerPresent: true,
                        }),
                    });
                }
                terminate() {}
            },
        },
        "ente-gallery/services/upload": {},
        "ente-gallery/utils/native-worker": {
            createUtilityProcess: async () => ({}),
        },
        "ente-media/file-type": { FileType: { image: 0, video: 1, livePhoto: 2 } },
        "ente-utils/promise": {
            throttled: (fn) => fn,
            wait: async () => {},
        },
        "p-debounce": (fn) => fn,
        "../photos-fdb": {
            savedCollectionFiles: async () => [
                { id: 1, ownerID: 1, metadata: { fileType: 0 } },
                { id: 2, ownerID: 1, metadata: { fileType: 0 } },
            ],
            savedTrashItems: async () => [
                { file: { id: 3, ownerID: 1, metadata: { fileType: 0 } } },
            ],
        },
        "../remote-store": {
            getRemoteFlag: async () => true,
            updateRemoteFlag: async () => {},
        },
        "../search": { setSearchPeople: noop },
        "../user-entity": {
            addUserEntity: async () => {},
            pullUserEntities: async () => {},
            savedCGroups: async () => [],
            updateOrCreateUserEntities: async () => {},
        },
        "../user-entity/remote": { deleteUserEntity: async () => {} },
        "./cluster": {},
        "./crop": { regenerateFaceCrops: async () => {} },
        "./db": {
            clearMLDB: async () => {
                clearDBCalls++;
                indexes.clear();
            },
            resetFailedFileStatuses: async () => {},
            savedFaceIndex: async () => undefined,
            savedIndexCounts: async () => ({
                indexableCount: 0,
                indexedCount: indexes.size,
                failedCount: 0,
                clipCount: indexes.size,
                faceCount: 0,
            }),
        },
        "./ml-data": {
            fetchMLData: async (batch) => {
                const out = new Map();
                for (const id of batch.keys()) {
                    if (serverMLStore.has(id)) out.set(id, serverMLStore.get(id));
                }
                return out;
            },
            putMLData: async (file, raw, updatedAt) => {
                if (conflictOnce.has(file.id)) {
                    conflictOnce.delete(file.id);
                    const err = new Error("409");
                    err.status = 409;
                    throw err;
                }
                serverMLStore.set(file.id, { raw, updatedAt: updatedAt + 1 });
            },
            stripEmbeddingsFromMLData,
        },
        "./people": {
            _applyPersonSuggestionUpdates: async () => {},
            filterNamedPeople: () => [],
            reconstructPeopleState: async () => ({
                people: [],
                visiblePeople: [],
                personByFaceID: new Map(),
            }),
        },
        "./worker": { MLWorker },
        "ente-base/http": {
            isHTTPErrorWithStatus: (e, code) => e?.status === code,
        },
    };
    const indexCode = ts.transpileModule(
        fs.readFileSync(root + "index.ts", "utf8"),
        {
            compilerOptions: {
                target: ts.ScriptTarget.ES2022,
                module: ts.ModuleKind.CommonJS,
                esModuleInterop: true,
            },
        },
    ).outputText.replace(/import\.meta\.url/g, '"file:///ml/"');
    const mlIndex = {};
    vm.runInNewContext(
        indexCode,
        {
            exports: mlIndex,
            require: (n) => {
                if (!(n in indexModules)) throw Error("Unexpected import " + n);
                return indexModules[n];
            },
            Worker: class {},
            URL: class {},
            localStorage: localStorageMock,
            setTimeout,
            clearTimeout,
            Date,
            Promise,
            Map,
            Set,
        },
        { filename: "index.js" },
    );
    mlIndex.initML();
    await mlIndex.deleteAllEmbeddings({ reindexAfter: false });
    assert.equal(clearDBCalls, 1);
    assert.equal(clearBlobCacheCalls, 1);
    assert.equal("face" in serverMLStore.get(1).raw, false);
    assert.equal("clip" in serverMLStore.get(1).raw, false);
    assert.equal(serverMLStore.get(1).raw.custom.a, 1);
    assert.equal("clip" in serverMLStore.get(2).raw, false);
    assert.equal(serverMLStore.get(3).updatedAt, 30);
    assert.equal(localStorageMock.getItem("mlPausedAfterClear"), "1");
    await mlIndex.mlSync();
    assert.equal(workerIndexCalls, 0);
    await mlIndex.reindexEntireLibrary();
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(localStorageMock.getItem("mlPausedAfterClear"), null);
    assert.equal(workerIndexCalls, 1);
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
                "server embedding stripping preserves unknown fields",
                "delete server and local embeddings with 409 retry and reindex",
            ],
        }),
    );
})().catch((e) => {
    console.error(e.stack);
    process.exitCode = 1;
});
