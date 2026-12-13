import { proxy, transfer } from "comlink";
import { ensureLocalUser } from "ente-accounts/services/user";
import { isDesktop } from "ente-base/app";
import { blobCache, clearBlobCache } from "ente-base/blob-cache";
import { ensureElectron } from "ente-base/electron";
import { isHTTPErrorWithStatus } from "ente-base/http";
import log from "ente-base/log";
import type { CLIPRuntimeStatus } from "ente-base/types/ipc";
import { ComlinkWorker } from "ente-base/worker/comlink-worker";
import type { ProcessableUploadItem } from "ente-gallery/services/upload";
import { createUtilityProcess } from "ente-gallery/utils/native-worker";
import type { EnteFile } from "ente-media/file";
import { FileType } from "ente-media/file-type";
import { ensureMasterKeyFromSession } from "ente-new/photos/services/account-keys";
import { throttled, wait } from "ente-utils/promise";
import pDebounce from "p-debounce";
import { savedCollectionFiles, savedTrashItems } from "../photos-fdb";
import { getRemoteFlag, updateRemoteFlag } from "../remote-store";
import { setSearchPeople } from "../search";
import {
    addUserEntity,
    pullUserEntities,
    savedCGroups,
    updateOrCreateUserEntities,
    type CGroup,
} from "../user-entity";
import { deleteUserEntity } from "../user-entity/remote";
import type { ClusterFacesReason, FaceCluster } from "./cluster";
import { regenerateFaceCrops } from "./crop";
import { clearMLDB, savedFaceIndex, savedIndexCounts } from "./db";
import { fileIDFromFaceID } from "./face";
import {
    fetchMLData,
    putMLData,
    stripEmbeddingsFromMLData,
} from "./ml-data";
import {
    _applyPersonSuggestionUpdates,
    filterNamedPeople,
    reconstructPeopleState,
    type CGroupPerson,
    type PeopleState,
    type PersonSuggestionUpdates,
} from "./people";
import { MLWorker, type MLWorkerActivity } from "./worker";
import type { CLIPMatches } from "./worker-types";

class MLState {
    isMLEnabled = false;
    comlinkWorker: Promise<ComlinkWorker<typeof MLWorker>> | undefined;
    isSyncing = false;
    clearingProgress:
        | {
              processed: number;
              total: number;
              clearedCount: number;
              failedCount: number;
          }
        | undefined;
    mlStatusListeners: (() => void)[] = [];
    mlStatusSnapshot: MLStatus | undefined;
    peopleStateListeners: (() => void)[] = [];
    peopleStateSnapshot: PeopleState | undefined;
    inFlightFaceCropRegens = new Map<number, Promise<void>>();
    faceCropObjectURLCache = new Map<string, string>();
}

let _state = new MLState();
// Reinitializing would erase people until the next sync.
let _didInitML = false;

const worker = () =>
    (_state.comlinkWorker ??= createComlinkWorker()).then((cw) => cw.remote);

const createComlinkWorker = async () => {
    const electron = ensureElectron();
    const delegate = {
        workerDidUpdateStatus,
        workerDidUnawaitedIndex,
        workerDidLoseElectronPort,
    };

    const messagePort = await createUtilityProcess(electron, "ml");

    let worker: Worker | undefined;
    try {
        worker = new Worker(new URL("worker.ts", import.meta.url));
        const cw = new ComlinkWorker<typeof MLWorker>("ML", worker);

        await cw.remote.then((w) =>
            w.init(transfer(messagePort, [messagePort]), proxy(delegate)),
        );
        return cw;
    } catch (error) {
        messagePort.close();
        worker?.terminate();
        throw error;
    }
};

export const terminateMLWorker = async () => {
    if (_state.comlinkWorker) {
        await _state.comlinkWorker.then(
            (cw) => cw.terminate(),
            (error: unknown) =>
                log.warn(
                    "ML worker initialization failed before shutdown",
                    error,
                ),
        );
        _state.comlinkWorker = undefined;
    }
};

export const isMLSupported = isDesktop;

export const initML = () => {
    if (_didInitML) return;
    _state.isMLEnabled = isMLEnabledLocal();
    resetPeopleStateSnapshot();
    _didInitML = true;
};

// Terminate the worker first; each context caches its own IDB connection.
export const logoutML = async () => {
    [..._state.faceCropObjectURLCache.values()].forEach((url) =>
        URL.revokeObjectURL(url),
    );
    _state = new MLState();
    _didInitML = false;
    setMLPausedAfterClear(false);
    await clearMLDB();
};

const clearLocalMLState = async () => {
    await terminateMLWorker();
    [..._state.faceCropObjectURLCache.values()].forEach((url) =>
        URL.revokeObjectURL(url),
    );
    _state.faceCropObjectURLCache.clear();
    _state.inFlightFaceCropRegens.clear();
    setSearchPeople([]);
    resetPeopleStateSnapshot();
    await Promise.all([clearMLDB(), clearBlobCache("face-crops")]);
};

/**
 * Delete all ML embeddings (`clip` and `face`) from both the remote Ente
 * server (`mldata`) and local IndexedDB / caches. Optionally restarts a fresh
 * full-resolution re-index afterwards.
 */
export const deleteAllEmbeddings = async (options?: {
    reindexAfter?: boolean;
}) => {
    if (!_state.isMLEnabled) return;
    if (_state.clearingProgress) return;

    _state.isSyncing = false;
    await clearLocalMLState();

    const fileByID = new Map<number, EnteFile>();
    for (const file of await savedCollectionFiles()) {
        fileByID.set(file.id, file);
    }
    for (const item of await savedTrashItems()) {
        fileByID.set(item.file.id, item.file);
    }
    const allFiles = [...fileByID.values()];
    _state.clearingProgress = {
        processed: 0,
        total: allFiles.length,
        clearedCount: 0,
        failedCount: 0,
    };
    setMLPausedAfterClear(true);
    triggerStatusUpdate();

    try {
        for (let offset = 0; offset < allFiles.length; offset += 800) {
            const chunk = allFiles.slice(offset, offset + 800);
            const remoteMaps = await Promise.all(
                [0, 200, 400, 600].map(async (start) => {
                    const batch = chunk.slice(start, start + 200);
                    if (!batch.length) return [];
                    const map = await fetchMLData(
                        new Map(batch.map((f) => [f.id, f])),
                    );
                    return [...map.entries()];
                }),
            );

            const toUpdate = remoteMaps
                .flat()
                .map(([fileID, data]) => ({
                    file: fileByID.get(fileID)!,
                    data,
                    strippedResult: stripEmbeddingsFromMLData(data.raw),
                }))
                .filter((entry) => entry.file && entry.strippedResult.changed);

            for (let u = 0; u < toUpdate.length; u += 12) {
                await Promise.all(
                    toUpdate
                        .slice(u, u + 12)
                        .map(async ({ file, data, strippedResult }) => {
                            try {
                                await putMLData(
                                    file,
                                    strippedResult.stripped,
                                    data.updatedAt ?? 0,
                                );
                                if (_state.clearingProgress) {
                                    _state.clearingProgress.clearedCount++;
                                }
                            } catch (e) {
                                if (isHTTPErrorWithStatus(e, 403)) {
                                    return;
                                }
                                if (isHTTPErrorWithStatus(e, 409)) {
                                    try {
                                        const fresh = await fetchMLData(
                                            new Map([[file.id, file]]),
                                        );
                                        const latest = fresh.get(file.id);
                                        if (latest) {
                                            const retryStripped =
                                                stripEmbeddingsFromMLData(
                                                    latest.raw,
                                                );
                                            if (retryStripped.changed) {
                                                await putMLData(
                                                    file,
                                                    retryStripped.stripped,
                                                    latest.updatedAt ?? 0,
                                                );
                                                if (_state.clearingProgress) {
                                                    _state.clearingProgress
                                                        .clearedCount++;
                                                }
                                            }
                                            return;
                                        }
                                    } catch {
                                        // Fall through to failure count.
                                    }
                                }
                                log.warn(
                                    `Failed to clear server mldata for file ${file.id}`,
                                    e,
                                );
                                if (_state.clearingProgress) {
                                    _state.clearingProgress.failedCount++;
                                }
                            }
                        }),
                );
                triggerStatusUpdate();
            }

            if (_state.clearingProgress) {
                _state.clearingProgress.processed = Math.min(
                    allFiles.length,
                    offset + chunk.length,
                );
                triggerStatusUpdate();
            }
            await wait(0);
        }
    } finally {
        _state.clearingProgress = undefined;
    }

    if (options?.reindexAfter) {
        await reindexEntireLibrary();
    } else {
        await updateMLStatusSnapshot();
    }
};

/**
 * Reset local ML indexes (resuming if previously paused after clear) and run
 * a fresh indexing/sync pass across the library.
 */
export const reindexEntireLibrary = async () => {
    if (!_state.isMLEnabled) return;
    if (_state.clearingProgress) return;
    setMLPausedAfterClear(false);
    _state.isSyncing = false;
    await clearLocalMLState();
    setInterimScheduledStatus();
    await updateMLStatusSnapshot();
    void mlSync("ml-sync");
};

export const isMLEnabled = () => _state.isMLEnabled;
export const enableML = async () => {
    setMLPausedAfterClear(false);
    await updateIsMLEnabledRemote(true);
    setIsMLEnabledLocal(true);
    _state.isMLEnabled = true;
    setInterimScheduledStatus();
    resetPeopleStateSnapshot();
    void updateMLStatusSnapshot().then(() => mlSync("enable-ml"));
};

export const disableML = async () => {
    setMLPausedAfterClear(false);
    await updateIsMLEnabledRemote(false);
    setIsMLEnabledLocal(false);
    _state.isMLEnabled = false;
    _state.isSyncing = false;
    await terminateMLWorker();
    triggerStatusUpdate();
    resetPeopleStateSnapshot();
};

const mlPausedAfterClearKey = "mlPausedAfterClear";

const isMLPausedAfterClear = () =>
    localStorage.getItem(mlPausedAfterClearKey) == "1";

const setMLPausedAfterClear = (paused: boolean) =>
    paused
        ? localStorage.setItem(mlPausedAfterClearKey, "1")
        : localStorage.removeItem(mlPausedAfterClearKey);

const mlLocalKey = "mlEnabled";

const isMLEnabledLocal = () => localStorage.getItem(mlLocalKey) == "1";

const setIsMLEnabledLocal = (enabled: boolean) =>
    enabled
        ? localStorage.setItem(mlLocalKey, "1")
        : localStorage.removeItem(mlLocalKey);

// This legacy key now controls all ML, not only face search.
const mlRemoteKey = "faceSearchEnabled";

const getIsMLEnabledRemote = () => getRemoteFlag(mlRemoteKey);

const updateIsMLEnabledRemote = (enabled: boolean) =>
    updateRemoteFlag(mlRemoteKey, enabled);

export const pullMLStatus = async () => {
    _state.isMLEnabled = await getIsMLEnabledRemote();
    setIsMLEnabledLocal(_state.isMLEnabled);
    return updateMLStatusSnapshot();
};

export const mlSync = async (reason: ClusterFacesReason = "ml-sync") => {
    if (!_state.isMLEnabled) return;
    if (_state.clearingProgress || isMLPausedAfterClear()) return;
    if (_state.isSyncing) return;
    _state.isSyncing = true;

    try {
        // Keep the order: files, faces, cgroups, clusters, then people.
        await worker().then((w) => w.index());

        await updateClustersAndPeople(reason);
    } finally {
        _state.isSyncing = false;
    }
};

const updateClustersAndPeople = async (reason: ClusterFacesReason) => {
    const masterKey = await ensureMasterKeyFromSession();

    await pullUserEntities("cgroup", masterKey);

    await (await worker()).clusterFaces(masterKey, reason);

    await updatePeopleState();
};

// Uploads arrive one by one; avoid reclustering after every file.
const debounceUpdateClustersAndPeople = pDebounce(
    updateClustersAndPeople,
    30 * 1e3,
);

const workerDidLoseElectronPort = () => {
    log.error("Discarding the ML worker since its utility process exited");
    void terminateMLWorker();
};

const workerDidUnawaitedIndex = () =>
    void debounceUpdateClustersAndPeople("live-upload-index");

export const indexNewUpload = (
    file: EnteFile,
    processableUploadItem: ProcessableUploadItem,
) => {
    if (!isMLEnabled()) return;
    if (!isDesktop) return;
    if (file.metadata.fileType != FileType.image) return;
    log.debug(() => ["ml/liveq", { file, processableUploadItem }]);
    void worker().then((w) => w.onUpload(file, processableUploadItem));
};

export interface MLDetails {
    nClipIndexed: number;
    nFaceIndexed: number;
    nPendingFiles: number;
    nFailedFiles: number;
    pausedAfterClear?: boolean;
    clearing?: {
        processed: number;
        total: number;
        clearedCount: number;
        failedCount: number;
    };
    currentStage?: MLWorkerActivity["stage"] | "clustering" | "clearing_server";
    currentItem?: string;
    activeItemsCount?: number;
    hydratingProcessed?: number;
    hydratingTotal?: number;
    runtime?: CLIPRuntimeStatus;
}

export type MLStatus =
    | { phase: "disabled" }
    | {
          phase: "scheduled" | "indexing" | "fetching" | "clustering" | "done";
          phaseFailed?: boolean;
          nSyncedFiles: number;
          nTotalFiles: number;
          details?: MLDetails;
      };

export const mlStatusSubscribe = (onChange: () => void): (() => void) => {
    _state.mlStatusListeners.push(onChange);
    return () => {
        _state.mlStatusListeners = _state.mlStatusListeners.filter(
            (l) => l != onChange,
        );
    };
};

export const mlStatusSnapshot = (): MLStatus | undefined => {
    if (!isMLSupported) return undefined;

    const result = _state.mlStatusSnapshot;
    if (!result) triggerStatusUpdate();
    return result;
};

const triggerStatusUpdate = () => void updateMLStatusSnapshot();

const updateMLStatusSnapshot = async () =>
    setMLStatusSnapshot(await getMLStatus());

/** Trigger an immediate refresh of the ML status snapshot. */
export const refreshMLStatus = () => {
    if (_state.isMLEnabled) void updateMLStatusSnapshot();
};

const setMLStatusSnapshot = (snapshot: MLStatus) => {
    _state.mlStatusSnapshot = snapshot;
    _state.mlStatusListeners.forEach((l) => l());
};

const getMLStatus = async (): Promise<MLStatus> => {
    if (!_state.isMLEnabled) return { phase: "disabled" };

    if (_state.clearingProgress) {
        const clearing = { ..._state.clearingProgress };
        return {
            phase: "indexing",
            nSyncedFiles: clearing.processed,
            nTotalFiles: clearing.total,
            details: {
                nClipIndexed: 0,
                nFaceIndexed: 0,
                nPendingFiles: 0,
                nFailedFiles: clearing.failedCount,
                clearing,
                currentStage: "clearing_server",
            },
        };
    }

    if (isMLPausedAfterClear()) {
        const { indexedCount, indexableCount, failedCount, clipCount, faceCount } =
            await savedIndexCounts();
        return {
            phase: "done",
            nSyncedFiles: indexedCount,
            nTotalFiles: indexableCount + indexedCount,
            details: {
                nClipIndexed: clipCount,
                nFaceIndexed: faceCount,
                nPendingFiles: indexableCount,
                nFailedFiles: failedCount,
                pausedAfterClear: true,
                currentStage: "idle",
            },
        };
    }

    const w = await worker();

    const [
        clusteringProgress,
        state,
        activity,
        runtime,
        { indexedCount, indexableCount, failedCount, clipCount, faceCount },
    ] = await Promise.all([
        w.clusteringProgress,
        w.state,
        w.activity,
        w.getRuntimeStatus(),
        savedIndexCounts(),
    ]);

    if (clusteringProgress) {
        return {
            phase: "clustering",
            nSyncedFiles: clusteringProgress.completed,
            nTotalFiles: clusteringProgress.total,
            details: {
                nClipIndexed: clipCount,
                nFaceIndexed: faceCount,
                nPendingFiles: indexableCount,
                nFailedFiles: failedCount,
                currentStage: "clustering",
                runtime,
            },
        };
    }

    // Live uploads lack file-status rows, so worker state wins over counts.
    let phase: MLStatus["phase"];
    let phaseFailed = false;
    if (state == "indexing" || state == "fetching") {
        phase = state;
    } else if (state == "init" || indexableCount > 0) {
        phase = "scheduled";
    } else {
        phase = "done";
        phaseFailed = failedCount > indexedCount && failedCount > 500;
    }

    return {
        phase,
        phaseFailed,
        nSyncedFiles: indexedCount,
        nTotalFiles: indexableCount + indexedCount,
        details: {
            nClipIndexed: clipCount,
            nFaceIndexed: faceCount,
            nPendingFiles: indexableCount,
            nFailedFiles: failedCount,
            currentStage: activity.stage,
            currentItem: activity.currentItem,
            activeItemsCount: activity.activeItemsCount,
            hydratingProcessed: activity.hydratingProcessed,
            hydratingTotal: activity.hydratingTotal,
            runtime,
        },
    };
};

const setInterimScheduledStatus = () => {
    let nSyncedFiles = 0,
        nTotalFiles = 0;
    if (
        _state.mlStatusSnapshot &&
        _state.mlStatusSnapshot.phase != "disabled"
    ) {
        ({ nSyncedFiles, nTotalFiles } = _state.mlStatusSnapshot);
    }
    setMLStatusSnapshot({ phase: "scheduled", nSyncedFiles, nTotalFiles });
};

const workerDidUpdateStatus = throttled(updateMLStatusSnapshot, 500);

export const peopleStateSubscribe = (onChange: () => void): (() => void) => {
    _state.peopleStateListeners.push(onChange);
    return () => {
        _state.peopleStateListeners = _state.peopleStateListeners.filter(
            (l) => l != onChange,
        );
    };
};

// Undefined means disabled; an empty state means enabled but loading or empty.
const resetPeopleStateSnapshot = () =>
    setPeopleStateSnapshot(
        _state.isMLEnabled
            ? {
                  people: [],
                  visiblePeople: [],
                  personByFaceID: new Map(),
                  filesWithUnassignedFaces: new Set(),
              }
            : undefined,
    );

export const peopleStateSnapshot = () => _state.peopleStateSnapshot;

const updatePeopleState = async () => {
    const state = await reconstructPeopleState();

    setSearchPeople(filterNamedPeople(state.visiblePeople));

    setPeopleStateSnapshot(state);
};

const setPeopleStateSnapshot = (snapshot: PeopleState | undefined) => {
    _state.peopleStateSnapshot = snapshot;
    _state.peopleStateListeners.forEach((l) => l());
};

export const clipMatches = (
    searchPhrase: string,
): Promise<CLIPMatches | undefined> =>
    worker().then((w) => w.clipMatches(searchPhrase));

export interface AnnotatedFaceID {
    faceID: string;
    personID: string;
    personName: string | undefined;
    isIgnored: boolean;
}

export const getAnnotatedFacesForFile = async (
    file: EnteFile,
): Promise<AnnotatedFaceID[]> => {
    if (!isMLEnabled()) return [];

    const index = await savedFaceIndex(file.id);
    if (!index) return [];

    const personByFaceID = _state.peopleStateSnapshot?.personByFaceID;
    if (!personByFaceID) return [];

    const sortableFaces: [AnnotatedFaceID, number, boolean][] = [];
    for (const { faceID, score } of index.faces) {
        const person = personByFaceID.get(faceID);
        if (!person) continue;
        sortableFaces.push([
            {
                faceID,
                personID: person.id,
                personName: person.name,
                isIgnored: person.type == "cgroup" && person.isHidden,
            },
            score,
            person.type == "cgroup",
        ]);
    }

    sortableFaces.sort((a, b) => {
        if (a[0].isIgnored != b[0].isIgnored) return a[0].isIgnored ? 1 : -1;
        if (a[2] != b[2]) return a[2] ? -1 : 1;
        return b[1] - a[1];
    });
    return sortableFaces.map(([f]) => f);
};

export const faceCrop = async (faceID: string, file: EnteFile) => {
    // Returned object URLs are cache-owned; callers must not revoke them.
    let inFlight = _state.inFlightFaceCropRegens.get(file.id);

    if (!inFlight) {
        inFlight = regenerateFaceCropsIfNeeded(file);
        _state.inFlightFaceCropRegens.set(file.id, inFlight);
    }

    await inFlight;

    let url = _state.faceCropObjectURLCache.get(faceID);
    if (!url) {
        const cache = await blobCache("face-crops");
        const blob = await cache.get(faceID);
        if (blob) {
            url = URL.createObjectURL(blob);
            if (url) _state.faceCropObjectURLCache.set(faceID, url);
        }
    }

    return url;
};

const regenerateFaceCropsIfNeeded = async (file: EnteFile) => {
    const index = await savedFaceIndex(file.id);
    if (!index) return;

    const cache = await blobCache("face-crops");
    const faceIDs = index.faces.map((f) => f.faceID);
    let needsRegen = false;
    for (const id of faceIDs) if (!(await cache.has(id))) needsRegen = true;

    if (needsRegen) await regenerateFaceCrops(file, index);
};

export const addCGroup = async (name: string, cluster: FaceCluster) => {
    const id = await addUserEntity(
        "cgroup",
        {
            name,
            assigned: [cluster],
            isHidden: false,
            isPinned: false,
            hideFromMemories: false,
        },
        await ensureMasterKeyFromSession(),
    );
    await mlSync("add-cgroup");
    return id;
};

export const addClusterToCGroup = async (
    cgroup: CGroup,
    cluster: FaceCluster,
) => {
    const clusterFaceIDs = new Set(cluster.faces);
    const assigned = cgroup.data.assigned.concat([cluster]);
    const rejectedFaceIDs = cgroup.data.rejectedFaceIDs.filter(
        (id) => !clusterFaceIDs.has(id),
    );

    await updateOrCreateUserEntities(
        "cgroup",
        [{ ...cgroup, data: { ...cgroup.data, assigned, rejectedFaceIDs } }],
        await ensureMasterKeyFromSession(),
    );
    return mlSync("add-cluster-to-cgroup");
};

export const renameCGroup = async (cgroup: CGroup, name: string) => {
    await updateOrCreateUserEntities(
        "cgroup",
        [{ ...cgroup, data: { ...cgroup.data, name } }],
        await ensureMasterKeyFromSession(),
    );
    return mlSync("rename-cgroup");
};

export const deleteCGroup = async ({ id }: CGroup) => {
    await deleteUserEntity(id);
    return mlSync("delete-cgroup");
};

const setCGroupPinned = async (cgroup: CGroup, isPinned: boolean) => {
    await updateOrCreateUserEntities(
        "cgroup",
        [{ ...cgroup, data: { ...cgroup.data, isPinned } }],
        await ensureMasterKeyFromSession(),
    );
    return mlSync("set-cgroup-pinned");
};

export const pinCGroup = async (cgroup: CGroup) =>
    setCGroupPinned(cgroup, true);

export const unpinCGroup = async (cgroup: CGroup) =>
    setCGroupPinned(cgroup, false);

export interface ManualPersonAssignmentResult {
    addedFileIDs: number[];
    alreadyAssignedFileIDs: number[];
}

export const addManualFileAssignmentsToPerson = async (
    personID: string,
    fileIDs: Iterable<number>,
): Promise<ManualPersonAssignmentResult> => {
    if (!isMLEnabled()) return { addedFileIDs: [], alreadyAssignedFileIDs: [] };

    const uniqueFileIDs = [...new Set(fileIDs)].filter(
        (id) => typeof id == "number" && !isNaN(id),
    );
    if (!uniqueFileIDs.length)
        return { addedFileIDs: [], alreadyAssignedFileIDs: [] };

    const cgroup = (await savedCGroups()).find((c) => c.id == personID);
    if (!cgroup)
        throw new Error(
            `addManualFileAssignmentsToPerson: missing cgroup ${personID}`,
        );

    const existingClusterFileIDs = new Set<number>();
    for (const cluster of cgroup.data.assigned) {
        for (const faceID of cluster.faces) {
            const fileID = fileIDFromFaceID(faceID);
            if (fileID) existingClusterFileIDs.add(fileID);
        }
    }

    const manualFileIDs = new Set(cgroup.data.manuallyAssigned);

    const addedFileIDs: number[] = [];
    const alreadyAssignedFileIDs: number[] = [];
    for (const id of uniqueFileIDs) {
        if (existingClusterFileIDs.has(id) || manualFileIDs.has(id)) {
            alreadyAssignedFileIDs.push(id);
        } else {
            addedFileIDs.push(id);
        }
    }

    if (!addedFileIDs.length) return { addedFileIDs, alreadyAssignedFileIDs };

    const masterKey = await ensureMasterKeyFromSession();
    await updateOrCreateUserEntities(
        "cgroup",
        [
            {
                ...cgroup,
                data: {
                    ...cgroup.data,
                    manuallyAssigned: [...manualFileIDs, ...addedFileIDs],
                },
            },
        ],
        masterKey,
    );

    await pullUserEntities("cgroup", masterKey);
    await updatePeopleState();

    return { addedFileIDs, alreadyAssignedFileIDs };
};

export const suggestionsAndChoicesForPerson = async (person: CGroupPerson) =>
    worker().then((w) =>
        // Workers cannot read the browser session.
        w.suggestionsAndChoicesForPerson(person, ensureLocalUser().id),
    );

export const applyPersonSuggestionUpdates = async (
    cgroup: CGroup,
    updates: PersonSuggestionUpdates,
) => {
    await _applyPersonSuggestionUpdates(
        cgroup,
        updates,
        await ensureMasterKeyFromSession(),
    );
    return mlSync("apply-person-suggestion-updates");
};

export const ignoreCluster = async (cluster: FaceCluster) => {
    await addUserEntity(
        "cgroup",
        {
            name: "",
            assigned: [cluster],
            isHidden: true,
            isPinned: false,
            hideFromMemories: false,
        },
        await ensureMasterKeyFromSession(),
    );
    return mlSync("ignore-cluster");
};
