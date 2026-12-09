import { decryptFileChunk } from "ente-base/crypto";
import { resolveFileDownloadSource } from "ente-base/file-download";
import type { EnteFile } from "ente-media/file";
import { fileFileName } from "ente-media/file-metadata";
import {
    parseVideoRange,
    ProgressiveVideoReader,
    type ProgressiveVideoSource,
} from "./progressive-video-core";

const workerPath = "/progressive-video-sw.js";
const videoPrefix = "/__ente_video__/";
let workerPromise: Promise<void> | undefined;

const ensureVideoWorker = () =>
    (workerPromise ??= (async () => {
        if (!window.isSecureContext || !("serviceWorker" in navigator))
            throw new Error("Progressive video requires service workers");
        const workers = navigator.serviceWorker;
        const existing = await workers.getRegistration("/");
        const workerURL = new URL(workerPath, location.origin).href;
        if (
            [existing?.active, existing?.installing, existing?.waiting].some(
                (worker) => worker && worker.scriptURL !== workerURL,
            )
        )
            throw new Error("Another service worker owns this application");
        await workers.register(workerPath, {
            scope: "/",
            updateViaCache: "none",
        });
        if (workers.controller?.scriptURL === workerURL) return;
        await new Promise<void>((resolve, reject) => {
            const cleanup = () => {
                clearTimeout(timer);
                workers.removeEventListener("controllerchange", changed);
            };
            const changed = () => {
                if (workers.controller?.scriptURL === workerURL) {
                    cleanup();
                    resolve();
                }
            };
            const timer = setTimeout(() => {
                cleanup();
                reject(new Error("Video worker did not take control"));
            }, 10000);
            workers.addEventListener("controllerchange", changed);
            changed();
        });
    })().catch((error: unknown) => {
        workerPromise = undefined;
        throw error;
    }));

interface VideoSession {
    reader: ProgressiveVideoReader;
    mime: string;
    ports: Set<MessagePort>;
}
const sessions = new Map<string, VideoSession>();
let listening = false;

const receiveRange = (event: MessageEvent) => {
    const data = event.data as
        | {
              type?: string;
              url?: string;
              range?: string | null;
              method?: string;
              probe?: boolean;
          }
        | null
        | undefined;
    if (
        data?.type !== "ente-video-range" ||
        !data.url ||
        !event.ports[0] ||
        event.source !== navigator.serviceWorker.controller
    )
        return;
    const port = event.ports[0];
    const session = sessions.get(data.url);
    if (!session) {
        port.postMessage(
            data.probe ? { type: "miss" } : { type: "headers", status: 410 },
        );
        port.close();
        return;
    }
    session.ports.add(port);
    const close = () => {
        session.ports.delete(port);
        port.close();
    };
    if (data.method !== "GET" && data.method !== "HEAD") {
        port.postMessage({ type: "headers", status: 405 });
        close();
        return;
    }
    const range = parseVideoRange(
        data.method === "HEAD" ? null : (data.range ?? null),
        session.reader.length,
    );
    if (!range) {
        port.postMessage({
            type: "headers",
            status: 416,
            headers: { "Content-Range": `bytes */${session.reader.length}` },
        });
        close();
        return;
    }
    const { start, end, partial } = range;
    port.postMessage({
        type: "headers",
        status: partial ? 206 : 200,
        headers: {
            "Content-Type": session.mime,
            "Content-Length": String(end - start),
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            ...(partial && {
                "Content-Range": `bytes ${start}-${end - 1}/${session.reader.length}`,
            }),
        },
    });
    if (data.method === "HEAD") {
        close();
        return;
    }
    const iterator = session.reader.read(start, end);
    let cancelled = false;
    let pending = false;
    port.onmessage = ({ data }: MessageEvent<{ type: string }>) => {
        if (data.type === "cancel") {
            cancelled = true;
            void iterator.return(undefined).catch(() => undefined);
            close();
        } else if (data.type === "pull" && !pending && !cancelled) {
            pending = true;
            void iterator
                .next()
                .then((next) => {
                    if (cancelled) return;
                    if (next.done) {
                        port.postMessage({ type: "end" });
                        close();
                    } else
                        port.postMessage(
                            { type: "chunk", bytes: next.value.buffer },
                            [next.value.buffer],
                        );
                })
                .catch(() => {
                    if (!cancelled) {
                        port.postMessage({ type: "error" });
                        close();
                    }
                })
                .finally(() => {
                    pending = false;
                });
        }
    };
    port.start();
};

const rangedTransport = (file: EnteFile) => {
    let source: ReturnType<typeof resolveFileDownloadSource> | undefined;
    const current = (signal: AbortSignal) =>
        (source ??= resolveFileDownloadSource(file.id, signal).catch(
            (error: unknown) => {
                source = undefined;
                throw error;
            },
        ));
    return async (
        start: number,
        end: number,
        signal: AbortSignal,
    ): Promise<Uint8Array<ArrayBuffer>> => {
        const controller = new AbortController();
        const abort = () => controller.abort(signal.reason);
        signal.addEventListener("abort", abort, { once: true });
        if (signal.aborted) abort();
        const timer = setTimeout(
            () => controller.abort(new Error("Video range timed out")),
            30000,
        );
        try {
            for (let attempt = 0; attempt < 2; attempt++) {
                const promise = current(controller.signal);
                const remote = await promise;
                const response = await fetch(remote.url, {
                    headers: {
                        ...remote.headers,
                        Range: `bytes=${start}-${end}`,
                    },
                    signal: controller.signal,
                });
                if (
                    (response.status === 401 || response.status === 403) &&
                    attempt === 0
                ) {
                    await response.body?.cancel();
                    if (source === promise) source = undefined;
                    continue;
                }
                if (response.status !== 206) {
                    await response.body?.cancel();
                    throw new Error(
                        "Encrypted origin does not support byte ranges",
                    );
                }
                const contentRange = response.headers.get("Content-Range");
                if (
                    contentRange &&
                    contentRange !==
                        `bytes ${start}-${end}/${file.info!.fileSize!}`
                ) {
                    await response.body?.cancel();
                    throw new Error("Mismatched encrypted range");
                }
                const reader = response.body?.getReader();
                if (!reader) throw new Error("Missing encrypted range body");
                const bytes = new Uint8Array(end - start + 1);
                let offset = 0;
                try {
                    while (true) {
                        const next = await reader.read();
                        if (next.done) break;
                        if (offset + next.value.length > bytes.length)
                            throw new Error("Oversized encrypted range");
                        bytes.set(next.value, offset);
                        offset += next.value.length;
                    }
                } catch (error) {
                    await reader.cancel().catch(() => undefined);
                    throw error;
                }
                if (offset !== bytes.length)
                    throw new Error("Truncated encrypted range");
                return bytes;
            }
            throw new Error("Unable to refresh encrypted video URL");
        } finally {
            clearTimeout(timer);
            signal.removeEventListener("abort", abort);
        }
    };
};

export const videoMimeType = (extension: string) => {
    if (extension !== "mov" || typeof document === "undefined")
        return "video/mp4";
    const probe = document.createElement("video");
    if (!probe.canPlayType("video/quicktime") && probe.canPlayType("video/mp4"))
        return "video/mp4";
    return "video/quicktime";
};

/** Caller gates this to authenticated internal users; public links keep full downloads. */
export const openProgressiveVideo = async (
    file: EnteFile,
    signal?: AbortSignal,
): Promise<ProgressiveVideoSource | undefined> => {
    const extension = /\.(mp4|m4v|mov)$/i
        .exec(fileFileName(file))?.[1]
        ?.toLowerCase();
    if (!extension || !file.info?.fileSize) return undefined;
    await ensureVideoWorker();
    if (signal?.aborted) throw new DOMException("Video aborted", "AbortError");
    const reader = new ProgressiveVideoReader({
        encryptedSize: file.info.fileSize,
        read: rangedTransport(file),
        decrypt: (index, record, xor, final) =>
            decryptFileChunk(
                file.file.decryptionHeader,
                file.key,
                index,
                record,
                xor,
                final,
            ),
    });
    const abort = () => reader.dispose();
    signal?.addEventListener("abort", abort, { once: true });
    if (signal?.aborted) abort();
    try {
        await reader.prepare();
    } catch (error) {
        signal?.removeEventListener("abort", abort);
        reader.dispose();
        throw error;
    }
    const url = new URL(
        `${videoPrefix}${crypto.randomUUID()}/original.${extension}`,
        location.origin,
    ).href;
    const session: VideoSession = {
        reader,
        mime: videoMimeType(extension),
        ports: new Set(),
    };
    if (!listening) {
        navigator.serviceWorker.addEventListener("message", receiveRange);
        listening = true;
    }
    sessions.set(url, session);
    reader.start();
    return {
        url,
        failure: reader.failure,
        dispose: () => {
            signal?.removeEventListener("abort", abort);
            reader.dispose();
            sessions.delete(url);
            for (const port of session.ports) {
                port.postMessage({ type: "error" });
                port.close();
            }
            session.ports.clear();
        },
    };
};
