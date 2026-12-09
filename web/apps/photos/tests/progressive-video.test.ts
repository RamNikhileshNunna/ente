import {
    encryptStreamBytes,
    encryptStreamChunk,
    generateBlobOrStreamKey,
    initChunkEncryption,
} from "ente-base/crypto/libsodium";
import { decryptFileChunk } from "ente-base/crypto/random-access";
import { streamEncryptionChunkSize as chunkSize } from "ente-base/crypto/types";
import { videoMimeType } from "ente-gallery/services/progressive-video";
import {
    parseVideoRange,
    ProgressiveVideoReader,
} from "ente-gallery/services/progressive-video-core";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import vm from "node:vm";
import { describe, expect, test, vi } from "vitest";

const box = (type: string, payload: Uint8Array<ArrayBuffer>) => {
    const bytes = new Uint8Array(payload.length + 8);
    new DataView(bytes.buffer).setUint32(0, bytes.length);
    bytes.set(new TextEncoder().encode(type), 4);
    bytes.set(payload, 8);
    return bytes;
};
const join = (...parts: Uint8Array<ArrayBuffer>[]) => {
    const bytes = new Uint8Array(
        parts.reduce((sum, part) => sum + part.length, 0),
    );
    let offset = 0;
    for (const part of parts) {
        bytes.set(part, offset);
        offset += part.length;
    }
    return bytes;
};

const fixture = async (tail: boolean, maxCachedChunks?: number) => {
    const moov = box("moov", box("mvhd", new Uint8Array(100)));
    const mdat = box("mdat", new Uint8Array(chunkSize * 3 + 123).fill(42));
    const ftyp = box("ftyp", new Uint8Array(16));
    const plain = tail ? join(ftyp, mdat, moov) : join(ftyp, moov, mdat);
    const key = await generateBlobOrStreamKey();
    const encrypted = await encryptStreamBytes(plain, key);
    const read = vi.fn<
        (
            start: number,
            end: number,
            signal: AbortSignal,
        ) => Promise<Uint8Array<ArrayBuffer>>
    >((start, end) =>
        Promise.resolve(encrypted.encryptedData.slice(start, end + 1)),
    );
    const onProgress = vi.fn();
    const reader = new ProgressiveVideoReader({
        encryptedSize: encrypted.encryptedData.length,
        read,
        decrypt: (index, record, xor, final) =>
            decryptFileChunk(
                encrypted.decryptionHeader,
                key,
                index,
                record,
                xor,
                final,
            ),
        onProgress,
        ...(maxCachedChunks && { maxCachedChunks }),
    });
    return { reader, read, onProgress, plain, encrypted };
};
const collect = async (
    reader: ProgressiveVideoReader,
    start: number,
    end: number,
) => {
    const parts: Uint8Array<ArrayBuffer>[] = [];
    for await (const part of reader.read(start, end)) parts.push(part);
    return join(...parts);
};

describe("authenticated random-access secretstream records", () => {
    test("decrypts out of order and rejects MAC, nonce and final-tag corruption", async () => {
        const key = await generateBlobOrStreamKey();
        const init = await initChunkEncryption(key);
        const plain = [
            new Uint8Array(64).fill(1),
            new Uint8Array(64).fill(2),
            new Uint8Array(7).fill(3),
        ];
        const records: Uint8Array<ArrayBuffer>[] = [];
        for (let i = 0; i < plain.length; i++)
            records.push(
                await encryptStreamChunk(
                    plain[i]!,
                    init.pushState,
                    i === plain.length - 1,
                ),
            );
        const xor = new Uint8Array(8);
        for (const record of records.slice(0, 2))
            record.slice(-16, -8).forEach((value, i) => {
                xor[i] = xor[i]! ^ value;
            });
        expect(
            await decryptFileChunk(
                init.decryptionHeader,
                key,
                2,
                records[2]!,
                xor,
                true,
            ),
        ).toEqual(plain[2]);
        expect(
            await decryptFileChunk(
                init.decryptionHeader,
                key,
                0,
                records[0]!,
                new Uint8Array(8),
                false,
            ),
        ).toEqual(plain[0]);
        const wrong = xor.slice();
        wrong[0] = wrong[0]! ^ 1;
        await expect(
            decryptFileChunk(
                init.decryptionHeader,
                key,
                2,
                records[2]!,
                wrong,
                true,
            ),
        ).rejects.toThrow();
        await expect(
            decryptFileChunk(
                init.decryptionHeader,
                key,
                2,
                records[2]!,
                xor,
                false,
            ),
        ).rejects.toThrow();
        const corrupt = records[2]!.slice();
        corrupt[0] = corrupt[0]! ^ 1;
        await expect(
            decryptFileChunk(init.decryptionHeader, key, 2, corrupt, xor, true),
        ).rejects.toThrow();
    });
});

describe("progressive video reader", () => {
    test("opens front moov after one record and streams without MAC probes", async () => {
        const { reader, read, plain } = await fixture(false);
        try {
            await reader.prepare();
            expect(read).toHaveBeenCalledTimes(1);
            expect(await collect(reader, 0, plain.length)).toEqual(plain);
            expect(
                read.mock.calls.every(([start, end]) => end - start + 1 > 8),
            ).toBe(true);
        } finally {
            reader.dispose();
        }
    });

    test("opens trailing moov without downloading the middle; seeks both ways", async () => {
        const { reader, read, plain } = await fixture(true);
        try {
            await reader.prepare();
            const recordSize = chunkSize + 17;
            expect(
                read.mock.calls
                    .filter(([start, end]) => end - start + 1 > 8)
                    .map(([start]) => Math.floor(start / recordSize)),
            ).toEqual([0, 3]);
            expect(
                await collect(reader, chunkSize * 2 + 11, chunkSize * 2 + 100),
            ).toEqual(plain.slice(chunkSize * 2 + 11, chunkSize * 2 + 100));
            expect(await collect(reader, 17, 100)).toEqual(
                plain.slice(17, 100),
            );
            expect(await collect(reader, chunkSize - 5, chunkSize + 5)).toEqual(
                plain.slice(chunkSize - 5, chunkSize + 5),
            );
        } finally {
            reader.dispose();
        }
    });

    test("deduplicates concurrent reads and bounds the plaintext cache", async () => {
        const { reader, read, plain } = await fixture(false, 1);
        try {
            await reader.prepare();
            await Promise.all([
                collect(reader, chunkSize, chunkSize + 32),
                collect(reader, chunkSize, chunkSize + 64),
            ]);
            expect(
                read.mock.calls.filter(([start]) => start === chunkSize + 17),
            ).toHaveLength(1);
            const previous = read.mock.calls.length;
            expect(await collect(reader, 0, 32)).toEqual(plain.slice(0, 32));
            expect(read.mock.calls.length).toBe(previous + 1);
        } finally {
            reader.dispose();
        }
    });

    test("sequential background loading never builds a full MAC table", async () => {
        const { reader, read, onProgress, encrypted } = await fixture(false);
        try {
            await reader.prepare();
            reader.start();
            await vi.waitFor(() =>
                expect(onProgress).toHaveBeenLastCalledWith(
                    encrypted.encryptedData.length,
                    encrypted.encryptedData.length,
                ),
            );
            expect(
                read.mock.calls.every(([start, end]) => end - start + 1 > 8),
            ).toBe(true);
        } finally {
            reader.dispose();
        }
    });

    test("dispose aborts pending requests and rejects further reads", async () => {
        let signal: AbortSignal | undefined;
        const reader = new ProgressiveVideoReader({
            encryptedSize: chunkSize + 17,
            read: (_start, _end, value) =>
                new Promise((_, reject) => {
                    signal = value;
                    value.addEventListener(
                        "abort",
                        () => reject(new DOMException("aborted", "AbortError")),
                        { once: true },
                    );
                }),
            decrypt: vi.fn(),
        });
        const preparing = reader.prepare();
        await vi.waitFor(() => expect(signal).toBeDefined());
        reader.dispose();
        await expect(preparing).rejects.toThrow();
        expect(signal!.aborted).toBe(true);
        await expect(collect(reader, 0, 8)).rejects.toThrow();
    });

    test("rejects invalid box sizes and truncated authenticated records", async () => {
        const reader = new ProgressiveVideoReader({
            encryptedSize: 33,
            read: () => Promise.resolve(new Uint8Array(33)),
            decrypt: () => Promise.resolve(new Uint8Array(16).fill(255)),
        });
        await expect(reader.prepare()).rejects.toThrow("Invalid MP4 box size");
        reader.dispose();
        const short = new ProgressiveVideoReader({
            encryptedSize: 33,
            read: () => Promise.resolve(new Uint8Array(31)),
            decrypt: vi.fn(),
        });
        await expect(short.prepare()).rejects.toThrow(
            "Truncated encrypted video record",
        );
        await expect(short.failure).rejects.toThrow();
        short.dispose();
    });
});

describe("video HTTP ranges", () => {
    test.each([
        [null, { start: 0, end: 100, partial: false }],
        ["bytes=0-0", { start: 0, end: 1, partial: true }],
        ["bytes=15-", { start: 15, end: 100, partial: true }],
        ["bytes=-8", { start: 92, end: 100, partial: true }],
        ["bytes=90-999", { start: 90, end: 100, partial: true }],
    ])("parses %s", (header, expected) =>
        expect(parseVideoRange(header, 100)).toEqual(expected),
    );
    test.each([
        "bytes=100-",
        "bytes=5-3",
        "bytes=-0",
        "bytes=-",
        "bytes=0-1,3-4",
        "bytes=9007199254740992-",
        "invalid",
    ])("rejects %s", (header) =>
        expect(parseVideoRange(header, 100)).toBeUndefined(),
    );
});

describe("cross-browser progressive video support", () => {
    test("falls back from video/quicktime to video/mp4 when quicktime is unplayable", () => {
        expect(videoMimeType("mp4")).toBe("video/mp4");
        expect(videoMimeType("m4v")).toBe("video/mp4");
        const stubDoc = (qt: string, mp4: string) =>
            vi.stubGlobal("document", {
                createElement: () => ({
                    canPlayType: (mime: string) =>
                        mime === "video/quicktime" ? qt : mp4,
                }),
            });
        try {
            stubDoc("", "maybe");
            expect(videoMimeType("mov")).toBe("video/mp4");
            stubDoc("maybe", "probably");
            expect(videoMimeType("mov")).toBe("video/quicktime");
        } finally {
            vi.unstubAllGlobals();
        }
    });

    test("service worker probes controlled windows when clientId is omitted (WebKit)", async () => {
        const swSource = await readFile(
            resolve(import.meta.dirname, "../public/progressive-video-sw.js"),
            "utf8",
        );
        const listeners = new Map<string, (e: unknown) => void>();
        const ownerURL = "https://photos.test/__ente_video__/abc/original.mp4";
        const makeClient = (id: string, owns: boolean) => ({
            id,
            type: "window",
            postMessage: (
                msg: { type: string; url: string; probe?: boolean },
                ports: MessagePort[],
            ) => {
                const port = ports[0]!;
                if (!owns || msg.url !== ownerURL) {
                    port.postMessage(
                        msg.probe
                            ? { type: "miss" }
                            : { type: "headers", status: 410 },
                    );
                    port.close();
                    return;
                }
                const payload = new Uint8Array([1, 2, 3, 4]);
                port.postMessage({
                    type: "headers",
                    status: 206,
                    headers: {
                        "Content-Type": "video/mp4",
                        "Content-Length": "4",
                        "Content-Range": "bytes 0-3/10",
                    },
                });
                let sent = false;
                port.onmessage = ({ data }: MessageEvent<{ type: string }>) => {
                    if (data.type === "pull") {
                        if (!sent) {
                            sent = true;
                            port.postMessage({
                                type: "chunk",
                                bytes: payload.buffer,
                            });
                        } else {
                            port.postMessage({ type: "end" });
                            port.close();
                        }
                    }
                };
            },
        });
        const windows = [makeClient("other", false), makeClient("owner", true)];
        const scope = {
            location: { origin: "https://photos.test" },
            addEventListener: (name: string, fn: (e: unknown) => void) =>
                listeners.set(name, fn),
            skipWaiting: () => Promise.resolve(),
            clients: {
                claim: () => Promise.resolve(),
                get: (id: string) =>
                    Promise.resolve(windows.find((w) => w.id === id)),
                matchAll: () => Promise.resolve(windows),
            },
        };
        vm.runInNewContext(swSource, {
            self: scope,
            URL,
            MessageChannel,
            Response,
            ReadableStream,
            Uint8Array,
            Promise,
            Set,
            setTimeout,
            clearTimeout,
        });
        const fetchHandler = listeners.get("fetch")!;
        const invoke = async (url: string, clientId: string) => {
            let responded: Promise<Response> | undefined;
            fetchHandler({
                clientId,
                request: new Request(url, { headers: { Range: "bytes=0-3" } }),
                waitUntil: () => undefined,
                respondWith: (p: Promise<Response>) => {
                    responded = p;
                },
            });
            return responded!;
        };
        const hit = await invoke(ownerURL, "");
        expect(hit.status).toBe(206);
        expect(new Uint8Array(await hit.arrayBuffer())).toEqual(
            new Uint8Array([1, 2, 3, 4]),
        );
        const miss = await invoke(
            "https://photos.test/__ente_video__/unknown/original.mp4",
            "",
        );
        expect(miss.status).toBe(410);
    });
});
