import {
    streamEncryptionChunkOverhead,
    streamEncryptionChunkSize,
} from "ente-base/crypto/types";

const recordSize = streamEncryptionChunkSize + streamEncryptionChunkOverhead;
const maxMetadataBytes = 64 * 1024 * 1024;

export interface ProgressiveVideoSource {
    url: string;
    failure: Promise<void>;
    dispose: () => void;
}

export interface ProgressiveVideoTransport {
    encryptedSize: number;
    read: (
        start: number,
        end: number,
        signal: AbortSignal,
    ) => Promise<Uint8Array<ArrayBuffer>>;
    decrypt: (
        index: number,
        record: Uint8Array<ArrayBuffer>,
        macXor: Uint8Array<ArrayBuffer>,
        final: boolean,
    ) => Promise<Uint8Array<ArrayBuffer>>;
    onProgress?: (loaded: number, total: number) => void;
    maxCachedChunks?: number;
}

/** Authenticated random access to Ente's existing 4 MiB secretstream records. */
export class ProgressiveVideoReader {
    readonly length: number;
    readonly failure: Promise<void>;
    private readonly count: number;
    private readonly abort = new AbortController();
    private readonly chunks = new Map<number, Uint8Array<ArrayBuffer>>();
    private readonly pending = new Map<
        number,
        Promise<Uint8Array<ArrayBuffer>>
    >();
    private readonly prefixes = new Map<
        number,
        Promise<Uint8Array<ArrayBuffer>>
    >();
    private readonly nonces = new Map<number, Uint8Array<ArrayBuffer>>([
        [0, new Uint8Array(8)],
    ]);
    private readonly loaded = new Set<number>();
    private downloaded = 0;
    private closed = false;
    private rejectFailure!: (error: unknown) => void;
    private resolveFailure!: () => void;

    constructor(private readonly transport: ProgressiveVideoTransport) {
        const size = transport.encryptedSize;
        this.count = Math.ceil(size / recordSize);
        this.length = size - this.count * streamEncryptionChunkOverhead;
        if (
            !Number.isSafeInteger(size) ||
            this.length <= 0 ||
            size - (this.count - 1) * recordSize < streamEncryptionChunkOverhead
        ) {
            throw new Error("Invalid encrypted video size");
        }
        this.failure = new Promise((resolve, reject) => {
            this.resolveFailure = resolve;
            this.rejectFailure = reject;
        });
        void this.failure.catch(() => undefined);
    }

    dispose() {
        if (this.closed) return;
        this.closed = true;
        this.abort.abort();
        this.chunks.clear();
        this.prefixes.clear();
        this.nonces.clear();
        this.resolveFailure();
    }

    private checkOpen() {
        if (this.closed) throw new DOMException("Video closed", "AbortError");
    }

    private fail(error: unknown) {
        if (!this.closed) {
            this.rejectFailure(error);
            this.dispose();
        }
    }

    private prefix(index: number): Promise<Uint8Array<ArrayBuffer>> {
        let promise = this.prefixes.get(index);
        if (!promise) {
            const pending = this.pending.get(index);
            if (pending) {
                promise = pending.then(() => this.prefixes.get(index)!);
            } else {
                const end = Math.min(
                    (index + 1) * recordSize,
                    this.transport.encryptedSize,
                );
                promise = this.transport.read(
                    end - 16,
                    end - 9,
                    this.abort.signal,
                );
            }
            this.prefixes.set(index, promise);
        }
        return promise;
    }

    private async nonce(index: number) {
        const cached = this.nonces.get(index);
        if (cached) return cached;
        // Only gather MACs preceding this requested record, with bounded fanout.
        // Sequential playback never builds a file-wide MAC table.
        let next = 0;
        await Promise.all(
            Array.from({ length: Math.min(24, index) }, async () => {
                while (next < index) await this.prefix(next++);
            }),
        );
        this.checkOpen();
        const xor = new Uint8Array(8);
        for (let i = 0; i < index; i++) {
            const prefix = await this.prefix(i);
            for (let j = 0; j < 8; j++) xor[j] = xor[j]! ^ prefix[j]!;
        }
        this.nonces.set(index, xor);
        return xor;
    }

    private chunk(index: number): Promise<Uint8Array<ArrayBuffer>> {
        this.checkOpen();
        const cached = this.chunks.get(index);
        if (cached) {
            this.chunks.delete(index);
            this.chunks.set(index, cached);
            return Promise.resolve(cached);
        }
        const existing = this.pending.get(index);
        if (existing) return existing;
        const promise = this.loadChunk(index)
            .catch((error: unknown) => {
                this.fail(error);
                throw error;
            })
            .finally(() => this.pending.delete(index));
        this.pending.set(index, promise);
        return promise;
    }

    private async loadChunk(index: number) {
        const xor = await this.nonce(index);
        const start = index * recordSize;
        const end =
            Math.min(start + recordSize, this.transport.encryptedSize) - 1;
        const record = await this.transport.read(start, end, this.abort.signal);
        this.checkOpen();
        if (record.length !== end - start + 1)
            throw new Error("Truncated encrypted video record");
        this.prefixes.set(index, Promise.resolve(record.slice(-16, -8)));
        const plain = await this.transport.decrypt(
            index,
            record,
            xor,
            index === this.count - 1,
        );
        this.checkOpen();
        if (plain.length !== record.length - streamEncryptionChunkOverhead)
            throw new Error("Invalid decrypted video length");
        const next = xor.slice();
        const prefix = record.subarray(record.length - 16, record.length - 8);
        for (let i = 0; i < 8; i++) next[i] = next[i]! ^ prefix[i]!;
        this.nonces.set(index + 1, next);
        this.chunks.set(index, plain);
        while (
            this.chunks.size > Math.max(1, this.transport.maxCachedChunks ?? 24)
        ) {
            this.chunks.delete(this.chunks.keys().next().value!);
        }
        if (!this.loaded.has(index)) {
            this.loaded.add(index);
            this.downloaded += record.length;
            this.transport.onProgress?.(
                this.downloaded,
                this.transport.encryptedSize,
            );
        }
        return plain;
    }

    async *read(
        start: number,
        end: number,
    ): AsyncGenerator<Uint8Array<ArrayBuffer>> {
        if (
            !Number.isSafeInteger(start) ||
            !Number.isSafeInteger(end) ||
            start < 0 ||
            start >= end ||
            end > this.length
        )
            throw new Error("Invalid plaintext video range");
        for (let pos = start; pos < end;) {
            this.checkOpen();
            const index = Math.floor(pos / streamEncryptionChunkSize);
            const chunk = await this.chunk(index);
            const offset = pos % streamEncryptionChunkSize;
            const count = Math.min(chunk.length - offset, end - pos);
            // The bridge transfers this buffer, so never transfer the cached one.
            yield chunk.slice(offset, offset + count);
            pos += count;
        }
    }

    private async bytes(start: number, end: number) {
        const bytes = new Uint8Array(end - start);
        let offset = 0;
        for await (const chunk of this.read(start, end)) {
            bytes.set(chunk, offset);
            offset += chunk.length;
        }
        return bytes;
    }

    /** Walk real top-level boxes; never accept a moov-like pattern inside mdat. */
    async prepare() {
        let offset = 0;
        for (let boxes = 0; boxes < 128 && offset + 8 <= this.length; boxes++) {
            const header = await this.bytes(
                offset,
                Math.min(offset + 16, this.length),
            );
            const view = new DataView(header.buffer);
            const type = new TextDecoder().decode(header.subarray(4, 8));
            let size = view.getUint32(0);
            let headerSize = 8;
            if (size === 1) {
                if (header.length < 16)
                    throw new Error("Truncated MP4 extended header");
                size = Number(view.getBigUint64(8));
                headerSize = 16;
            } else if (size === 0) size = this.length - offset;
            if (
                !Number.isSafeInteger(size) ||
                size < headerSize ||
                size > this.length - offset
            )
                throw new Error("Invalid MP4 box size");
            if (
                offset === 0 &&
                ![
                    "ftyp",
                    "moov",
                    "mdat",
                    "wide",
                    "free",
                    "skip",
                    "uuid",
                ].includes(type)
            )
                throw new Error("Unsupported video container");
            if (type === "moov") {
                if (size > maxMetadataBytes)
                    throw new Error(
                        "Video metadata is too large for progressive playback",
                    );
                // Authenticate every metadata record before exposing a source URL.
                await this.bytes(offset, offset + size);
                return;
            }
            offset += size;
        }
        throw new Error("No complete MP4 movie box");
    }

    /** A single sequential pump avoids speculative file-wide MAC requests. */
    start() {
        void (async () => {
            for (let index = 0; index < this.count && !this.closed; index++) {
                // Do not re-fetch metadata evicted by the bounded cache.
                if (!this.loaded.has(index)) await this.chunk(index);
            }
        })().catch((error: unknown) => this.fail(error));
    }
}

export interface VideoRange {
    start: number;
    end: number;
    partial: boolean;
}

export const parseVideoRange = (
    header: string | null,
    length: number,
): VideoRange | undefined => {
    if (header === null) return { start: 0, end: length, partial: false };
    const match = /^bytes=(\d*)-(\d*)$/.exec(header);
    if (!match || (!match[1] && !match[2])) return undefined;
    const left = match[1] ? Number(match[1]) : undefined;
    const right = match[2] ? Number(match[2]) : undefined;
    if (
        (left !== undefined && !Number.isSafeInteger(left)) ||
        (right !== undefined && !Number.isSafeInteger(right))
    )
        return undefined;
    const start =
        left === undefined ? Math.max(0, length - (right ?? 0)) : left;
    const end =
        left === undefined || right === undefined
            ? length
            : Math.min(length, right + 1);
    return start >= end ? undefined : { start, end, partial: true };
};
