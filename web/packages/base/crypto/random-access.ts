import { ensureArrayBufferBacked } from "ente-utils/bytes";
import sodium from "libsodium-wrappers-sumo";
import type { BytesOrB64 } from "./types";

interface SodiumMemory {
    HEAPU8: Uint8Array<ArrayBuffer>;
    _crypto_secretstream_xchacha20poly1305_statebytes: () => number;
    _free: (address: number) => void;
}

/** Authenticate a record using the XOR of the preceding records' MAC prefixes. */
export const decryptFileChunk = async (
    header: BytesOrB64,
    key: BytesOrB64,
    index: number,
    record: Uint8Array,
    macXor: Uint8Array,
    final: boolean,
): Promise<Uint8Array<ArrayBuffer>> => {
    await sodium.ready;
    if (
        !Number.isSafeInteger(index) ||
        index < 0 ||
        index >= 0xffffffff ||
        macXor.length !== 8 ||
        record.length < 17
    )
        throw new Error("Invalid random access record");
    const decode = (value: BytesOrB64) =>
        typeof value === "string"
            ? sodium.from_base64(value, sodium.base64_variants.ORIGINAL)
            : value;
    const headerBytes = decode(header);
    const keyBytes = decode(key);
    if (headerBytes.length !== 24 || keyBytes.length !== 32)
        throw new Error("Invalid secretstream key or header");
    // The pinned wrapper exposes its WASM module and numeric state addresses.
    // Validate both the size and nonce layout before using these internals.
    const memory = (sodium as unknown as { libsodium?: SodiumMemory })
        .libsodium;
    if (memory?._crypto_secretstream_xchacha20poly1305_statebytes() !== 52)
        throw new Error("Unsupported libsodium state layout");
    const state = sodium.crypto_secretstream_xchacha20poly1305_init_pull(
        headerBytes,
        keyBytes,
    );
    const address: unknown = state;
    if (typeof address !== "number")
        throw new Error("Unsupported libsodium state address");
    try {
        const view = new DataView(memory.HEAPU8.buffer, address, 52);
        if (
            view.getUint32(32, true) !== 1 ||
            headerBytes
                .subarray(16)
                .some((value, i) => value !== memory.HEAPU8[address + 36 + i])
        )
            throw new Error("Unsupported libsodium nonce layout");
        view.setUint32(32, index + 1, true);
        for (let i = 0; i < 8; i++)
            memory.HEAPU8[address + 36 + i] = headerBytes[16 + i]! ^ macXor[i]!;
        const result = sodium.crypto_secretstream_xchacha20poly1305_pull(
            state,
            record,
        ) as { message: Uint8Array; tag: number } | false;
        if (
            !result ||
            result.tag !==
                (final
                    ? sodium.crypto_secretstream_xchacha20poly1305_TAG_FINAL
                    : sodium.crypto_secretstream_xchacha20poly1305_TAG_MESSAGE)
        )
            throw new Error("Invalid authenticated video record");
        return ensureArrayBufferBacked(result.message);
    } finally {
        memory.HEAPU8.fill(0, address, address + 52);
        memory._free(address);
    }
};
