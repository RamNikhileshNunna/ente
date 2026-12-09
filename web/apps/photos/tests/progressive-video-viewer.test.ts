import { createFileViewerDataSource } from "ente-gallery/components/viewer/data-source-core";
import type { ProgressiveVideoSource } from "ente-gallery/services/progressive-video-core";
import type { EnteFile } from "ente-media/file";
import { FileType } from "ente-media/file-type";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

vi.mock("ente-base/log", () => ({
    default: { error: vi.fn(), info: vi.fn() },
}));
const file = {
    id: 42,
    metadata: { fileType: FileType.video, title: "movie.mp4" },
} as EnteFile;

beforeEach(() => {
    vi.stubGlobal(
        "Image",
        class {
            width = 1280;
            height = 720;
            onload: (() => void) | undefined;
            set src(_value: string) {
                queueMicrotask(() => this.onload?.());
            }
        },
    );
});
afterEach(() => vi.unstubAllGlobals());

const fixture = (
    playlist:
        | "skip"
        | undefined
        | { playlistURL: string; width: number; height: number } = "skip",
) => {
    let rejectFailure!: (error: unknown) => void;
    const failure = new Promise<void>((_, reject) => {
        rejectFailure = reject;
    });
    void failure.catch(() => undefined);
    const source: ProgressiveVideoSource = {
        url: "https://photos.test/__ente_video__/random/original.mp4",
        failure,
        dispose: vi.fn(),
    };
    const manager = {
        publicAlbumsCredentials: undefined,
        renderableThumbnailURL: vi.fn().mockResolvedValue("blob:thumb"),
        renderableSourceURLs: vi
            .fn()
            .mockResolvedValue({ type: "video", videoURL: "blob:full" }),
        progressiveVideoSource: vi.fn<
            (
                file: EnteFile,
                signal: AbortSignal,
            ) => Promise<ProgressiveVideoSource | undefined>
        >(() => Promise.resolve(source)),
    };
    const viewer = createFileViewerDataSource({
        downloadManager: manager,
        hlsPlaylistDataForFile: () => Promise.resolve(playlist),
        extractRawExif: vi.fn(),
        parseExif: vi.fn(),
    });
    viewer.fileViewerWillOpen();
    const current = () =>
        viewer.itemDataForFile(file, { videoQuality: "original" }, vi.fn());
    return { viewer, manager, source, rejectFailure, current };
};

test("opens an original progressively without downloading a full blob", async () => {
    const { viewer, manager, source, current } = fixture();
    current();
    await vi.waitFor(() => expect(current().videoURL).toBe(source.url));
    expect(manager.renderableSourceURLs).not.toHaveBeenCalled();
    expect(current().onVideoError).toBeTypeOf("function");
    viewer.fileViewerDidClose();
    expect(source.dispose).toHaveBeenCalledTimes(1);
});

test("preserves the HLS option when explicitly playing the original", async () => {
    const { viewer, current } = fixture({
        playlistURL: "https://preview.test/video.m3u8",
        width: 640,
        height: 360,
    });
    current();
    await vi.waitFor(() => expect(current().videoURL).toBeDefined());
    expect(current().videoPlaylistURL).toBe("https://preview.test/video.m3u8");
    viewer.fileViewerDidClose();
});

test("keeps automatic HLS playback ahead of progressive originals", async () => {
    const { viewer, manager } = fixture({
        playlistURL: "https://preview.test/video.m3u8",
        width: 640,
        height: 360,
    });
    const current = () =>
        viewer.itemDataForFile(file, { videoQuality: "auto" }, vi.fn());
    current();
    await vi.waitFor(() => expect(current().videoPlaylistURL).toBeDefined());
    expect(manager.progressiveVideoSource).not.toHaveBeenCalled();
    expect(manager.renderableSourceURLs).not.toHaveBeenCalled();
    viewer.fileViewerDidClose();
});

test("falls back once after a browser playback error or a range failure", async () => {
    const { viewer, manager, current, rejectFailure } = fixture();
    current();
    await vi.waitFor(() => expect(current().onVideoError).toBeDefined());
    const fallback = current().onVideoError!;
    fallback();
    rejectFailure(new Error("network lost"));
    fallback();
    await vi.waitFor(() => expect(current().videoURL).toBe("blob:full"));
    expect(manager.renderableSourceURLs).toHaveBeenCalledTimes(1);
    expect(current().onVideoError).toBeUndefined();
    viewer.fileViewerDidClose();
});

test("falls back when progressive setup is unavailable", async () => {
    const { viewer, manager, current } = fixture();
    manager.progressiveVideoSource.mockRejectedValueOnce(
        new Error("Range unsupported"),
    );
    current();
    await vi.waitFor(() => expect(current().videoURL).toBe("blob:full"));
    expect(manager.renderableSourceURLs).toHaveBeenCalledTimes(1);
    viewer.fileViewerDidClose();
});

test("aborts opening sources on close and never revives a closed viewer", async () => {
    const { viewer, manager, source, current } = fixture();
    const opening = Promise.withResolvers<ProgressiveVideoSource>();
    manager.progressiveVideoSource.mockReturnValueOnce(opening.promise);
    current();
    await vi.waitFor(() =>
        expect(manager.progressiveVideoSource).toHaveBeenCalledTimes(1),
    );
    const signal = manager.progressiveVideoSource.mock.calls[0]![1];
    viewer.fileViewerDidClose();
    expect(signal.aborted).toBe(true);
    opening.resolve(source);
    await vi.waitFor(() => expect(source.dispose).toHaveBeenCalledTimes(1));
    expect(manager.renderableSourceURLs).not.toHaveBeenCalled();
});

test("logout releases active sources and ignores their late errors", async () => {
    const { viewer, manager, source, rejectFailure, current } = fixture();
    current();
    await vi.waitFor(() => expect(current().videoURL).toBe(source.url));
    viewer.logoutFileViewerDataSource();
    rejectFailure(new Error("late read failure"));
    await Promise.resolve();
    expect(source.dispose).toHaveBeenCalledTimes(1);
    expect(manager.renderableSourceURLs).not.toHaveBeenCalled();
});
