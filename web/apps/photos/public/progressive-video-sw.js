// No media, credentials, or encryption keys are stored in this worker.
// The owning window supplies each authenticated plaintext range on demand.
(() => {
    const scope = /** @type {ServiceWorkerGlobalScope} */ (
        /** @type {unknown} */ (self)
    );
    const prefix = "/__ente_video__/";
    scope.addEventListener("install", (event) =>
        event.waitUntil(scope.skipWaiting()),
    );
    scope.addEventListener("activate", (event) =>
        event.waitUntil(scope.clients.claim()),
    );
    scope.addEventListener("fetch", (event) => {
        const url = new URL(event.request.url);
        if (
            url.origin !== scope.location.origin ||
            !url.pathname.startsWith(prefix)
        )
            return;
        /** @type {() => void} */
        let finished = () => undefined;
        event.waitUntil(
            new Promise((resolve) => {
                finished = resolve;
            }),
        );
        event.respondWith(
            serve(event, finished).catch(() => {
                finished();
                return new Response(null, { status: 502 });
            }),
        );
    });

    /** @param {FetchEvent} event @param {() => void} finish @returns {Promise<Response>} */
    async function serve(event, finish) {
        // Bind to the originating window when known; fall back to probing open
        // controlled windows when a media engine (e.g. WebKit) omits clientId.
        const directClient = event.clientId
            ? await scope.clients.get(event.clientId)
            : undefined;
        /** @type {WindowClient[]} */
        let targets;
        let probing = false;
        if (directClient && directClient.type === "window") {
            targets = [directClient];
        } else {
            const matched = await scope.clients.matchAll({ type: "window" });
            targets = /** @type {WindowClient[]} */ (
                matched.filter((c) => c.type === "window")
            );
            probing = true;
        }
        if (!targets.length) {
            finish();
            return new Response(null, { status: 410 });
        }
        /** @type {MessagePort | undefined} */
        let activePort;
        /** @type {Set<MessagePort>} */
        const probePorts = new Set();
        /** @type {ReadableStreamDefaultController<Uint8Array> | undefined} */
        let controller;
        /** @type {ReturnType<typeof setTimeout> | undefined} */
        let timer;
        /** @type {(() => void) | undefined} */
        let finishPull;
        let finished = false;
        const close = () => {
            finished = true;
            clearTimeout(timer);
            finishPull?.();
            for (const p of probePorts) p.close();
            probePorts.clear();
            activePort?.close();
            finish();
        };
        const armTimeout = () => {
            clearTimeout(timer);
            timer = setTimeout(() => {
                activePort?.postMessage({ type: "cancel" });
                controller?.error(new Error("Video range timed out"));
                close();
            }, 35000);
        };
        return new Promise((resolve) => {
            let resolved = false;
            let remaining = targets.length;
            timer = setTimeout(() => {
                if (!resolved) {
                    resolved = true;
                    resolve(new Response(null, { status: 410 }));
                }
                close();
            }, 1500);
            for (const target of targets) {
                const channel = new MessageChannel();
                const port = channel.port1;
                probePorts.add(port);
                port.onmessage = ({ data }) => {
                    if (data.type === "miss") {
                        probePorts.delete(port);
                        port.close();
                        remaining--;
                        if (remaining === 0 && !resolved) {
                            resolved = true;
                            resolve(new Response(null, { status: 410 }));
                            close();
                        }
                        return;
                    }
                    if (!activePort) {
                        activePort = port;
                        probePorts.delete(port);
                        for (const other of probePorts) other.close();
                        probePorts.clear();
                    } else if (port !== activePort) {
                        port.close();
                        return;
                    }
                    clearTimeout(timer);
                    if (data.type === "headers") {
                        const statusText =
                            data.status === 206
                                ? "Partial Content"
                                : data.status === 200
                                  ? "OK"
                                  : undefined;
                        if (
                            event.request.method === "HEAD" ||
                            (data.status !== 200 && data.status !== 206)
                        ) {
                            resolved = true;
                            resolve(
                                new Response(null, {
                                    status: data.status,
                                    ...(statusText && { statusText }),
                                    headers: data.headers,
                                }),
                            );
                            close();
                            return;
                        }
                        resolved = true;
                        resolve(
                            new Response(
                                new ReadableStream({
                                    start(value) {
                                        controller = value;
                                    },
                                    pull() {
                                        if (finished) return;
                                        armTimeout();
                                        return new Promise((done) => {
                                            finishPull = done;
                                            activePort?.postMessage({
                                                type: "pull",
                                            });
                                        });
                                    },
                                    cancel() {
                                        activePort?.postMessage({
                                            type: "cancel",
                                        });
                                        close();
                                    },
                                }),
                                {
                                    status: data.status,
                                    ...(statusText && { statusText }),
                                    headers: data.headers,
                                },
                            ),
                        );
                    } else if (data.type === "chunk") {
                        if (finished) return;
                        controller?.enqueue(new Uint8Array(data.bytes));
                        finishPull?.();
                    } else if (data.type === "end") {
                        controller?.close();
                        close();
                    } else {
                        controller?.error(new Error("Video range unavailable"));
                        if (!resolved) {
                            resolved = true;
                            resolve(new Response(null, { status: 502 }));
                        }
                        close();
                    }
                };
                target.postMessage(
                    {
                        type: "ente-video-range",
                        url: event.request.url,
                        range: event.request.headers.get("Range"),
                        method: event.request.method,
                        probe: probing,
                    },
                    [channel.port2],
                );
            }
        });
    }
})();
