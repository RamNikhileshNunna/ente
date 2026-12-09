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
        // Bind every request to its originating window; no cross-tab registry or
        // persisted route is needed, even after the worker restarts.
        const client = await scope.clients.get(event.clientId);
        if (!client || client.type !== "window") {
            finish();
            return new Response(null, { status: 410 });
        }
        const channel = new MessageChannel();
        const port = channel.port1;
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
            port.close();
            finish();
        };
        const armTimeout = () => {
            clearTimeout(timer);
            timer = setTimeout(() => {
                port.postMessage({ type: "cancel" });
                controller?.error(new Error("Video range timed out"));
                close();
            }, 35000);
        };
        return new Promise((resolve) => {
            timer = setTimeout(() => {
                resolve(new Response(null, { status: 410 }));
                close();
            }, 1500);
            port.onmessage = ({ data }) => {
                clearTimeout(timer);
                if (data.type === "headers") {
                    if (
                        event.request.method === "HEAD" ||
                        (data.status !== 200 && data.status !== 206)
                    ) {
                        resolve(
                            new Response(null, {
                                status: data.status,
                                headers: data.headers,
                            }),
                        );
                        close();
                        return;
                    }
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
                                        port.postMessage({ type: "pull" });
                                    });
                                },
                                cancel() {
                                    port.postMessage({ type: "cancel" });
                                    close();
                                },
                            }),
                            { status: data.status, headers: data.headers },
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
                    resolve(new Response(null, { status: 502 }));
                    close();
                }
            };
            client.postMessage(
                {
                    type: "ente-video-range",
                    url: event.request.url,
                    range: event.request.headers.get("Range"),
                    method: event.request.method,
                },
                [channel.port2],
            );
        });
    }
})();
