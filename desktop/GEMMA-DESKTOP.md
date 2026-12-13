# Ente Photos with EmbeddingGemma 2

Launch **Ente Photos (Gemma)** from the application menu, or run
`~/.local/bin/ente-photos-gemma`.

This build uses the self-hosted API configured in
`web/apps/photos/.env.local`. It keeps its own profile at
`~/.config/ente-gemma-desktop/ente` and leaves the stock Ente installation
available. Sign in and enable Machine learning in settings. Initial library and
vector downloads take time; later searches use the cached vectors.

The app hydrates existing version 2, finite 768-dimensional embeddings from
encrypted Ente `mldata` sync independently of face indexing, and indexes any
remaining or newly uploaded images directly on desktop using full-precision
(FP32) EmbeddingGemma 2 ONNX (`vision_encoder.onnx` + `model.onnx` on CUDA GPU
with CPU fallback, uploading encrypted v2 `mldata` back to the server so both
desktop and mobile can search them). Text queries run through FP32 `model.onnx`
(or `model_q4.onnx` if present locally while FP32 weights download).

To rebuild and install after source changes:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cd ~/ente/desktop
npm run test:gemma
npm run build:quick
bash scripts/install-gemma-desktop.sh
```

The installer switches `~/.local/opt/ente-gemma-desktop/current` to a new release,
reuses the local model assets, and requires the approved Electron sandbox helper
at `/usr/local/lib/ente-gemma-desktop/chrome-sandbox` (root-owned, mode 4755).
The launcher keeps Electron sandboxing enabled and disables stock automatic
updates for this custom build. Install updates by rebuilding with the commands
above, including Electron security updates when available.

The desktop repair does not add a mobile or browser Gemma query runtime. Those
clients need their own compatible local text encoder and vector-cache support
before visual search can work independently of this PC.

## Verified setup on 2026-12-11

The installed Gemma profile is preloaded with the 51,287-file library and 45,247
matching image vectors. The local source index contained 45,561 vectors; 314
were outside this library and were not imported. Source model identity,
revision, dimensions, finiteness and unit norms were checked before import.
The previous unused Gemma profile was backed up alongside the installed profile.
The stock Ente app and its profile remain available.

Native Electron tests passed with sandboxing enabled, including a cold restart
with the cache retained. The actual search UI returned 259 matches for
“mountain landscape” and 217 for “a mountain landscape”; the latter was run
with renderer HTTP(S) requests blocked. Selecting the suggestion displayed
results. No renderer runtime exceptions occurred. Regression tests and both
web and desktop TypeScript checks passed. The first 4,998 cached vectors came
through the encrypted server hydration path; the remaining 40,249 were imported
from the existing local index to avoid redownloading full face metadata.

Sign in to the same self-hosted account when opening the app. The cached vectors
are already present; the app can continue fetching missing metadata in the
background.
