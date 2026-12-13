# Ente Photos v2.0.0 with EmbeddingGemma 2 (FP32 CUDA)

Launch **Ente Photos (Gemma)** from the application menu, or run
`~/.local/bin/ente-photos-gemma` (or `ente`).

This build is based on **Ente Photos Desktop `v2.0.0`** (`photos-desktop-v2.0.0`)
with the redesigned v2.0.0 UI, Rust N-API face/pet engine, and full-precision
(FP32) EmbeddingGemma 2 ONNX inference on CUDA GPU (with CPU fallback).

- Uses the self-hosted API configured in `web/apps/photos/.env.local`.
- Keeps its own profile at `~/.config/ente-gemma-desktop/ente`.
- Hydrates existing version 2, finite 768-dimensional embeddings from encrypted
  Ente `mldata` sync independently of face indexing.
- Indexes missing or newly uploaded images and live photos from **full-resolution
  originals** using FP32 EmbeddingGemma 2 (`vision_encoder.onnx` + `model.onnx`
  in an isolated CUDA child worker with CPU fallback, up to `1120 -> 560 -> 280`
  visual token budget) and uploads encrypted v2 `mldata` back to the server so
  both desktop and mobile can search them.
- **Zero idle memory/VRAM & CPU-only search:** The CUDA image worker is torn down
  immediately when indexing completes (or after 15s idle), returning GPU VRAM and
  image model weights to `0 MiB`. Search query encoding runs strictly on CPU
  (`model.onnx` FP32 with `model_q4.onnx` fallback, `enableCpuMemArena: false`)
  with zero GPU allocation and unloads after 30s idle.
- ML Settings (`v2.0.0` drawer) displays live progress, active file/stage,
  library counts, image/query encoder precision & device latency, original-image
  source confirmation, and buttons to **Re-index entire library**, **Delete all
  & re-index library**, or **Delete server & local embeddings**.

To test, rebuild, and install after source changes:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cd ~/ente/desktop
npm run test:gemma
npm run build:quick
bash scripts/install-gemma-desktop.sh
```
