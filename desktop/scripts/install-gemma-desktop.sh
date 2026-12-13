#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd "$(dirname "$0")/.." && pwd)/dist/linux-unpacked"
install_root="$HOME/.local/opt/ente-gemma-desktop"
helper="/usr/local/lib/ente-gemma-desktop/chrome-sandbox"
if [[ ! -x "$source_dir/ente" ]]; then
    echo "Build the desktop app first with npm run build:quick." >&2
    exit 1
fi
mkdir -p "$install_root/releases" "$HOME/.local/bin" "$HOME/.local/share/applications"
release_dir="$(mktemp -d "$install_root/releases/$(date +%Y%m%d-%H%M%S)-XXXXXX")"
cp -a --reflink=auto "$source_dir/." "$release_dir/"
if [[ -u "$helper" && "$(stat -c %u "$helper")" == "0" ]] && cmp -s "$source_dir/chrome-sandbox" "$helper"; then
    rm "$release_dir/chrome-sandbox"
    ln -s "$helper" "$release_dir/chrome-sandbox"
    sandbox_flag=""
else
    echo "Warning: $helper missing or does not match Electron $("$source_dir/ente" --version 2>/dev/null || echo build); launcher will pass --no-sandbox." >&2
    sandbox_flag="--no-sandbox"
fi
ln -sfn "$release_dir" "$install_root/current"
model_source="$HOME/.local/share/ente_gemma/models/embeddinggemma-2-onnx"
model_destination="$HOME/.config/ente-gemma-desktop/ente/models/embeddinggemma2"
mkdir -p "$model_destination"
for model_file in model.onnx model.onnx_data vision_encoder.onnx vision_encoder.onnx_data model_q4.onnx model_q4.onnx_data; do
    if [[ -f "$model_source/onnx/$model_file" && ! -e "$model_destination/$model_file" ]]; then
        cp --reflink=auto "$model_source/onnx/$model_file" "$model_destination/$model_file"
    fi
done
if [[ -f "$model_source/tokenizer.json" && ! -e "$model_destination/tokenizer.json" ]]; then
    cp --reflink=auto "$model_source/tokenizer.json" "$model_destination/tokenizer.json"
fi
cat > "$HOME/.local/bin/ente-photos-gemma" <<LAUNCH
#!/usr/bin/env bash
set -euo pipefail
export XDG_CONFIG_HOME="\$HOME/.config/ente-gemma-desktop"
export ENTE_DISABLE_AUTO_UPDATE=1
exec "\$HOME/.local/opt/ente-gemma-desktop/current/ente" ${sandbox_flag} "\$@"
LAUNCH
chmod 755 "$HOME/.local/bin/ente-photos-gemma"
cat > "$HOME/.local/share/applications/ente-photos-gemma.desktop" <<DESKTOP
[Desktop Entry]
Name=Ente Photos (Gemma)
Comment=Ente Photos v2.0.0 with local EmbeddingGemma search
Exec=$HOME/.local/bin/ente-photos-gemma %U
Terminal=false
Type=Application
Icon=ente
StartupWMClass=ente
Categories=Photography;
DESKTOP
if command -v update-desktop-database >/dev/null; then
    update-desktop-database "$HOME/.local/share/applications"
fi
printf 'Installed Ente Photos (Gemma): %s\n' "$HOME/.local/bin/ente-photos-gemma"
