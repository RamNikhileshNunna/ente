# Progressive video device testing

The native playback integration test uses the production progressive video server
and `native_video_player`. It downloads generated fixtures from a host server,
encrypts them on the device, then serves authenticated plaintext through the
branch's loopback server. The encrypted origin is throttled to exercise playback
before the entire download completes.

It checks front-`moov` MP4, trailing-`moov` MP4, and a rotated trailing-`moov` MOV:

- Metadata duration and display-adjusted aspect ratio.
- A playable network source before the full download completes.
- Playback advances, pauses, seeks forward to 17 seconds, and seeks back to
  2 seconds without player or worker errors.
- The completed output has the original file length.

## Generate fixtures and run

From `mobile/apps/photos`, generate the three fixtures with FFmpeg supporting
`-display_rotation`:

```sh
fixture_dir=$(mktemp -d /tmp/ente-progressive-fixtures.XXXXXX)
ffmpeg -hide_banner -loglevel error \
  -f lavfi -i testsrc2=size=960x540:rate=30 \
  -f lavfi -i sine=frequency=440:sample_rate=48000 \
  -t 25 -c:v libx264 -preset ultrafast -crf 18 -pix_fmt yuv420p \
  -c:a aac -threads 2 "$fixture_dir/device-tail.mp4"
ffmpeg -hide_banner -loglevel error -i "$fixture_dir/device-tail.mp4" \
  -c copy -movflags +faststart "$fixture_dir/device-front.mp4"
ffmpeg -hide_banner -loglevel error -display_rotation:v:0 90 \
  -i "$fixture_dir/device-tail.mp4" -c copy "$fixture_dir/device-rotated.mov"
ffprobe -v error -show_entries stream_side_data=rotation \
  "$fixture_dir/device-rotated.mov"
python3 -m http.server 18764 --bind 127.0.0.1 --directory "$fixture_dir"
```

Leave that server running. In another terminal, select the intended device with
`adb devices -l`, then run:

```sh
device_id=YOUR_DEVICE_SERIAL
adb -s "$device_id" reverse tcp:18764 tcp:18764
flutter drive --no-pub --debug --flavor dev --device-id="$device_id" \
  --driver=test_driver/integration_test.dart \
  --target=integration_test/progressive_video_playback_test.dart \
  --dart-define=PROGRESSIVE_VIDEO_FIXTURE_BASE_URL=http://127.0.0.1:18764
adb -s "$device_id" reverse --remove tcp:18764
```

The `dev` debug variant has a separate package ID from the release app. Stop the
fixture server when finished. The native tests are skipped when the fixture URL
is absent. Run core streaming and crypto tests separately so their failures are
reported directly by the Dart test runner:

```sh
flutter test --no-pub test/module/download/progressive_video_stream_test.dart \
  plugins/ente_crypto/test/decrypt_file_stream_test.dart
```

## Recorded device results

On December 9, 2026, branch `feat/progressive-video-tail-moov` at `014b0d4` was
tested over ADB on a Samsung SM-X900 tablet running Android 16.

The full app debug build was stopped because recompiling Rust approached the
host's disk limit. Device testing instead used a temporary Android app importing
the unchanged branch code and the same `native_video_player` 4.0.1 plugin. The
test above preserves those native playback cases with a configurable fixture
server. The full app command above was not completed in that run. Account login,
gallery navigation, and the gallery's buffer indicator were not exercised.

All 16 existing streaming/crypto cases and all three native playback cases passed.
The native playback measurements were:

| Fixture | Source bytes available / encrypted total | Native dimensions |
| --- | --- | --- |
| Trailing-`moov` MP4 | 5,258,224 / 17,841,187 (29.5%) | 960 × 540 |
| Front-`moov` MP4 | 4,194,321 / 17,841,187 (23.5%) | 960 × 540 |
| Rotated MOV | 5,258,275 / 17,841,238 (29.5%) | 540 × 960 |

Two additional regression reproductions failed on both the host and tablet:

1. Expanding the existing faststart test's `mdat` payload from 5 MiB to 13 MiB
   caused unsolicited 8-byte MAC-prefix requests at encrypted offsets 8,388,626
   and 12,582,947. Parallel sequential workers trigger the full MAC table before
   a player seek. The smaller existing two-record fixture does not expose this.
2. A front-`moov` fixture containing a 41 MiB `mdat` payload was fully encrypted
   and saved in complete 40 MiB resumable part files. With the origin returning
   HTTP 503, the worker repeatedly requested encrypted bytes
   `37748889-41943209` and ultimately reported `HttpException`, rather than
   completing from local parts. That record crosses the part boundary, which
   `_readLocalEncryptedRange` does not assemble across adjacent part files.

These two bugs remain unresolved. The temporary test app and ADB forwarding were
removed after testing; the existing Ente installation was unchanged.
