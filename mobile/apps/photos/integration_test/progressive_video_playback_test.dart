import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:ente_crypto/ente_crypto.dart';
import 'package:flutter/material.dart';
import 'package:flutter_sodium/flutter_sodium.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:native_video_player/native_video_player.dart';
import 'package:photos/module/download/progressive_video_server.dart';

// Generate the fixtures and forward the fixture server over ADB as documented
// in docs/progressive-video-device-testing.md.
const _fixtureBaseUrl = String.fromEnvironment(
  'PROGRESSIVE_VIDEO_FIXTURE_BASE_URL',
);

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  for (final name in [
    'device-tail.mp4',
    'device-front.mp4',
    'device-rotated.mov',
  ]) {
    testWidgets(
      'Android native progressive playback: $name',
      (tester) async {
        CryptoUtil.init();
        final client = HttpClient()
          ..connectionTimeout = const Duration(seconds: 15);
        final response = await (await client.getUrl(
          Uri.parse('$_fixtureBaseUrl/$name'),
        )).close();
        expect(response.statusCode, HttpStatus.ok);
        final plainBuilder = BytesBuilder();
        await for (final bytes in response) {
          plainBuilder.add(bytes);
        }
        client.close(force: true);
        final plain = plainBuilder.takeBytes();
        final key = Sodium.cryptoSecretstreamXchacha20poly1305Keygen();
        final init = Sodium.cryptoSecretstreamXchacha20poly1305InitPush(key);
        final cipherBuilder = BytesBuilder();
        for (
          var offset = 0;
          offset < plain.length;
          offset += encryptionChunkSize
        ) {
          final last = offset + encryptionChunkSize >= plain.length;
          cipherBuilder.add(
            Sodium.cryptoSecretstreamXchacha20poly1305Push(
              init.state,
              Uint8List.sublistView(
                plain,
                offset,
                last ? plain.length : offset + encryptionChunkSize,
              ),
              null,
              last
                  ? Sodium.cryptoSecretstreamXchacha20poly1305TagFinal
                  : Sodium.cryptoSecretstreamXchacha20poly1305TagMessage,
            ),
          );
        }
        final encrypted = cipherBuilder.takeBytes();
        final directory = await Directory.systemTemp.createTemp(
          'adb_progressive_',
        );
        final requests = <String>[];
        final origin = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        origin.listen((request) async {
          final header = request.headers.value('Range')!;
          requests.add(header);
          final range = RegExp(r'^bytes=(\d+)-(\d+)$').firstMatch(header)!;
          final start = int.parse(range[1]!);
          final end = int.parse(range[2]!);
          final response = request.response;
          response.statusCode = HttpStatus.partialContent;
          response.headers.set(
            'Content-Range',
            'bytes $start-$end/${encrypted.length}',
          );
          response.contentLength = end - start + 1;
          // Limit full-record throughput to expose playback before full download.
          for (var pos = start; pos <= end; pos += 128 * 1024) {
            final next = (pos + 128 * 1024).clamp(0, end + 1);
            response.add(Uint8List.sublistView(encrypted, pos, next));
            await response.flush();
            if (end - start > 1024) {
              await Future<void>.delayed(const Duration(milliseconds: 35));
            }
          }
          await response.close();
        });
        final events = ReceivePort();
        final commands = Completer<SendPort>();
        final source =
            Completer<
              ({String source, double? aspectRatio, int? durationMs})
            >();
        final completed = Completer<void>();
        final workerErrors = <String>[];
        var downloaded = 0;
        events.listen((dynamic event) {
          if (event is SendPort) {
            commands.complete(event);
          } else if (event
              is ({String source, double? aspectRatio, int? durationMs})) {
            source.complete(event);
          } else if (event
              is ({int progress, int chunkIndex, int totalChunks})) {
            downloaded = event.progress;
          } else if (event is ({bool complete})) {
            completed.complete();
          } else if (event is ({String error})) {
            workerErrors.add(event.error);
          } else if (event is ({bool unsupported})) {
            workerErrors.add('unsupported');
          }
        });
        final worker = await Isolate.spawn(runProgressiveVideoServer, (
          events: events.sendPort,
          encryptedPath: '${directory.path}/missing.enc',
          resumablePath: '${directory.path}/missing.parts',
          resumableChunkSize: 40 * 1024 * 1024,
          output:
              '${directory.path}/original${name.endsWith('.mov') ? '.mov' : '.mp4'}',
          size: encrypted.length,
          header: init.header,
          key: key,
          remoteUrl: 'http://127.0.0.1:${origin.port}/encrypted',
          remoteHeaders: <String, String>{},
          allowTailMoov: true,
        ));
        NativeVideoPlayerController? player;
        StreamSubscription<PlaybackEvent>? playbackEvents;
        final playerErrors = <String>[];
        addTearDown(() async {
          await playbackEvents?.cancel();
          if (player != null) {
            await player!.stop();
            player!.dispose();
          }
          worker.kill(priority: Isolate.immediate);
          events.close();
          await origin.close(force: true);
          await directory.delete(recursive: true);
        });
        final ready = await source.future.timeout(const Duration(seconds: 25));
        expect(ready.durationMs, 25000);
        expect(
          ready.aspectRatio,
          closeTo(name.contains('rotated') ? 540 / 960 : 960 / 540, 0.01),
        );
        final sourceBytes = downloaded;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Center(
                child: AspectRatio(
                  aspectRatio: ready.aspectRatio!,
                  child: NativeVideoPlayerView(
                    onViewReady: (controller) {
                      player = controller;
                      playbackEvents = controller.events.listen((event) {
                        if (event is PlaybackErrorEvent) {
                          playerErrors.add(event.errorMessage);
                        }
                      });
                      unawaited(
                        controller.loadVideo(
                          VideoSource(
                            path: ready.source,
                            type: VideoSourceType.network,
                          ),
                        ),
                      );
                    },
                  ),
                ),
              ),
            ),
          ),
        );
        await _until(
          tester,
          () => player?.videoInfo != null,
          'native metadata',
        );
        expect(player!.videoInfo!.durationInMilliseconds, closeTo(25000, 1000));
        await player!.setVolume(0);
        await player!.play();
        await _until(
          tester,
          () => player!.playbackPosition > const Duration(milliseconds: 500),
          'initial playback',
        );
        // ignore: avoid_print
        print(
          'ADB_PROGRESSIVE $name sourceBytes=$sourceBytes total=${encrypted.length} playingBytes=$downloaded requests=${requests.length} native=${player!.videoInfo!.width}x${player!.videoInfo!.height}',
        );
        expect(
          sourceBytes,
          lessThan(encrypted.length),
          reason: 'source must open before full download',
        );
        await player!.pause();
        await player!.seekTo(const Duration(seconds: 17));
        await _until(
          tester,
          () => player!.playbackPosition.inSeconds >= 16,
          'forward seek',
        );
        await player!.play();
        await _until(
          tester,
          () => player!.playbackPosition.inSeconds >= 18,
          'forward playback',
        );
        await player!.pause();
        await player!.seekTo(const Duration(seconds: 2));
        await _until(
          tester,
          () => player!.playbackPosition.inSeconds <= 3,
          'backward seek',
        );
        await player!.play();
        await _until(
          tester,
          () => player!.playbackPosition.inSeconds >= 3,
          'backward playback',
        );
        await completed.future.timeout(const Duration(seconds: 25));
        expect(workerErrors, isEmpty);
        expect(playerErrors, isEmpty);
        final output = File(
          '${directory.path}/original${name.endsWith('.mov') ? '.mov' : '.mp4'}',
        );
        expect(await output.length(), plain.length);
        await playbackEvents?.cancel();
        playbackEvents = null;
        await player!.stop();
        player!.dispose();
        player = null;
        await tester.pumpWidget(const SizedBox.shrink());
        expect(tester.takeException(), isNull);
      },
      timeout: const Timeout(Duration(minutes: 2)),
      skip: _fixtureBaseUrl.isEmpty,
    );
  }
}

Future<void> _until(
  WidgetTester tester,
  bool Function() condition,
  String label,
) async {
  final deadline = DateTime.now().add(const Duration(seconds: 25));
  while (!condition() && DateTime.now().isBefore(deadline)) {
    await tester.pump(const Duration(milliseconds: 100));
  }
  expect(condition(), isTrue, reason: 'Timed out waiting for $label');
}
