import "package:logging/logging.dart";
import "package:photos/models/ml/ml_versions.dart"
    show mlIndexFlagCoreML, mlIndexFlagRuntimeRust, mlIndexFlagWebGPU;
import "package:photos/services/machine_learning/ml_result.dart";
import "package:photos/utils/isolate/isolate_operations.dart";
import "package:photos/utils/isolate/super_isolate.dart";
import "package:photos/utils/ml_util.dart";
import "package:synchronized/synchronized.dart";

@pragma("vm:entry-point")
class MLIndexingIsolate extends SuperIsolate {
  @override
  Logger get logger => _logger;
  final _logger = Logger("MLIndexingIsolate");

  @override
  String get isolateName => "MLIndexingIsolate";

  @override
  bool get shouldAutomaticDispose => true;

  final _rustRuntimeLock = Lock();
  Map<String, dynamic>? _cachedRustRuntimeArgs;
  final Set<int> _runtimeFlagCombinations = {};

  @override
  Future<void> onDispose() => releaseRustRuntime();

  @override
  bool postFunctionlockStop(IsolateOperation operation) {
    return operation == IsolateOperation.analyzeImage &&
        shouldPauseIndexingAndClustering;
  }

  bool shouldPauseIndexingAndClustering = false;

  MLIndexingIsolate._privateConstructor();
  static final instance = MLIndexingIsolate._privateConstructor();
  factory MLIndexingIsolate() => instance;

  Future<MLResult?> analyzeImage(
    FileMLInstruction instruction,
    String filePath,
  ) async {
    _logger.info(
      "Skipping ML vector inference for ${instruction.fileKey}: mobile is search-only",
    );
    return null;
  }

  Future<void> prepareRustRuntime() async {
    // Indexing models are disabled on mobile; nothing to prepare.
  }

  Future<void> releaseRustRuntime() async {
    try {
      final cachedRustRuntimeArgs = _cachedRustRuntimeArgs;
      if (cachedRustRuntimeArgs == null) {
        return;
      }
      if (!isIsolateSpawned) {
        _cachedRustRuntimeArgs = null;
        return;
      }
      await _rustRuntimeLock.synchronized(() async {
        if (_cachedRustRuntimeArgs == null) {
          return;
        }
        if (!isIsolateSpawned) {
          _cachedRustRuntimeArgs = null;
          return;
        }
        try {
          await runInIsolate(IsolateOperation.releaseRustMlRuntime, {});
          _cachedRustRuntimeArgs = null;
        } catch (e, s) {
          _logger.warning("Could not release Rust runtime in isolate", e, s);
        }
      });
    } finally {
      _logAndResetRuntimeSummary();
    }
  }

  void _logAndResetRuntimeSummary() {
    if (_runtimeFlagCombinations.isEmpty) {
      return;
    }
    final summaries =
        _runtimeFlagCombinations
            .map(_formatRuntimeFlags)
            .toList(growable: false)
          ..sort();
    _logger.info("Rust ML indexing runtime summary: ${summaries.join(', ')}");
    _runtimeFlagCombinations.clear();
  }

  String _formatRuntimeFlags(int flags) {
    if ((flags & mlIndexFlagRuntimeRust) == 0) {
      return "unknown ($flags)";
    }
    final acceleratedProviders = <String>[];
    if ((flags & mlIndexFlagCoreML) != 0) {
      acceleratedProviders.add("CoreML");
    }
    if ((flags & mlIndexFlagWebGPU) != 0) {
      acceleratedProviders.add("WebGPU");
    }
    if (acceleratedProviders.isEmpty) {
      return "Rust (no CoreML/WebGPU flag)";
    }
    return "Rust+${acceleratedProviders.join('+')}";
  }

  Future<void> cleanupLocalIndexingModels() => releaseRustRuntime();
}
