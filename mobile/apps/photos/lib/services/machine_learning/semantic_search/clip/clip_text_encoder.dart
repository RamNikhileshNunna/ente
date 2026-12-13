import "package:flutter/foundation.dart";
import "package:logging/logging.dart";
import "package:onnx_dart/onnx_dart.dart";
import "package:onnxruntime/onnxruntime.dart";
import "package:photos/service_locator.dart" show isLocalGalleryMode;
import "package:photos/services/machine_learning/ml_model.dart";
import "package:photos/services/machine_learning/semantic_search/clip/clip_text_tokenizer.dart";
import "package:photos/services/remote_assets_service.dart";
import "package:photos/utils/ml_util.dart";
import "package:photos/utils/network_util.dart";

/// Google EmbeddingGemma 2 ONNX Q4 multimodal/text encoder (768-dim).
///
/// Requires `model_q4.onnx`, companion `model_q4.onnx_data`, and `tokenizer.json`
/// in the same directory so ONNX Runtime resolves external weights cleanly.
class ClipTextEncoder extends MlModel {
  static const kModelBaseUrl =
      "https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/main";
  static const kAssetSubdir = "embeddinggemma2";

  static const kRemoteBucketModelPath = "onnx/model_q4.onnx";
  static const kLocalModelRelativePath = "$kAssetSubdir/model_q4.onnx";
  static const kModelSha256 =
      "f9eeba97acddf139b8ee2ddf04bc30dceafa88de93fadf74d7644e0d61a477a9";

  static const kRemoteModelDataPath = "onnx/model_q4.onnx_data";
  static const kLocalModelDataRelativePath = "$kAssetSubdir/model_q4.onnx_data";
  static const kModelDataSha256 =
      "c3975f2d1ab7a1878ae31a7d7a9b7804a827aff3800b60dfceafce21cac3df49";

  static const _kVocabRemotePath = "tokenizer.json";
  static const kLocalVocabRelativePath = "$kAssetSubdir/tokenizer.json";
  static const kVocabSha256 =
      "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4";

  static const _modelName = "ClipTextEncoder";

  @override
  String get modelRemotePath => "$kModelBaseUrl/$kRemoteBucketModelPath";

  String get modelDataRemotePath => "$kModelBaseUrl/$kRemoteModelDataPath";

  @override
  String get modelSha256 => kModelSha256;

  String get vocabRemotePath => "$kModelBaseUrl/$_kVocabRemotePath";
  String get vocabSha256 => kVocabSha256;

  @override
  Logger get logger => _logger;
  static final _logger = Logger('ClipTextEncoder');

  @override
  String get modelName => _modelName;

  // Singleton pattern
  ClipTextEncoder._privateConstructor();
  static final instance = ClipTextEncoder._privateConstructor();
  factory ClipTextEncoder() => instance;

  Future<bool> hasAllModelAssets() async {
    final hasGraph = await RemoteAssetsService.instance.hasNamedAsset(
      kLocalModelRelativePath,
    );
    final hasData = await RemoteAssetsService.instance.hasNamedAsset(
      kLocalModelDataRelativePath,
    );
    final hasVocab = await RemoteAssetsService.instance.hasNamedAsset(
      kLocalVocabRelativePath,
    );
    return hasGraph && hasData && hasVocab;
  }

  Future<String> downloadTokenizer([bool forceRefresh = false]) async {
    return RemoteAssetsService.instance.getNamedAssetPath(
      vocabRemotePath,
      relativePath: kLocalVocabRelativePath,
      refetch: forceRefresh,
      expectedSha256: kVocabSha256,
    );
  }

  @override
  Future<String> downloadModel([bool forceRefresh = false]) async {
    await RemoteAssetsService.instance.getNamedAssetPath(
      modelDataRemotePath,
      relativePath: kLocalModelDataRelativePath,
      refetch: forceRefresh,
      expectedSha256: kModelDataSha256,
    );
    return RemoteAssetsService.instance.getNamedAssetPath(
      modelRemotePath,
      relativePath: kLocalModelRelativePath,
      refetch: forceRefresh,
      expectedSha256: kModelSha256,
    );
  }

  @override
  Future<String?> downloadModelSafe() async {
    final hasGraph = await RemoteAssetsService.instance.hasNamedAsset(
      kLocalModelRelativePath,
    );
    final hasData = await RemoteAssetsService.instance.hasNamedAsset(
      kLocalModelDataRelativePath,
    );
    if (hasGraph && hasData) {
      return downloadModel(false);
    }
    if (isLocalGalleryMode || await canUseHighBandwidth()) {
      return downloadModel(false);
    }
    logger.warning(
      'Cannot return EmbeddingGemma 2 model path as it is not available locally and high bandwidth is not available.',
    );
    return null;
  }

  @override
  Future<(String, String)> getModelNameAndPath() async {
    final path = await downloadModel(false);
    return (modelName, path);
  }

  static Future<List<double>> predict(Map args) async {
    final text = args["text"] as String;
    final address = args["address"] as int;
    final startTime = DateTime.now();
    final List<int> tokenize = await ClipTextTokenizer.instance.tokenize(text);
    final int32list = Int32List.fromList(tokenize);
    final tokenizeTime = DateTime.now();
    final tokenizeMs = tokenizeTime.difference(startTime).inMilliseconds;
    try {
      late List<double> embedding;
      if (MlModel.usePlatformPlugin) {
        embedding = await _runPlatformPluginPredict(int32list);
      } else {
        embedding = _runFFIBasedPredict(int32list, address);
      }
      final inferTime = DateTime.now();
      final inferMs = inferTime.difference(tokenizeTime).inMilliseconds;
      final totalMs = inferTime.difference(startTime).inMilliseconds;
      _logger.info(
        "Clip text predict took $totalMs ms (predict: $inferMs ms, tokenize: $tokenizeMs ms) for text: '$text'",
      );
      return embedding;
    } catch (e, s) {
      _logger.severe(
        "Clip text inference failed  (PlatformPlugin: ${MlModel.usePlatformPlugin})",
        e,
        s,
      );
      rethrow;
    }
  }

  static List<double> _runFFIBasedPredict(Int32List int32list, int address) {
    final runOptions = OrtRunOptions();
    final data = List.filled(1, int32list);
    final inputOrt = OrtValueTensor.createTensorWithDataList(data, [1, 77]);
    final inputs = {'input': inputOrt};
    final session = OrtSession.fromAddress(address);
    final outputs = session.run(runOptions, inputs);
    final embedding = (outputs[0]?.value as List<List<double>>)[0];
    inputOrt.release();
    runOptions.release();
    for (var element in outputs) {
      element?.release();
    }
    normalizeEmbedding(embedding);
    return embedding;
  }

  static Future<List<double>> _runPlatformPluginPredict(
    Int32List int32list,
  ) async {
    final OnnxDart plugin = OnnxDart();
    final result = await plugin.predictInt(int32list, _modelName);
    final List<double> embedding = result!.sublist(0, 768);
    normalizeEmbedding(embedding);
    return embedding;
  }
}
