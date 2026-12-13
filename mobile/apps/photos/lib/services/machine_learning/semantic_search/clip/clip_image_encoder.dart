import "dart:typed_data" show Uint8List, Float32List;

import "package:logging/logging.dart";
import "package:onnx_dart/onnx_dart.dart";
import "package:onnxruntime/onnxruntime.dart";
import "package:photos/models/ml/face/dimension.dart";
import "package:photos/service_locator.dart" show isLocalGalleryMode;
import "package:photos/services/machine_learning/ml_model.dart";
import "package:photos/services/machine_learning/semantic_search/clip/clip_text_encoder.dart";
import "package:photos/services/remote_assets_service.dart";
import "package:photos/utils/image_ml_util.dart";
import "package:photos/utils/ml_util.dart";
import "package:photos/utils/network_util.dart";

/// Google EmbeddingGemma 2 ONNX Q4 vision encoder (`vision_encoder_q4.onnx`).
///
/// Requires companion `vision_encoder_q4.onnx_data` and `model_q4.onnx` in the
/// same directory for full image-to-embedding inference in Rust.
class ClipImageEncoder extends MlModel {
  static const kModelBaseUrl = ClipTextEncoder.kModelBaseUrl;
  static const kAssetSubdir = ClipTextEncoder.kAssetSubdir;

  static const kRemoteBucketModelPath = "onnx/vision_encoder_q4.onnx";
  static const kLocalModelRelativePath =
      "$kAssetSubdir/vision_encoder_q4.onnx";
  static const kModelSha256 =
      "7ea284226d4938f0ad921ab091f1d80a9ca699aa802984ef5cd5eec4f4761d96";

  static const kRemoteModelDataPath = "onnx/vision_encoder_q4.onnx_data";
  static const kLocalModelDataRelativePath =
      "$kAssetSubdir/vision_encoder_q4.onnx_data";
  static const kModelDataSha256 =
      "0a9d6c927334f152a33dd90874f65d6ea5228999abe6a450d3f7813677fa704c";

  static const _modelName = "ClipImageEncoder";

  @override
  String get modelRemotePath => "$kModelBaseUrl/$kRemoteBucketModelPath";

  String get modelDataRemotePath => "$kModelBaseUrl/$kRemoteModelDataPath";

  @override
  String get modelSha256 => kModelSha256;

  @override
  Logger get logger => _logger;
  static final _logger = Logger('ClipImageEncoder');

  @override
  String get modelName => _modelName;

  // Singleton pattern
  ClipImageEncoder._privateConstructor();
  static final instance = ClipImageEncoder._privateConstructor();
  factory ClipImageEncoder() => instance;

  @override
  Future<String> downloadModel([bool forceRefresh = false]) async {
    await ClipTextEncoder.instance.downloadModel(forceRefresh);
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
    final hasTextModel = await RemoteAssetsService.instance.hasNamedAsset(
      ClipTextEncoder.kLocalModelRelativePath,
    );
    final hasTextData = await RemoteAssetsService.instance.hasNamedAsset(
      ClipTextEncoder.kLocalModelDataRelativePath,
    );
    if (hasGraph && hasData && hasTextModel && hasTextData) {
      return downloadModel(false);
    }
    if (isLocalGalleryMode || await canUseHighBandwidth()) {
      return downloadModel(false);
    }
    logger.warning(
      'Cannot return EmbeddingGemma 2 vision encoder path as it is not available locally and high bandwidth is not available.',
    );
    return null;
  }

  @override
  Future<(String, String)> getModelNameAndPath() async {
    final path = await downloadModel(false);
    return (modelName, path);
  }

  static Future<List<double>> predict(
    Dimensions dim,
    Uint8List rawRgbaBytes,
    int sessionAddress, [
    int? enteFileID,
  ]) async {
    final startTime = DateTime.now();
    final inputList = await preprocessImageClip(dim, rawRgbaBytes);
    final preprocessingTime = DateTime.now();
    final preprocessingMs = preprocessingTime
        .difference(startTime)
        .inMilliseconds;
    late List<double> result;
    try {
      if (MlModel.usePlatformPlugin) {
        result = await _runPlatformPluginPredict(inputList);
      } else {
        result = _runFFIBasedPredict(inputList, sessionAddress);
      }
    } catch (e, stackTrace) {
      _logger.severe(
        "Clip image inference failed${enteFileID != null ? " with fileID $enteFileID" : ""}  (PlatformPlugin: ${MlModel.usePlatformPlugin})",
        e,
        stackTrace,
      );
      rethrow;
    }
    final inferTime = DateTime.now();
    final inferenceMs = inferTime.difference(preprocessingTime).inMilliseconds;
    final totalMs = inferTime.difference(startTime).inMilliseconds;
    _logger.info(
      "Clip image predict took $totalMs ms${enteFileID != null ? " with fileID $enteFileID" : ""} (inference: $inferenceMs ms, preprocessing: $preprocessingMs ms)",
    );
    return result;
  }

  static List<double> _runFFIBasedPredict(
    Float32List inputList,
    int sessionAddress,
  ) {
    final inputOrt = OrtValueTensor.createTensorWithDataList(inputList, [
      1,
      3,
      256,
      256,
    ]);
    final inputs = {'input': inputOrt};
    final session = OrtSession.fromAddress(sessionAddress);
    final runOptions = OrtRunOptions();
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
    Float32List inputList,
  ) async {
    final OnnxDart plugin = OnnxDart();
    final result = await plugin.predict(inputList, _modelName);
    final List<double> embedding = result!.sublist(0, 768);
    normalizeEmbedding(embedding);
    return embedding;
  }
}
