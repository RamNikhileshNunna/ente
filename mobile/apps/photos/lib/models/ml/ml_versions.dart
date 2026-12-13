import "dart:io" show Platform;

const faceMlVersion = 1;
const clipMlVersion = 2;
const clusterMlVersion = 1;
const petMlVersion = 1;
const minimumClusterSize = 2;

/// Whether the client generates new CLIP image embeddings locally.
///
/// When false, the client only hydrates precomputed v2 CLIP embeddings from
/// remote mldata and runs the CLIP text encoder on-device for query inference
/// and matching, while keeping face and pet indexing unchanged.
const bool isLocalClipImageGenerationEnabled = false;

/// Bits for the `flags` bitmask on RemoteFaceEmbedding / RemoteClipEmbedding.
/// Once shipped, a bit's meaning is immutable — only add new bits.
const int mlIndexFlagRuntimeRust = 1 << 0;

const embeddingFetchLimit = 200;
final fileDownloadMlLimit = Platform.isIOS ? 5 : 10;
const maxFileDownloadSize = 100000000;
