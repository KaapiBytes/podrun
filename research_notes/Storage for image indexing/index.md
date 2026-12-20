# Indexing workflow for images and videos

## What work belongs in the first pass?

### Takeaway
Catalog during ingestion on the source machine or a CPU close to the existing bytes. A catalog of paths, dimensions and hashes needs no GPU. A visual-similarity index adds model inference.

### Cited Findings
- Pillow reads metadata on open and reads pixels when loading the image. A header check and a full decode give different validation coverage. [Pillow file handling](https://pillow.readthedocs.io/en/stable/reference/open_files.html)
- ffprobe reports container and stream information in machine-readable form. [FFmpeg ffprobe](https://ffmpeg.org/ffprobe.html)
- Exact Faiss Flat uses four bytes per dimension per vector in FP32. An optional example at 100,000 images and 768 components is 307.2 MB decimal in raw vectors, before ID mappings and metadata. [Faiss index sizes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

### Inferences
- Inventory once and calculate total encoded bytes. Assign a stable asset ID, keep original relative path, byte length, content hash, dimensions, and uploaded object key or shard and member name. Preserve paths separately when duplicates share a hash. Hash during packing or ingest. Publish a versioned Parquet manifest after verifying uploads.
- If search by visual content is desired, one GPU plus CPU decode workers is a reasonable first pilot. Save embeddings with IDs and model/preprocessing revision in a separate derived dataset. For search, an exact CPU index is a reasonable starting point at 100k and avoids a vector service before its throughput is needed. A metadata-only job ends after cataloging.
- Keep large videos individually addressable. Catalog duration, dimensions, and codec. For visual indexing sample frames or clips to a specified policy, keep timestamps and source video ID with embeddings. Group work by video and progress through timestamps in order to reuse the decoder.

### Gaps
- The user's index semantics, input byte sizes, and acceptable search latency are unknown.

## How should workers consume the media?

### Takeaway
Stream each partition once for a sequential index. Cache the active shards on worker-local SSD when passes repeat, random reads matter, or a cold-throughput pilot shows workers waiting on data.

### Cited Findings
- WebDataset groups files and metadata into TAR shards and supports sequential streaming reads. The documentation describes typical shards near 1 GB. [Hugging Face WebDataset](https://huggingface.co/docs/hub/datasets-webdataset)

### Inferences
- With loose files already online, measure concurrent direct reads before rewriting the collection. When uploading a new collection for full scans, an illustrative 256 MB–1 GB per uncompressed TAR shard bounds retry and download size and turns many small remote accesses into sequential reads. Use original encoded JPEG/PNG bytes. Small groups preserve manageable retries. If individual browsing or replacements are central, use one object per original or index byte offsets for suitable uncompressed shards. Maintaining both views consumes more storage.
- Distribute distinct shards via a static list or work queue, with bounded prefetch. For a one-pass index, four workers should read approximately one corpus in total, absent retries. Four full replicas multiply transfer and local disk requirements. Keep enough local space for current and next shard plus decoder scratch. No always-on relay is needed.
- Benchmark several representative shards (e.g. 1,000 images) with one worker, same model and preprocessing. Compare end-to-end images/s for direct input vs preloaded local SSD, measure initial transfer separately, GPU idle time and decode/loader wait. Estimate the job duration as 100,000 divided by measured images/s. Required aggregate input MB/s equals images/s times mean encoded MB per image. Illustrative 200 images/s and 2 MB images demand 400 MB/s and imply 8m20s for inference if sustained, excluding initial upload/setup. If even the local copy stalls, investigate decode/batching. Only scale past one GPU when measured time or throughput requires it.

### Gaps
- No guarantee of network transfer or embedding throughput on a particular Pod, volume, origin, or video decoder.

## How do retries and updates avoid a full reindex?

### Takeaway
Track input versions and successful outputs using durable IDs, so restarting a worker means retrying only unfinished work.

### Cited Findings
- Explicit IDs or a separate positional mapping are needed for named assets with a flat Faiss index. [Faiss index operations](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

### Inferences
- Partition an immutable input manifest. Each worker writes a separate durable result per partition containing stable IDs, input hashes, model/preprocessing revision, embeddings, and explicit error rows for corrupt media. Publish a completion record only after the result passes count/hash validation. One coordinator composes completed partitions. Concurrent attempts should use distinct result names and publish one winning completion record or deduplicate at merge. Never require workers to append to one shared Parquet file or search index.
- For later changes compare content hash and model/preprocessing version with durable results. Embed new or changed inputs and reuse unmodified results. Build a new index snapshot from saved vectors and the current manifest, which also handles deletions without rereading pixels. A new encoder generally requires regenerating embeddings. Packing only new batches into fresh immutable shards limits rewrites.

### Gaps
- Checkpoint size and worker counts depend on actual item sizes and run duration.
