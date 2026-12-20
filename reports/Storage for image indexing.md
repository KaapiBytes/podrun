# Indexing 100,000 images on a disposable GPU Pod

Use Scenario A for occasional indexing and training. Rent one GPU Pod with enough machine-attached storage for the run. Download the dataset from its original source directly to the Pod, build the index there, and bring the useful results back to the Mac. Verify the exported copies before terminating the Pod. [Storage decision](../CLOUD_GPU_STORAGE_DECISION.md)

## Size the working disk

Count the encoded bytes and estimate the largest amount of data that will coexist on disk. For example, 100,000 images at 2 MB each occupy 200 GB before model weights, extracted copies, temporary files, embeddings, or checkpoints. If the downloaded archive and extracted images will coexist, allow space for both. Processing one archive at a time can reduce the peak. The decision suggests 200–500 GB as an initial range, with the actual request set per job and subject to host capacity.

When the originals are already on Hugging Face or a public dataset server, fetch the pinned revision or checksummed release from inside the Pod. If the only copy is on the Mac, keep the originals there and transfer the required files directly to the Pod. At the measured 49.829 Mb/s home uplink, a 200 GB transfer takes about nine hours under ideal conditions. For a metadata-only index on a Mac-only collection, build the catalog on the Mac and skip the GPU rental.

## Make the first pass reusable

1. **Catalog on ingest.** Record each asset's stable ID, source path, dataset version, byte size, checksum and dimensions in a manifest. For video, also record duration and codec. Use source-relative paths so the catalog works on a fresh Pod.
2. **Compute visual embeddings if needed.** Start with one GPU and time a representative sample from the attached disk. Record the encoder and preprocessing versions. Write results in batches with asset IDs and decode errors. For video embeddings, include frame or clip timestamps.
3. **Export the expensive work.** Copy the manifest, embeddings or search index, checkpoints, configuration and logs to the Mac or an existing durable destination. Check the copied files against the Pod's checksums and reconcile completed and failed asset IDs with the manifest. Then terminate the Pod. On a later run, use the saved manifest and embeddings to process only new or changed assets for the same encoder and preprocessing version.

## When to revisit storage

Record the time spent downloading and preparing data across sessions. Compare its cost in billed GPU time with the cost of retaining a working copy between runs. Frequent reuse, a large private collection that repeatedly crosses the home uplink, or multiple Pods needing simultaneous access are reasons to revisit shared storage with the user. [Decision criteria](../CLOUD_GPU_STORAGE_DECISION.md#9-explicit-triggers-to-reconsider-scenario-b-or-another-architecture)
