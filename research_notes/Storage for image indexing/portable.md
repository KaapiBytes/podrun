# Portable image and video storage

## How does general-purpose object storage fit?

### Takeaway

I would place the long-lived originals in one private R2 Standard bucket when switching GPU providers is likely, and use local scratch for batches. A CPU machine is useful for CPU work and can be shut down after it writes its results.

### Cited Findings

- Standard costs $0.015 per GB-month with no retrieval or direct internet egress charge. The monthly free allowance covers 10 GB-months, 1 million Class A requests and 10 million Class B requests. Paid requests cost $4.50 and $0.36 per million respectively, rounded up to the next billing unit. [R2 pricing](https://developers.cloudflare.com/r2/pricing/)
- Cloudflare documents concurrent transfers with an S3-compatible rclone remote. With that remote configured, an illustrative direct upload is `rclone copy ./dataset r2:my-private-bucket/datasets/v1 --progress`. Multipart supports retrying failed parts on large media. [R2 rclone](https://developers.cloudflare.com/r2/examples/rclone/) [R2 uploads](https://developers.cloudflare.com/r2/objects/upload-objects/)

### Inferences

- At 2 MB per image, 100,000 images total 200 decimal GB. R2 would cost $3.00/month at list rate or $2.85 with the full storage allowance available, excluding compute and other costs. At 1 MB per image, 100 GB would cost $1.50 or $1.35. One read or write per image fits the assumed otherwise unused request allowances. Even free bandwidth still incurs worker time, and double copies of loose objects and shards consume double storage.

### Gaps

- Actual egress speed, decode time, and concurrent transfer throughput between an R2 location and Runpod require measurements of the target workload.

## How does this fit the local project?

### Takeaway

The existing Hugging Face store gives podrun a ready-made provider-independent path for versioned data. R2 requires a separate transfer step or store adapter.

### Cited Findings

- podrun's store registry has SSH and HF. The HF backend downloads selected dataset repo directories at pinned revisions or syncs bucket prefixes to disk before the run. Its standard path stages the selected input on each worker, so give each worker a distinct group/prefix for a parallel scan. [Store registry](/Users/shekharsastry/code/podrun/podrun/stores/__init__.py:69) [HF staging](/Users/shekharsastry/code/podrun/podrun/stores/hf.py:128)
- Hugging Face provides 100 GB of private storage to free users and 1 TB on PRO, with additional paid private storage starting at $18/TB-month. HF recommends fewer than 100,000 files in a dataset repo. Sequential WebDataset TAR shards, often around 1 GB, are supported. [HF storage](https://huggingface.co/docs/hub/storage-limits) [HF WebDataset](https://huggingface.co/docs/hub/datasets-webdataset)

### Inferences

- Choose the existing HF store if the corpus fits an already-paid or free quota and immediate integration matters. A sharded HF repo with a pinned commit is a simple input for a write-once scan. R2 is a good general-purpose managed bucket if the evolving archive and repeated cross-provider reads matter more.

### Gaps

- The owner has not specified existing storage subscriptions or unused quotas.
