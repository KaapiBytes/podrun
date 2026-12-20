# Runpod dataset placement

## Can data be loaded before paying for compute?

### Takeaway

Yes for regional network volumes in supported datacenters. Upload measured batches or shards directly from the source computer.

### Cited Findings

- The regional S3-compatible interface maps a volume ID to a bucket name and keys to paths. Generate a separate Runpod S3 credential and use a named AWS CLI profile with the datacenter ID and its specific endpoint. The upload needs no Pod and adds no fee for the API. [Runpod S3 API](https://docs.runpod.io/storage/s3-api)
- Runpod warns that a recursive sync over 10,000 files can fail or list slowly. It suggests smaller batches or separate copies. AWS CLI handles multipart uploads automatically for large files. [Runpod S3 API](https://docs.runpod.io/storage/s3-api)

### Inferences

- Use immutable, independently transferable image shards and a small manifest in a versioned directory. For loose originals that must retain direct lookup, copy in batches by prefix instead. A single cheap relay is an extra hop and a throughput dependency. A CPU machine is reasonable for a real metadata/decode task or when the target lacks direct upload.

### Gaps

- Source uplink, location, and bytes are unknown. No transfer or timings were measured.

## Where can workers share the data?

### Takeaway

Regional network volumes work across successive jobs, including clusters in their own datacenter. Runpod also offers a region-independent global volume with different operational constraints.

### Cited Findings

- A network volume survives Pod termination, supports Secure Cloud Pods, and can be attached during Instant Cluster creation at /workspace on every node. A volume restricts placement to its specific datacenter. Multiple Serverless datacenters require separate regional volumes and explicit replication. [Runpod network volumes](https://docs.runpod.io/storage/network-volumes)
- The native alternative is an object-backed global volume documented for Pods and GPU Serverless. Data survives compute turnover across regions. There are request charges, eventually visible updates, limited POSIX operations, and no direct S3 upload facility. A mounted Pod is needed to ingest data. CPU Pod attachment is supported through their REST API only. [Runpod global volumes](https://docs.runpod.io/storage/globalvolume/overview)

### Inferences

- A global volume may suit infrequently updated large shared inputs. Avoid asserting global volume support for named Instant Clusters, which the published global volume guide does not document.

### Gaps

- Steady-state throughput at the chosen datacenter and concurrency requires measuring the actual input pipeline.

## What does the regional volume cost?

### Takeaway

Runpod standard regional network storage lists $0.07 per allocated GB-month for the first TB and $0.05 per additional GB-month, billed hourly.

### Cited Findings

- The capacity is chosen up front. Default monthly rate above, with a premium high-performance tier. The provider describes network volumes as delivering around 200–400 MB/s, dependent on environment, and does not guarantee these rates per reader. [Runpod network volumes](https://docs.runpod.io/storage/network-volumes) [Runpod volume guidance](https://www.runpod.io/blog/network-volumes-on-runpod-what-they-are-and-when-you-need-one)
- The Pod volume disk is separate, is deleted with a terminated Pod, and costs $0.10 per GB-month when running or $0.20 when stopped. Pod ingress and egress are free on Runpod’s side. Runpod recommends external backup for important data. [Runpod pricing](https://docs.runpod.io/pods/pricing)

### Inferences

- Under 1 TB, 100 GB provisioned for a full month costs $7, 250 GB costs $17.50, 500 GB costs $35. A short-lived 250 GB regional cache held for 24 hours costs about $0.58 using a 30-day month. Charge the whole allocated capacity including headroom. Use a temporary shared cache when repeatedly staging shards would waste more in compute hours or external transfer charges.

### Gaps

- Hourly billing and tier rates are published. A global storage price per GB-month was not confirmed in its current documentation, so avoid a numerical comparison for that product.
