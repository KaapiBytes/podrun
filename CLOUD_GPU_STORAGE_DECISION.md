# Cloud GPU Storage and Remote Development — Decision Record

**Status:** DECIDED — **Scenario A: disposable GPU Pods with attached storage**  
**Decision date:** 2026-11-22  
**Purpose:** Background context for a Codex agent assisting with remote GPU development, dataset management, and experiments.  
**Scope:** The architecture discussion and decision in the ChatGPT conversation. This is not a provider contract or a verified, live pricing sheet.

## 1. Executive decision

**After evaluating the alternatives, the user chose Scenario A:** rent a GPU machine/Pod with sufficiently large **temporary, machine-attached storage**; download datasets **directly from their original internet sources to the cloud machine**; run experiments and training; copy back any important results; and **terminate the Pod** when finished.

Treat this as the default for initial implementations. Do **not** silently replace it with persistent network volumes, a home-hosted training filesystem, or a permanent cloud workstation. Those are documented alternatives to revisit when measurements and needs justify them.

**Motivations:**
- GPU use is expected to be **occasional**, including computer vision workloads and possible model fine-tuning.
- The user wants something that feels like a "laptop in the cloud": SSH/remote development, Linux/PyTorch/CUDA environment, local-looking filesystem, enough disk for datasets, and freedom to download datasets directly.
- Avoid making the home network the training-data path.
- Minimize charges during idle periods; paying to preserve multiple TB of rarely accessed data may be counterproductive.
- Prefer starting small and buying persistence only when repeated setup/download overhead warrants it.

**Important distinction:** Scenario A means **disposable**. Pod volume data and machine-local configuration are lost at **termination**, unless explicitly exported or backed up first.

## 2. Measured home internet and implications

The user ran Apple's `networkQuality` on their MacBook Pro and got:

```text
Uplink capacity:   49.829 Mbps
Downlink capacity: 458.953 Mbps
Responsiveness:    Medium (176.432 milliseconds | 340 RPM)
Idle Latency:      34.150 milliseconds | 1756 RPM
```

Approximate theoretical throughput:
- **Upload:** 49.829 / 8 ≈ **6.23 MB/s**.
- **Download:** 458.953 / 8 ≈ **57.37 MB/s**.
- Upload speed is the primary bottleneck if a rented GPU reads training data from the user's home Mac/server.
- These figures are maximums; real transfers can be slower due to protocol overhead, remote host limits, congestion, and many-small-file latency.

Illustrative **minimum** transfer times, assuming decimal GB and sustained measured throughput:

| Dataset size | Mac → cloud at ~49.8 Mbps | Cloud → Mac at ~459 Mbps |
|---|---:|---:|
| 1 GB | ~2.7 min | ~17 sec |
| 10 GB | ~27 min | ~2.9 min |
| 50 GB | ~2.2 h | ~14.5 min |
| 100 GB | ~4.5 h | ~29 min |
| 500 GB | ~22.3 h | ~2.4 h |

**Conclusion:** Do not stream the main training dataset from the home filesystem over NFS/Tailscale for routine training. Direct **cloud-to-cloud/public-source downloads** avoid the home upload bottleneck, though their speed still depends on source and provider limits.

## 3. Terminology and storage fundamentals

- **Network volume:** Storage hosted on another machine/service, presented as a filesystem or accessible through a provider's storage interface. It decouples storage from compute; it may be shared by multiple machines and may persist when compute stops.
- **Container disk:** The ephemeral writable disk associated with the container; typically lost when a Pod stops or is removed. Do not put irreplaceable outputs here.
- **Machine-attached / Pod volume disk:** Provisioned storage associated with a specific Pod. On Runpod, this can survive a **stop** but is deleted when the Pod is **terminated**. Capacity/placement depend on the host; a requested 2 TB is not universally available.
- **Persistent network volume:** Provisioned separately from a Pod; persists independently of Pod termination, and can be attached to compatible Pods in the relevant data center. Billed while the volume exists.
- **Object storage (S3 and S3-compatible):** Durable object-based API access, not inherently a normal POSIX filesystem; `rclone mount`/FUSE approximations have limitations (particularly concurrency and small random I/O).
- **Local SSD:** Storage close to the GPU; often best for scratch space and high-throughput active training, but lifetime/availability depend on the host and instance type.

**Performance note:** A provider's "volume disk" is not always guaranteed to be a dedicated physical local NVMe SSD. Benchmark actual throughput and IOPS if training performs many small random reads.

## 4. All architectures considered

### Option A1 — Shared independent cloud storage

**Topology:** Mac ⇄ S3/object storage or managed network filesystem ⇄ GPU machine.

Examples: AWS S3, compatible object stores, AWS EFS, Google Cloud Filestore, Azure Files.

- Both machines access cloud-resident data, without depending on the home machine staying online.
- Good for reusable datasets, checkpoints, and cross-provider workflows.
- Higher complexity and ongoing storage charges; object stores need sync or mount tooling.
- Does not imply fully POSIX-correct shared-disk semantics; avoid unsafe concurrent writes.

**Decision:** Not selected as the default for occasional runs, but a valid future option.

### Option A2 — Home server/Mac exports storage to rented GPU

**Topology:** Home Mac, NAS, or Linux server (NFS/SMB/SFTP) ⇄ Tailscale/VPN ⇄ rented Linux GPU; GPU mounts the home files.

- A genuine shared folder is possible using NFS/SMB over an appropriately configured private network, or SSHFS/SFTP for file access.
- Home machine must be powered on and accessible; remote provider must permit VPN/client networking.
- **Home upload is ~50 Mbps (~6.2 MB/s theoretical)**, plus latency and small-file overhead.
- Not recommended for training directly against large image datasets; reasonable for code, small files, interactive development, and occasional transfers.
- Never expose NFS/SMB directly to the public internet. Configure appropriate VPN, firewall rules, permissions, and credentials.

**Decision:** Not selected for training storage.

### Option A3 — GPU/provider-side storage accessed from the Mac

**Topology:** Mac ⇄ SSH/SFTP/SSHFS or provider storage API ⇄ cloud GPU / provider volume.

- A provider-specific **network volume** may be accessible from the Mac using an S3-compatible API even when not directly mountable in Finder.
- Some mounted volume access can be exposed from a running Linux machine via SSHFS, subject to the provider and local OS capabilities.
- On Runpod, network volume data is usually available inside an attached Pod at `/workspace`; some data centers support an S3-compatible API for direct transfers without a GPU Pod.
- SSHFS mounts require a reachable machine; provider APIs can avoid needing a running GPU.

**Decision:** Useful when persistent storage is justified, not necessary for initial Scenario A.

### Scenario A — Disposable rented GPU + sufficiently large attached disk **[CHOSEN]**

**Topology:** Mac ⇄ SSH/VS Code Remote SSH ⇄ rented Runpod GPU Pod with machine-attached volume. The Pod downloads datasets **directly from Hugging Face/public sources/object storage**.

- Treat it as a remote Linux development workstation for the duration of a run, not as an indefinitely owned laptop.
- Develop over SSH, run experiments on the Pod, store datasets/checkpoints on the provisioned Pod volume, and transfer valuable outputs to durable storage before ending the session.
- Terminate rather than leave stopped once done, to eliminate continuing Pod volume charges and GPU charges.
- Every subsequent Pod is a fresh environment; use a container image, setup script, Git repo, and explicit dependency pins to make recreation fast.
- A **2 TB** machine-attached disk may be possible on some hosts but must be verified for the particular GPU/host. Start with **200–500 GB** unless actual datasets require more.
- Practical upside: no recurring idle data cost after termination.
- Practical downside: repeated dataset downloads, environment restoration, and possible reprocessing; loss of unexported data on termination.

**Decision:** Selected after deliberation as the initial default for occasional GPU use.

### Scenario B — Persistent cloud development storage / network volume

**Topology:** Mac ⇄ SSH/API ⇄ GPU Pod attached to persistent 2 TB (or smaller) network volume.

- Create persistent network volume in a compatible Runpod data center; attach it to Pods created there; work in its mount path (often `/workspace`).
- Terminate GPU Pod after each session while retaining datasets, weights, checkpoints, etc. on the separately billed network volume.
- Another Pod can resume with the stored data. Some environments allow using a CPU Pod for non-GPU management tasks.
- **Continuous storage charge** persists even with no GPU running.
- Best when repeated download/setup time or large recurring datasets justify the ongoing expense.
- Check rules for simultaneous writers and backups; network volume is not a backup.

**Decision:** Explicitly considered, deferred until justified by actual usage.

## 5. Runpod suitability and access

Runpod was the main rental provider discussed. The common remote-development workflow is:

1. Choose a GPU and suitable template/container image (e.g., PyTorch + CUDA).
2. Provision sufficient **volume disk** on the Pod, subject to host capacity and price shown in console.
3. Launch the Pod. Open its web terminal or connect via SSH / VS Code Remote SSH.
4. Download public datasets **from within the Pod**, e.g.:

   ```bash
   mkdir -p /workspace/datasets
   cd /workspace/datasets
   wget -c 'DATASET_DOWNLOAD_URL'
   ```

5. Clone/pull code via Git; install only necessary dependencies; run training.
6. Save experiment outputs/checkpoints to `/workspace` or the chosen attached volume location. Verify the actual mount path for the selected template.
7. Transfer or back up everything needed for future work (for example checkpoints, training logs, configuration, metrics, and any irreproducible dataset processing).
8. **Terminate the Pod**, not merely stop it, once exports are verified.

Runpod provides a Linux/container development environment, not necessarily a conventional always-on full virtual machine or graphical laptop. A 2 TB disk is an option to investigate **per host**, not a guaranteed capacity on every GPU offering.

### Optional SSH/development features

- VS Code Remote SSH, terminal, Git, JupyterLab (when enabled/secured), or `scp`/`rsync` for transfers.
- Tailscale can be useful for private remote access where deployment permits it; it is **not required** for ordinary Runpod SSH workflows.
- Large structured vision datasets can be prepacked into **WebDataset tar shards** or similar larger files to reduce small-file overhead and improve sequential I/O. This is an optimization, not a prerequisite for Scenario A.

## 6. Billing model and examples discussed

**Critical billing distinction** — per previously discussed Runpod model:

| Pod state/action | GPU compute billing | Attached Pod volume disk billing | Pod volume data |
|---|---|---|---|
| Running | Yes | Yes | Retained |
| Stopped | No | Yes, potentially at a higher rate | Retained |
| Terminated | No | No | **Deleted** |

A **separate network volume** keeps incurring storage charges after Pod termination until the network volume itself is deleted.

### Illustrative historical rates used in this conversation

The earlier discussion cited **approximately**:

- GPU: example **$1.00/hour** for arithmetic only; *not* a quote for a specific GPU.
- Attached Pod volume disk while running: **$0.10 per GB-month**.
- Attached Pod volume disk while stopped: **$0.20 per GB-month**.
- Standard network volume: various figures were mentioned (roughly **$0.05–$0.07 per GB-month** depending on tier/size). The discussion's 2 TB estimate was **~$100–$120/month**, while a smaller-volume example used **$7/month for 100 GB**. **Do not assume these figures apply unchanged to any specific data center or storage tier.**
- The conversation stated that Runpod advertised no platform ingress/egress transfer fees; verify the current terms, endpoints, and any applicable third-party data-source charges before budgeting.

Storage rates and billing granularity vary by offering and can change. **Before purchasing, inspect current Runpod console prices, stop/terminate semantics, and capacity for the chosen GPU and region.**

### Example A: 2,000 GB, GPU for 10 hours, then terminate

At the *illustrative* rates and 720 hours/month:

- GPU: 10 h × $1/h = **$10.00**.
- Volume disk: 2,000 GB × $0.10/(GB-month) × (10/720) ≈ **$2.78**.
- **Total ≈ $12.78** for this session, excluding any extra container disk, taxes, and other add-ons.
- After termination, the **Pod volume no longer exists** and stops accruing charges.

### Example B: stopping instead of terminating

Using an illustrative $0.20/GB-month stopped volume price:

- 2,000 GB × $0.20/GB-month = **$400/month**, or approximately **$13.33/day** (30-day month), **even with no GPU running**.

This is why stopping a large-volume Pod between occasional experiments is usually poor economics.

### Example C: smaller disposable sessions

Four 10-hour sessions, a $1/h example GPU, and 500 GB attached volume per session at $0.10/GB-month:

- GPU: 40 × $1 = **$40.00**.
- Storage: 4 × 500 × $0.10 × (10/720) ≈ **$2.78**.
- **Total ≈ $42.78**, plus extras/overhead not modeled.

**Provisioned capacity, not file bytes consumed, is generally what drives volume costs.** Do not assume a 2 TB disk is bundled at no cost with GPU rental.

## 7. Provider landscape covered

| Provider | Service relevant to discussion | Distinguishing notes |
|---|---|---|
| **Runpod** | GPU Pods, Pod volume disk, network volumes | Central choice for GPU rental; machine-attached ephemeral/detachable? verify per offering; network volumes persist independently |
| **AWS** | Amazon EFS, S3, EC2 storage | EFS is managed network filesystem; S3 is object storage |
| **Google Cloud** | Filestore, Cloud Storage | Managed NFS versus object storage |
| **Microsoft Azure** | Azure Files | Managed SMB/NFS shares |
| **DigitalOcean** | Block Storage Volumes | Network-attached block storage for a Droplet, unlike a broadly shared filesystem |

**Do not conflate:** Runpod Pod volume disk vs Runpod network volume; managed NAS/NFS vs block disk; S3-compatible API vs POSIX-mounted filesystem.

Useful provider URLs (documentation/pricing should be rechecked):
- Runpod console: https://console.runpod.io/
- Runpod network volume overview: https://www.runpod.io/blog/network-volumes-on-runpod-what-they-are-and-when-you-need-one
- AWS EFS: https://aws.amazon.com/efs/
- Google Cloud Filestore: https://cloud.google.com/filestore
- Azure Files: https://azure.microsoft.com/en-us/products/storage/files
- DigitalOcean Block Storage: https://www.digitalocean.com/products/block-storage

## 8. What to implement for Scenario A

### Minimum viable workflow

- Define the selected GPU, expected working data size, and maximum budget per session.
- Provision only as much Pod volume as needed (try 200–500 GB before 2 TB unless the workload requires 2 TB).
- Standardize on a reproducible GPU container image or bootstrap script with pinned Python/CUDA/PyTorch dependencies.
- Keep source code and configuration in Git; do not embed long-lived secrets in images or repos.
- Download datasets *on the remote Pod* when publicly accessible. Use `wget -c`, `curl`, Hugging Face tooling, or cloud-native CLI as appropriate.
- Record dataset URLs, versions, checksums, and preprocessing commands.
- Write experiments and outputs to known paths. Log enough metadata to reproduce results.
- Before terminating: export checkpoints, useful model artifacts, evaluation results, configuration, and logs; verify the exported copies.
- Terminate the Pod; check the console to ensure no Pod/volume resources remain unexpectedly billable.

### Candidate folder layout on the Pod

```text
/workspace/
├── src/                 # git checkout or project code
├── datasets/            # downloaded source data and optional shards
├── pretrained/          # base model weights
├── runs/                # logs, configs, metrics
├── checkpoints/         # model checkpoints
└── scripts/             # bootstrap/download/export scripts
```

### Guardrails for Codex agent

1. **Use Scenario A by default**; it was selected after explicit comparison of alternatives.
2. Do not recommend training via NFS directly from home as the default with ~49.8 Mbps uplink.
3. Do not assume the cloud rental includes a free 2 TB SSD or that any specific host can provision that size.
4. **Never recommend terminating before exports are completed and verified.** Stop vs terminate have different retention and billing effects.
5. Check live provider pricing and storage semantics before giving cost estimates or deploying resources.
6. Favor reproducible rebuilds (container image + setup scripts + datasets from sources) over paying for permanent large storage when usage is intermittent.
7. Keep checkpoints and irreplaceable artifacts in a durable independent location before ending a session.
8. Ask before changing the architecture to persistent network volumes or cross-provider object storage.
9. For performance claims, distinguish theoretical bandwidth from actual source-to-GPU speed, and benchmark disk I/O if needed.
10. If a user requests genuine concurrent shared filesystem access across Mac and GPU, re-evaluate the options rather than pretending ordinary object storage has POSIX semantics.

## 9. Explicit triggers to reconsider Scenario B or another architecture

Revisit the storage choice when any of the following are observed:

- Dataset downloads and preprocessing take so long that they substantially reduce productive GPU session time.
- The same large datasets are reused frequently across many Pod runs.
- Datasets are private, costly to transfer, or cumbersome to reconstruct.
- Persistent checkpoints/results are needed across sessions without manual export/import.
- Multiple rented GPU machines need simultaneous access to the same data.
- Session setup costs exceed persistent storage costs at the actual usage frequency.
- The user wants a true always-on cloud development workstation rather than intermittent compute.

If any triggers apply, compare: (1) a Runpod network volume; (2) provider-independent S3/object storage with data caching near the GPU; and (3) a persistent cloud VM/storage combination. Compare real storage, GPU, data transfer, and setup costs.

## 10. One-sentence summary for future agents

**The user measured ~49.8 Mbps upload / ~459 Mbps download, evaluated home-hosted sharing, cloud object/network volumes, and persistent versus disposable Runpod storage, and explicitly chose Scenario A: a disposable GPU Pod with enough attached disk to download datasets directly in the cloud, train, export outputs, and terminate to avoid ongoing idle storage charges.**
