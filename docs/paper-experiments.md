# Complete paper experiments from the observation release

This workflow trains the main-paper and appendix experiments using inputs rebuilt
from the CookLab Dataset. It does not use the earlier short-fit
checkpoints. Prepare the inputs with [task-workflow.md](task-workflow.md) first.
Install `requirements.txt` in the same Python environment used for preparation.

## Frozen scope and budgets

| Experiment family | Full training fits |
|---|---:|
| Seven modality combinations, three primary targets | 126 |
| Ambient temperature/humidity controls | 72 |
| Eleven individual channels and eleven channel removals | 396 |
| Eleven unimodal architectures | 198 |
| RGB/audio/olfactory observation lengths, 1/3/5/10/20 seconds | 180 |
| Internal temperature, seven modality combinations | 42 |
| Two single sensor units and joint fusion | 54 |
| Olfactory autoencoder and six reconstruction methods | 114 |
| Reset/shared/surface/GT-assisted history | 24 |
| Last-init and last-residual, predicted/GT stages | 24 |
| Olfactory history and memory comparisons | 180 |
| Post-flip temperature, four input settings | 24 |
| Spatial U-Net and SD1.5 LoRA, three input settings | 36 |
| Aligned/within-recording/cross-recording olfactory retraining | 54 |
| **Total** | **1,524** |

Each learned configuration uses seeds 0, 1 and 2 and two learning rates. Native
recipes retain up to 200 training rounds or complete data passes and their original
early-stopping patience. Primary rounds contain 16,384 balanced draws in batches of
128. Image models accumulate effective batches of 32; SD1.5 uses eight fixed samples
at evaluation. Memory teachers and image-scoring probes are trained afresh.

The queue additionally runs deterministic priors/linear models, frozen olfactory
replacement, sensor/camera corruption, six input-delay gaps, stage contributions,
image/codec references, downstream image scoring and recording-bootstrap analyses.
Rate selection uses validation data; the native memory and post-flip temperature
recipes select per seed, while the other grid families use the three-seed mean.

## Create and run a queue

`--prepared` is a repository checkout containing the complete rebuilt task inputs
and encoder assets. Its `data/task_backbones/` directory contains the downloaded
public VAE, SD1.5 and LPIPS assets. The output must be new and on the same filesystem,
because immutable input arrays and encoder files are hard-linked to save space.
Source code and JSON metadata receive independent copies. The source argument
names the release root containing `manifest.json`.

```bash
python tools/paper_plan.py --prepared . --source ../CookLab_dataset --output outputs/paper/machine_readables
python tools/paper_queue.py --run outputs/paper/machine_readables
```

For a durable server job, launch the second command through the server's normal
persistent-job mechanism.
The default queue uses physical GPUs 0–4. Before starting, set
`allowed_physical_gpus` in the generated `plan.json` to your available device IDs (0–7). A card is eligible only when no compute PID
is listed, allocated memory is below 512 MiB and utilization is below 5 percent.
Lightweight fits share a card with at most three workers. Additional fits require
less than 24 GiB allocated and utilization below 90 percent; image and sequence
jobs remain exclusive. GPU processes must belong to this queue before sharing.
The allowed GPU list is read from the frozen plan each scheduling cycle; an existing job outside a newly narrowed list is allowed to finish, with its card shown under draining_gpus.
It checks every five seconds and records progress every twenty seconds. This is a
cooperative local queue: another scheduler can still launch a process after a card
was checked. It never terminates another user's process.

## Read progress and results

`machine_readables/status.json` records active jobs, waiting jobs and failures;
`queue.log` records heartbeats. Per-job output is in `logs/`. A failed job does not
count as complete, and dependent jobs remain blocked. Inspect its log and incomplete
trial before restarting; there is no automatic retry of a partly trained model.

The [analysis script](../tools/paper_analysis.py) recomputes scores from predictions
and writes `budget_review.csv`. It then calls [aggregate_results.py](../tools/aggregate_results.py)
to finish the per-seed scores in `paper_metrics_by_seed.csv` and write means,
sample standard deviations and counts to `paper_metrics_summary.csv`.
Use `alignment_paired_intervals.csv` for paired bootstrap intervals and
`image_downstream_relative.csv` for downstream image comparisons.
Per-view predictions, histories and weights remain in `checkout/tasks/`.
`analysis_complete.json` is written only after final analysis succeeds. Queue setup
and input validation do not establish that the full paper experiments have finished.

The codec check uses validation-only finite reconstructions and latent integrity.
Its reported metrics replace the historical comparison against an unavailable
private codec; that obsolete private-data gate is not reproduced. The public VAE,
generator objectives, training budgets and evaluation cohorts are retained.
