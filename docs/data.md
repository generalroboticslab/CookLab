# Data

The repository includes a small example with precomputed features, official recording
splits and test targets for the three primary tasks. Follow the [download instructions](../README.md#dataset)
to get the processed observation sequences and formation metadata from Hugging Face.

## Official recording splits

All views, windows and flip events of a recording remain in one split. The split files
contain `run_id`, `food` and `split`; assignments come from the final expanded protocols.

| Task | Training | Validation | Test | Manifest |
| --- | ---: | ---: | ---: | --- |
| Food recognition | 200 | 41 | 49 | [food.csv](../data/splits/food.csv) |
| Visible state | 198 | 41 | 49 | [visible.csv](../data/splits/visible.csv) |
| Hidden state | 88 | 18 | 23 | [hidden.csv](../data/splits/hidden.csv) |

Train models on the training split, select settings on the validation split and
reserve test targets for final evaluation. The feature reader checks these
assignments and rejects moved or overlapping recordings.
Normalization uses the original training-set statistics. Validation and test data do not
fit normalization or select feature scales.

## Bundled real example

[data/example/](../data/example/) contains 27 views: one recording per food in each split,
with 12 evenly spaced cached observations per view. It is selected deterministically
from real frozen features, not synthetic data. There are 324 stored observations before
per-task validity filtering. Hidden-state supervision exists only for eligible surfaces.

The example is for checking a workflow, not for reproducing the full benchmark score.
Its training/validation/test support is 108/108/108 food windows, 97/100/103 visible
windows, and 55/56/45 hidden windows. The hidden example covers 5/5/4 recordings.
These subsets retain their original official assignments.

[manifest.json](../data/example/manifest.json) records view identity, split, feature-file
hashes, source cache hashes and selected source rows. The normalization file includes
the published training-only statistics for each target. It is not fitted on the small
example's validation or test data.

## Portable feature format

A feature bundle consists of `manifest.json`, `normalization.json`, and one NPZ per view.
The manifest lists the nine class names, a normalization checksum, and records containing
`path`, `run_id`, `view_id`, `food`, `split` and `sha256`. Paths are relative to the bundle.
Use the bundled manifest as the schema example; the reader requires schema version 1.

| NPZ key | Contents per observation |
| --- | --- |
| `time` | Exact observation endpoint in seconds, matching the official test key |
| `rgb` | Three frozen 384-dimensional DINOv2 frame features |
| `audio` | One frozen 768-dimensional BEATs feature |
| `voc` | Up to 16 corrected samples from eleven olfactory channels; padded to 16 |
| `length` | Number of valid olfactory samples, between 1 and 16 |
| `food` | Integer category index, from 0 to 8 |
| `visible`, `hidden` | Progress from 0 to 6; missing supervision is NaN |
| `visible_confidence`, `hidden_confidence` | Training confidence in the valid surface label |

Olfactory values are startup-baseline-corrected before training-statistic normalization.
The reader applies RGB/audio/olfactory normalization and zeroes padded olfactory slots.
Class indices follow this exact order: bread, egg, egg_mix, mushroom, olive_oil,
red_onion, steak, tomato, white_onion. `egg_mix` denotes mixed egg.

The reader returns tensors, recording metadata, balanced sampling weights and the
training-derived state offset. The model receives only RGB, audio, olfactory values
and valid lengths; food identity and timestamps are not sensor-model inputs.

## Prediction and target contract

[evaluate.py](../evaluate.py) requires `run_id`, `view_id`, `time` and `prediction`.
Use one row per observation. Do not round or rebase the distributed time keys.
Food predictions are class indices; state predictions use the original 0–6 progress units.
Optional `p0` through `p8` columns must be valid probabilities consistent with the predicted
class. Food scoring requires all nine target classes, including subset mode.
If supplied, `food` and `target` must agree with official targets.

Training and standalone evaluation both join test observations to
[data/ground_truth/](../data/ground_truth/) for scoring. They reject unknown keys, duplicate
observations and conflicting labels. Both can score a subset and report that coverage.
A single unlabelled seed has a blank seed/standard-deviation field; no seed or SD is invented.
Directory evaluation requires complete official cohorts for every locked trial.

## Full dataset inputs

The dataset distribution should include annotations, exact sample identities and recording
assignments. If it supplies the frozen feature format above, the primary trainer can load
it directly using --data. Keep feature checksums and the original training-only normalization
consistent with that distribution. No annotation-generation step is required.

If raw recordings are distributed instead, sample alignment and feature extraction are
necessary before training. Relevant preparation/encoding code is retained beside each task.
DINOv2, BEATs and image-generation backbones are external pretrained dependencies, distinct
from CookLab heads trained by this repository. They are not bundled here.

Other paper tasks use their own labels and protocol/cache formats, as read by the task
source. The CookLab Dataset includes supplementary observations and
annotations, with portable task membership under `protocols/tasks.json` and
`protocols/pairs.json`. Model inputs are rebuilt locally. The small example is not a replacement for the full dataset or all task labels.

## Build the primary feature bundle

`tools/build_features.py` reads the released sequence ZIPs and their formation metadata.
Point `--source` to the dataset root (`../CookLab_dataset`). It reads one sequence
at a time per view. The data package must contain `protocols/formation.json`,
`protocols/formation/<view_id>.csv`, and all referenced `sequences/<run_id>.zip` files.
The package's formation metadata was added alongside the sequence ZIPs. Include it
when uploading or downloading this release.

Each formation CSV gives the selected upstream window index, the original official
time key, food ID, both state targets and confidences, and start/stop indices into
the valid sensor rows. The formation JSON stores valid source-row indices and the
fixed eleven-channel baseline per view. These are frozen data preparation annotations.
They preserve historical time conversions and the ISO-clock correction used for the
six later steak recordings. The builder verifies the reconstructed float32 VOC bytes
against the recorded reference hash. Missing state targets remain NaN.

The builder resizes each 64×64 PNG to 224×224 with Pillow bicubic interpolation and
uses ImageNet normalization before DINOv2. It resamples each original 144,000-sample
audio window from 48 kHz to 16 kHz, applies BEATs and averages its token features.
The output uses the portable schema above. Normalization parameters come from
the original training-only statistics supplied with this code.

### Encoder assets

Obtain these local files before running the builder:

| Path under `--assets` | Source |
| --- | --- |
| `dinov2/` | facebookresearch/dinov2 at commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8` |
| `dinov2_vits14_pretrain.pth` | DINOv2 ViT-S/14 pretrained weights |
| `beats/BEATs.py`, `beats/backbone.py`, `beats/modules.py` | microsoft/unilm, BEATs source at commit `31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd` |
| `beats/model.pt` | BEATs iter3+ AS2M encoder weights |

`tools/encoders.json` records download URLs, source revisions and SHA-256 hashes.
The loader verifies source files and weights before loading them. Install
`requirements.txt` in addition to any dependencies required by those pinned
encoder sources. External assets stay in ignored `data/encoders/`.

### Coverage

The complete observation cohort contains 290 recordings and 578 views. RGB inputs
are the decoded benchmark pan crops. Their frame times are nominal sampling times.
The primary feature builder uses RGB, audio and VOC. Other experiments use additional observations.
Feature values may differ slightly across CPU/GPU kernels and software builds.
Compare feature arrays numerically; compare sample keys, splits, labels, VOC and
valid lengths exactly.

## Complete observation-only release

The CookLab Dataset includes selected native flip RGB frames, binary region annotations,
float32 thermal TIFFs and measured meat-probe topics inside the same sequence ZIPs.
The package contains neither learned per-observation features nor tensor datasets.

| Location | Role |
| --- | --- |
| `hub_*/thermal/frames.csv`, `hub_*/thermal/data/` | Thermal alignment and Celsius TIFFs |
| `thermal_coverage.csv` | Source counts, aligned counts, gaps and ages by view |
| `hub_*/sensors/clock.csv` | Published row-to-benchmark clock alignment |
| `hub_*/formation.csv` | All native observation window keys and measured-row bounds |
| `annotations/history_*.csv` | Visibility, progress supervision, event boundaries and observed-stage annotations |
| `annotations/duration_*.csv`, `annotations/delay_*.csv` | Final task-specific supervision and endpoint eligibility |
| `annotations/probes.csv` | Measured meat-probe values and original bag log timestamps |
| `hub_*/pair_rgb/`, `hub_*/pairs/` | Native flip frames, waveform clips, sensor readings, thermal measurements and masks |
| `protocols/tasks.json`, `protocols/pairs.json` | Task membership, fixed calibration/statistics, source indices and region provenance |

Use `build_features.py --complete` and the [task workflow](task-workflow.md) to
regenerate every task's inputs locally. Timestamp origins are explicit; some auxiliary
clock vectors have been rebased compared with older task caches. Actual selected sensor
rows, sample keys and labels are preserved. The final duration/delay protocols include
the seven later-added held-out recordings, and hidden-state schema flags follow supplied
supervision rather than inherited food-only metadata.

### Thermal observations

Thermal observations follow the nominal 1 Hz RGB sampling grid. Join each view's
`rgb/frames.csv` and `thermal/frames.csv` by `index`. The nominal RGB time is a
sampling target in seconds from `sequence.json`'s `bag_origin_ns`.
It does not specify the camera exposure time. Each target uses the last thermal
message logged at or before that time, within 0.5 seconds. This release cutoff
limits stale observations. It does not measure hardware synchronization accuracy.

For `status=ok`, `file` is relative to the view directory. Read the 160×120 TIFF
as float32 Celsius. `bag_timestamp_ns` is the integer log time in nanoseconds,
`bag_seconds` is relative to the bag origin and `age_seconds` is the elapsed
time from that message to the target. Missing rows retain only their index,
target and `status=missing`. No frame is synthesized. The thermal image and
64×64 pan crop have different fields of view. Time alignment does not imply
pixel correspondence. Keep the fixed `pairs/` observations for paper scores.
Use the ZIP directory for current file counts.
