# Training and evaluation

## Install and check

The primary CPU workflow was tested with Python 3.10, NumPy 1.26.4, pandas 2.2.3 and
PyTorch 2.4.1.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/check_public_workflow.py
```

Tests cover analytical metric identities, recording/view balance, masked padding,
finite gradients, invalid submissions, split reassignment and conflicting test labels.

## Build features from downloaded observations

Obtain the pinned encoder assets described in
[data.md](data.md#encoder-assets), then run:

```bash
python tools/build_features.py --source ../CookLab_dataset --assets data/encoders --output outputs/features --device cuda
```

The builder consumes ZIPs directly and writes a portable feature bundle.
Use `--device cpu` when extracting without a GPU. Pass `--data outputs/features`
to the training command below. Use a new output directory for each build.

## Train from supplied features and labels

```bash
python train.py --data data/example --target visible --seed 0 --epochs 24 --output outputs/visible
python evaluate.py --predictions outputs/visible/test_predictions.csv --target visible --output outputs/visible-metrics
```

Use food or hidden as the target for the other primary tasks. Use a new output directory
for every run. To use a full compatible labeled feature bundle, replace data/example with
its directory. The loader still enforces the official recording assignments.
No label-generation or pretrained CookLab-head download is required.

The primary reference model consumes all three modalities. Training uses original
training-only normalization, balanced replacement sampling, cross-entropy for recognition
and confidence-weighted smooth-L1 for states. The original state offset is restored before
loss calculation and scoring. Two rates, 0.001 and 0.0003, are compared using validation
only, with patience 12. Test features are loaded after checkpoint selection.

Each run writes history.csv, candidate checkpoints and validation predictions, selected
model.pt, validation_predictions.csv, test_predictions.csv, test_metrics.json and run.json.
Test metrics use official targets and record `full` or `subset` coverage.
These generated outputs are ignored by Git. Keeping generated weights is useful for your
own inference; distributing precomputed weights with this repository is not required.

## Score newly generated predictions

The single-file evaluator requires run_id, view_id, time and prediction. It joins these
keys to the fixed official targets rather than trusting submitted labels. It rejects
unknown keys, duplicates, conflicting labels and non-test rows. A subset is explicitly
reported as such; the example is not a full-benchmark score. Food subsets must contain all
nine target classes. A single model with an unspecified seed has blank seed/SD fields.

Directory mode aggregates complete-cohort predictions named
<mode>_<target>_lr<rate>_s<seed>/test_predictions.csv, with a family/trials parent structure.
It reports metrics_by_seed.csv, summary.csv and verification.json. This mode can aggregate
your own trained runs; the repository no longer ships recorded prediction archives.

Food metrics balance recordings and views through a weighted confusion matrix; macro-F1
is computed from that matrix. States average errors within view, recording and food before
aggregating; RMSE is the square root of the resulting mean squared error. Confidence weights
are used for training, not evaluation. State labels/predictions use progress units 0–6.

## Paper recipes and other tasks

The CPU reference takes one available-data-sized balanced pass per epoch, with at least
128 draws. Original primary paper training instead used 16,384 draws and 128 optimizer
steps per round. The 27-view example and smaller schedule verify execution, not paper
score reproduction. Preserve the original task recipes for full paper experiments.

The [task index](code.md) links to task models and scoring. Prepare the complete
observation release using [the task workflow](task-workflow.md), then follow
[the full paper plan](paper-experiments.md) for checkpoint selection and aggregation.

Frozen encoder or image-generation backbones remain external dependencies when extracting
features or training those task models. They are distinct from pretrained CookLab heads,
which are not distributed. Labels should come with the dataset. Do not refit normalization
on validation/test, reassign recordings or choose settings using test metrics.

## Train the regenerated full bundle on GPU

The primary trainer supports `--device cuda --recipe paper`. The paper recipe draws
16,384 balanced training observations per round. Both learning rates are compared on
validation, with patience 12 and the requested round cap. Sampling uses the seeded CPU
generator and batches are transferred to the selected device. CUDA runs set the
deterministic cuBLAS workspace before loading data onto the device.

```bash
python train.py --data outputs/features --target visible --seed 0 --epochs 200 --device cuda --recipe paper --output outputs/visible-paper-s0
```

Use seeds 0, 1 and 2 for the three-seed primary results. The current entry point fits
the full RGB/audio/olfactory model. Other modality comparisons use their task scripts.

For all main-paper and appendix experiments, use the [full paper queue](paper-experiments.md).
It freezes the complete three-seed experiment grid and waits for idle physical GPUs 0–4.
