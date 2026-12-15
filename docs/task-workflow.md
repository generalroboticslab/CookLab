# Rebuild every task from the sequence release

Use the [CookLab Dataset](../README.md#dataset). It supplies images,
waveforms, sensor measurements, annotations and fixed benchmark protocols.
All model inputs are generated locally. A downloaded `task_inputs/` folder is unnecessary.
The small example in the code checkout remains available for a quick CPU run.

## Install and obtain encoder assets

Use Python 3.10 and CUDA. Install the complete task dependencies in a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Put the pinned DINOv2 and BEATs sources and weights described in
[data.md](data.md#encoder-assets) under `data/encoders/`. For the eleven-architecture
comparison, also obtain the following external assets:

| Local directory | Pinned source |
| --- | --- |
| `data/encoders/clip_ast/CLIP/` | OpenAI CLIP, revision `4f08211f1e41f7a877b2164d9d2bac685fb2385b` |
| `data/encoders/clip_ast/clip.pt` | OpenAI ViT-B/32 weights |
| `data/encoders/clip_ast/ast/` | MIT AST, revision `f826b80d28226b62986cc218e5cec390b1096902` |
| `data/encoders/dinov3/hf/` | Facebook DINOv3 ViT-S/16, revision `114c1379950215c8b35dfcd4e90a5c251dde0d32` |

`tools/encoders.json` and `tools/architecture_encoders.json` give the source revisions,
weight URLs and required SHA-256 checksums. Obtain upstream model access as required
by their repositories. These external pretrained encoders are separate from CookLab
heads. The preparation code verifies local asset hashes before inference.

## Build all task inputs

Keep the downloaded sequence package outside the checkout. The dataset root contains `sequences/` and `protocols/`. Keep the complete package,
including its pair observations, probe measurements and supplementary annotations.

```bash
python tools/download_task_assets.py --output data/task_backbones
python tools/build_features.py --source ../CookLab_dataset --assets data/encoders --output outputs/features --device cuda --complete
python tools/prepare_task_inputs.py --source ../CookLab_dataset --primary outputs/features --assets data/task_backbones
```

Run preparation in a fresh checkout. It creates `data/derived/` and native task inputs
beside the task code. Generated NPZ features and PT tensor containers are local outputs.
The source package is read-only. The downloader obtains pinned VAE, Stable Diffusion
and AlexNet weights and records their checksums.

`--complete` extracts both the primary cohort and every native observation window.
Preparation builds environment controls, longer histories, delayed inputs, probe targets,
olfactory targets, paired-camera inputs, alternative encoder features, pixel corruption
features, image tensors, VAE latents and thermal surface-temperature targets. It re-encodes
all five declared audio durations, including twenty-second windows.

The preparation runner uses the visible GPUs concurrently and prints progress.
Use `CUDA_VISIBLE_DEVICES` to select available GPUs. Full encoder reconstruction can
be substantially longer than short model training. Logs and preparation exit codes
are stored under `data/derived/`.

## Verify the rebuild and run experiments

After extracting features with `--complete`, check the recording layout, window
selection, labels and flip pairs against the rebuilt features.

```bash
python tests/check_sequence_rebuild.py --source ../CookLab_dataset --primary outputs/features
```

For one primary model, follow the [training and scoring guide](reproduction.md).
For all tasks, use the [paper experiment plan](paper-experiments.md). It trains
a fresh memory teacher for each seed and builds the corresponding anchors locally.

## Data fidelity

The release preserves fixed sample identities, splits, labels, confidences and sensor
calibration. It supplies task-specific eligibility and annotation tables so benchmark
selection can be reproduced. Frozen training-only normalization is part of the protocol.
Do not fit normalization on held-out data or select hyperparameters using test metrics.

Encoder outputs can differ numerically across PyTorch/CUDA builds. The complete
RGB rebuild passed absolute/relative tolerance 0.0001 for all 578 views. BEATs audio
had maximum absolute difference 0.00223 and RMS difference 0.0000863 from the historical
features. Do not claim bitwise equivalence.
The dataset release is staged locally until a public hosting URL is provided.
