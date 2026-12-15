<h1 align="center">CookLab</h1>

<p align="center">
  <strong>Benchmarking Multimodal Perception of Evolving Physical and Chemical Processes</strong>
</p>

<p align="center">
  <a href="https://yanbhliu.github.io/">Yanbaihui Liu</a><sup>*</sup>,
  <a href="https://sites.google.com/view/jiangsexperience/home">Zhuorui Jiang</a><sup>*</sup>,
  <a href="https://boyuanchen.com/">Boyuan Chen</a>
</p>

<p align="center">
  Duke University<br>
  <sup>*</sup>Equal contribution
</p>

<p align="center">
  <a href="https://generalroboticslab.com/CookLab"><img src="figures/project-page-badge.png" width="83" height="20" alt="Project Page"></a>
  <img src="figures/video-badge.png" width="113" height="20" alt="Video coming soon">
  <a href="https://huggingface.co/datasets/GeneralRoboticsLab/CookLab_dataset"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-ffcc4d" height="20" alt="CookLab Dataset on Hugging Face"></a>
  <a href="https://arxiv.org/abs/2612.12352"><img src="https://img.shields.io/badge/arXiv-2612.12352-b31b1b.svg" height="20" alt="arXiv:2612.12352"></a>
</p>

<p align="center">
  <img src="figures/cooklab-overview.png" alt="CookLab dataset, sensing modalities and benchmark tasks" width="100%">
</p>


## Overview
CookLab is a dataset and benchmark for perceiving evolving physical and chemical processes
under partial observability. It provides synchronized visual, thermal, acoustic, olfactory,
humidity, and temperature measurements from cooking experiments across nine food categories.
This is the official benchmark repository. It contains the data-loading, training, and
evaluation code accompanying the main and supplementary experiments.

## Start here

| Goal | Instructions |
| --- | --- |
| Try the benchmark on CPU | [Setup](#setup), [training](#training) and [evaluation](#evaluation) |
| Train a primary model on all eligible recordings | [Full dataset training](#full-dataset-training) |
| Reproduce the main and supplementary experiments | [Prepare all task inputs](docs/task-workflow.md) and [run the paper experiments](docs/paper-experiments.md) |
| Implement a new baseline | [Data format and splits](docs/data.md) and [model and scoring code](docs/code.md) |

## Dataset

Download the [CookLab Dataset](https://huggingface.co/datasets/GeneralRoboticsLab/CookLab_dataset)
with the Hugging Face CLI from the repository root. You can skip this step for the
bundled CPU example.

```bash
hf download GeneralRoboticsLab/CookLab_dataset --repo-type dataset --local-dir ../CookLab_dataset
```

The download (43.82 GB) contains 290 recordings and 578 sensor views.
The feature builder reads the ZIPs directly from `../CookLab_dataset/sequences/`.
Each recording ZIP contains processed RGB
pan crops, audio, sensor readings, timestamps and available annotations.
The 160×120 float32 thermal images follow the nominal 1 Hz RGB sampling grid.
Missing observations are marked in `thermal/frames.csv`. Use the original
flip pairs for the paper's flip tasks. See the [dataset guide](docs/data.md)
for the eligible recordings, labels and timing conventions.

The repository includes a [small example](data/example/), [fixed recording
splits](data/splits/) and [official test targets](data/ground_truth/) for local
scoring. Fit models on the training split, select settings on validation and
reserve test targets for final evaluation.

## Setup

Use Python 3.10 and the same requirements file for all tasks. The bundled
example runs on CPU with precomputed features. It needs no additional downloads
after installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Training

Train the [RGB, audio and olfactory fusion model](models/fusion.py) from scratch
on the bundled example. Run commands from the repository root.

```bash
python train.py --data data/example --target visible --seed 0 --epochs 24 --output outputs/visible
```

Use `--target food` or `--target hidden`, with a new output directory, for the other primary
tasks. Checkpoints and learning rates are selected using validation data before testing.
Each run saves model weights, training history, validation/test predictions, and metrics.
Generated runs belong in ignored `outputs/`; pretrained CookLab weights are not bundled.

The example verifies the training pipeline on a subset. The selected checkpoint
is saved as `outputs/visible/model.pt`. Use a new output directory for each run.

## Evaluation

Score the predictions produced by training:

```bash
python evaluate.py --predictions outputs/visible/test_predictions.csv --target visible --output outputs/visible-metrics
```

Training and standalone evaluation both check test keys and labels against the official targets.
Test metrics report recording-balanced scores and coverage. The bundled example covers a
subset of the benchmark. See the [evaluation guide](docs/reproduction.md#score-newly-generated-predictions)
for prediction columns, aggregation, and multi-model evaluation.

## Full dataset training

For food recognition, visible state or hidden state, obtain the pinned
[DINOv2 and BEATs assets](docs/data.md#encoder-assets) under `data/encoders/`.
The following example builds features from the sequence ZIPs, trains one
visible-state model with the paper recipe and scores the resulting predictions.

```bash
python tools/build_features.py --source ../CookLab_dataset --assets data/encoders --output outputs/primary-features --device cuda
python train.py --data outputs/primary-features --target visible --seed 0 --epochs 200 --device cuda --recipe paper --output outputs/visible-paper-s0
python evaluate.py --predictions outputs/visible-paper-s0/test_predictions.csv --target visible --output outputs/visible-paper-s0-metrics
```

For the complete benchmark, start with the [all-task workflow](docs/task-workflow.md).
It uses `--complete` to extract the additional windows required by other tasks.
The [full experiment plan](docs/paper-experiments.md) runs task-specific training,
validation selection, ablations and scoring across seeds 0, 1 and 2.

### What is included

| Resource | Location |
| --- | --- |
| Primary model and trainer | [models/fusion.py](models/fusion.py) and [train.py](train.py) |
| Task-specific models, training and evaluation | [Task index](docs/code.md#paper-task-implementations) and [tasks/](tasks/) |
| Feature extraction and input preparation | [build_features.py](tools/build_features.py) and [prepare_task_inputs.py](tools/prepare_task_inputs.py) |
| External pretrained backbones | [Obtain separately](docs/task-workflow.md#install-and-obtain-encoder-assets) |
| CookLab checkpoints, predictions and training histories | Generated locally during training |

## Repository structure

```text
dataset.py          Labeled feature loading and fixed-split checks
models/             Shared primary fusion model
train.py            Primary CPU/GPU training and validation-based selection
evaluation.py       Primary metrics and batched inference
evaluate.py         Test prediction validation and scoring
tasks/              Main and supplementary task implementations
data/               Real-feature example, split lists and test targets
tools/              Feature extraction, task preparation and paper experiments
tests/              Evaluation, data and queue checks
docs/               Dataset, code and execution guides
figures/            CookLab overview
```

## Citation

If you find CookLab useful in your research, please cite the [paper on arXiv](https://arxiv.org/abs/2612.12352).

```bibtex
@misc{liu2026cooklab,
  title         = {{CookLab}: Benchmarking Multimodal Perception of Evolving Physical and Chemical Processes},
  author        = {Yanbaihui Liu and Zhuorui Jiang and Boyuan Chen},
  year          = {2026},
  eprint        = {2612.12352},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.12352}
}
```

## License

The CookLab code is licensed under the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE) for attribution. Dataset terms and external model licenses are separate.

## Acknowledgement

This work was supported in part by DARPA TIAMAT program under award HR00112490419,
ARO under award W911NF2410405, ARL STRONG program under awards W911NF2320182,
W911NF2220113, and W911NF242021, and the Engineering Research Centers Program of the
National Science Foundation under NSF Cooperative Agreement No. EEC-2133504.
