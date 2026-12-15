# Code

## Primary workflow

| File | Role |
| --- | --- |
| [tools/build_features.py](../tools/build_features.py) | Build primary features from observation ZIPs and locked formation metadata |
| [dataset.py](../dataset.py) | Load labeled features; check hashes, shapes and recording splits |
| [models/fusion.py](../models/fusion.py) | Shared RGB/audio/olfactory fusion model |
| [train.py](../train.py) | Train from scratch, select on validation, then predict test samples |
| [evaluation.py](../evaluation.py) | Primary metrics and batched inference |
| [evaluate.py](../evaluate.py) | Validate and score test predictions using supplied official targets |
| [tests/check_public_workflow.py](../tests/check_public_workflow.py) | Analytical metrics, padding, gradients and invalid-input checks |

Install [requirements.txt](../requirements.txt), then follow [reproduction.md](reproduction.md).
No trained CookLab checkpoint or saved paper prediction is needed to run the example.

## Paper task implementations

[Preparation](../tools/prepare_task_inputs.py) builds model inputs from the sequence
release. The [paper worker](../tools/paper_worker.py) runs native training jobs,
selects checkpoints on validation data and dispatches evaluation. The
[analysis script](../tools/paper_analysis.py) recomputes scores and calls
[aggregate_results.py](../tools/aggregate_results.py) for summaries and bootstrap intervals.

| Experiment | Source |
| --- | --- |
| Perception and environmental controls | [Reference](../tasks/perception/reference/) · [Environment](../tasks/perception/environmental_controls/) |
| Priors and olfactory alignment | [Alignment](../tasks/olfactory_alignment/reference/) |
| Stage contributions | [Analysis](../tasks/stage_contributions/analysis/) |
| Memory across flips | [History](../tasks/surface_memory/history/) · [Recent](../tasks/surface_memory/recent/) · [Residual](../tasks/surface_memory/residual/) |
| Olfactory history | [History models](../tasks/olfactory_memory/window/) |
| Unimodal architecture comparison | [Models and training](../tasks/unimodal_comparison/reference/) |
| Olfactory channel removal | [Ablations](../tasks/channel_ablation/reference/) |
| Olfactory reconstruction | [Reconstruction](../tasks/olfactory_reconstruction/reference/) |
| Internal temperature | [Estimation](../tasks/internal_temperature/reference/) |
| Post-flip temperature | [Estimation](../tasks/post_flip_temperature/reference/) |
| Unseen-surface RGB | [Task variants](../tasks/unseen_surface/) |
| Observation duration and delay | [Temporal context](../tasks/temporal_context/) |
| Sensor robustness | [Robustness](../tasks/sensor_robustness/reference/) |

## Data and dependencies

Use [the observation workflow](task-workflow.md) to rebuild all inputs and
[the full experiment plan](paper-experiments.md) for paper budgets and ablations.
Install `requirements.txt` once for all workflows. The CPU example uses NumPy, pandas and PyTorch.

| Workflow | Packages or external inputs |
| --- | --- |
| Priors and linear baselines | scikit-learn |
| Frozen encoders | DINOv2, BEATs, Transformers, torchaudio and encoder assets |
| Image reconstruction | Diffusers, Transformers, PEFT, Accelerate and backbone assets |
| Image/temperature processing | LPIPS, SciPy and Pillow |

Encoder scripts use data/encoders/ for external backbone assets. Backbone revisions and
provenance files must match the feature extraction recipe. CookLab-trained heads are
created by training. No automated paper PDF, LaTeX table or manuscript-figure generation
is part of this release. Scientific reconstruction predictions remain task outputs.
