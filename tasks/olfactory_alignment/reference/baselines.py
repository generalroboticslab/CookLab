"""Train-only priors, bag-time controls and frozen-feature linear baselines."""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.preprocessing import SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent
TRAINED = ROOT.parents[2] / 'tasks/perception/reference'
spec = importlib.util.spec_from_file_location('primary_simple', TRAINED / 'network.py')
network = importlib.util.module_from_spec(spec)
spec.loader.exec_module(network)
network.ROOT = ROOT
torch.set_num_threads(2)
(ROOT / 'baseline_predictions').mkdir(exist_ok=True)
summary = []
selection = []
started = time.time()
print('Started CPU priors and simple predictors; training/validation/test split fixed.', flush=True)

for target in ['food', 'visible', 'hidden']:
    task = 'food' if target == 'food' else 'state'
    data = {split: network.load_data(task, split, target, 'cpu') for split in ['train', 'validation', 'test']}
    assert data['test']['frame'].run_id.nunique() == (23 if target == 'hidden' else 49)
    weights = data['train']['weights'].numpy()
    weights = weights / weights.mean()
    labels = data['train']['target'].numpy()
    food_names = sorted(data['train']['frame'].food.unique())
    spline = SplineTransformer(n_knots=5, degree=2, include_bias=False)
    spline.fit(data['train']['frame'][['time']].to_numpy())
    features = {}
    for split, values in data.items():
        frame = values['frame']
        gas = values['voc'].numpy()
        length = values['length'].numpy()
        valid = np.arange(gas.shape[1])[None, :] < length[:, None]
        mean = (gas * valid[:, :, None]).sum(1) / length[:, None]
        variance = (gas ** 2 * valid[:, :, None]).sum(1) / length[:, None] - mean ** 2
        time_features = spline.transform(frame[['time']].to_numpy())
        food = (frame.food.to_numpy()[:, None] == np.asarray(food_names)[None, :]).astype(float)
        assert food.sum(1).min() == 1
        features[split] = dict(V=values['rgb'].numpy().mean(1), A=values['audio'].numpy(),
            O=np.concatenate([mean, np.sqrt(np.maximum(variance, 0))], 1),
            time=time_features, food_time=np.concatenate([food, (food[:, :, None] * time_features[:, None, :]).reshape(len(food), -1)], 1))
    models = ['majority'] if task == 'food' else ['median', 'mean', 'food_median', 'food_mean']
    models += ['time'] + ([] if task == 'food' else ['food_time'])
    models += ['linear_' + mode for mode in ['V', 'A', 'O', 'VA', 'VO', 'AO', 'VAO']]
    for name in models:
        output = {}
        if name in ['majority', 'median', 'mean', 'food_median', 'food_mean']:
            if name == 'majority':
                counts = data['train']['frame'].groupby('run_id').first().target.value_counts()
                prior = np.asarray([counts.get(index, 0) for index in range(9)], dtype=float)
                output = {split: np.full(len(values['frame']), prior.argmax(), dtype=int) for split, values in data.items()}
            elif name in ['median', 'mean']:
                order = np.argsort(labels)
                prior = float(np.average(labels, weights=weights)) if name == 'mean' else float(labels[order][np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)])
                output = {split: np.full(len(values['frame']), prior) for split, values in data.items()}
            else:
                prior = {}
                for food in food_names:
                    mask = data['train']['frame'].food.eq(food).to_numpy()
                    values = labels[mask]
                    importance = weights[mask]
                    order = np.argsort(values)
                    prior[food] = float(np.average(values, weights=importance)) if name == 'food_mean' else float(values[order][np.searchsorted(np.cumsum(importance[order]), importance.sum() / 2)])
                output = {split: values['frame'].food.map(prior).to_numpy() for split, values in data.items()}
            (ROOT / 'baseline_predictions' / f'{target}_{name}_prior.json').write_text(json.dumps(prior.tolist() if isinstance(prior, np.ndarray) else prior, indent=2))
        else:
            inputs = {split: np.concatenate([values[key] for key in name.removeprefix('linear_')], 1) if name.startswith('linear_') else values[name] for split, values in features.items()}
            inputs = {split: values.astype(np.float64) for split, values in inputs.items()}
            scaler = StandardScaler().fit(inputs['train'], sample_weight=weights)
            inputs = {split: scaler.transform(values) for split, values in inputs.items()}
            best = float('inf')
            for alpha in [0.01, 0.1, 1, 10, 100]:
                if task == 'food':
                    estimator = LogisticRegression(C=1 / alpha, max_iter=1000, solver='lbfgs', tol=1e-6) if name == 'time' else RidgeClassifier(alpha=alpha, solver='cholesky')
                else:
                    estimator = Ridge(alpha=alpha, solver='cholesky')
                estimator.fit(inputs['train'], labels, sample_weight=weights)
                validation = data['validation']['frame'].copy()
                validation['prediction'] = estimator.predict(inputs['validation'])
                if task == 'food':
                    importance = 1 / validation.view_id.map(validation.groupby('view_id').size()) / validation.run_id.map(validation.groupby('run_id').view_id.nunique())
                    matrix = np.zeros((9, 9))
                    np.add.at(matrix, (validation.target.to_numpy(int), validation.prediction.to_numpy(int)), importance / importance.sum())
                    score = -np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1)))
                else:
                    validation['ae'] = abs(validation.prediction - validation.target)
                    score = validation.groupby(['food', 'run_id', 'view_id']).ae.mean().groupby(['food', 'run_id']).mean().groupby('food').mean().mean()
                selection.append(dict(target=target, model=name, alpha=alpha, validation_score=float(score)))
                if score < best:
                    best = score
                    selected = estimator
                    selected_alpha = alpha
                print(f'{target}/{name} alpha={alpha} validation={score:.6f}', flush=True)
            output = {split: selected.predict(values) for split, values in inputs.items() if split != 'train'}
            np.savez_compressed(ROOT / 'baseline_predictions' / f'{target}_{name}_coefficients.npz', coefficient=selected.coef_, intercept=selected.intercept_, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, alpha=selected_alpha, spline_knots=spline.bsplines_[0].t)
        for split in ['validation', 'test']:
            frame = data[split]['frame'].copy()
            frame['prediction'] = output[split]
            assert np.isfinite(frame.prediction).all()
            if task == 'food':
                importance = 1 / frame.view_id.map(frame.groupby('view_id').size()) / frame.run_id.map(frame.groupby('run_id').view_id.nunique())
                matrix = np.zeros((9, 9))
                np.add.at(matrix, (frame.target.to_numpy(int), frame.prediction.to_numpy(int)), importance / importance.sum())
                metrics = dict(accuracy=float(matrix.trace()), macro_f1=float(np.mean(2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1)))))
            else:
                frame['ae'] = abs(frame.prediction - frame.target)
                frame['se'] = (frame.prediction - frame.target) ** 2
                means = frame.groupby(['food', 'run_id', 'view_id'])[['ae', 'se']].mean().groupby(['food', 'run_id']).mean().groupby('food').mean().mean()
                metrics = dict(mae=float(means.ae), rmse=float(np.sqrt(means.se)))
            frame.to_csv(ROOT / 'baseline_predictions' / f'{target}_{name}_{split}.csv', index=False)
            summary.append(dict(target=target, model=name, split=split, runs=frame.run_id.nunique(), windows=len(frame), privileged_food=name.startswith('food_'), **metrics))
            pd.DataFrame(summary).to_csv(ROOT / 'baseline_metrics.csv', index=False)
            print(f'{target}/{name}/{split}: {metrics}', flush=True)
        pd.DataFrame(selection).to_csv(ROOT / 'baseline_selection.csv', index=False)
        (ROOT / 'baseline_status.json').write_text(json.dumps(dict(status='running', target=target, model=name, completed_rows=len(summary), elapsed_seconds=time.time()-started), indent=2))
    del data, features
(ROOT / 'baseline_status.json').write_text(json.dumps(dict(status='complete', completed_rows=len(summary), elapsed_seconds=time.time()-started), indent=2))
print('CPU baseline comparisons complete; no test-based selection.', flush=True)
