"""Paired run-level MAE gains with fixed-food bootstrap uncertainty."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
methods = ['V', 'A', 'O', 'VA', 'VO', 'AO', 'VAO']
selection = pd.read_csv(ROOT/'test_by_seed.csv')
assert len(selection) == 21
records = []; hashes = {}
for split in ['validation', 'test']:
    for target in ['probe_mean']:
        reference = None
        for job in selection[selection.target.eq(target)].to_dict('records'):
            path = Path(job['prediction_path' if split == 'test' else 'validation_path'])
            frame = pd.read_csv(path)
            assert frame.split.eq(split).all() and np.isfinite(frame.prediction).all()
            assert not frame.duplicated(['run_id', 'view_id', 'time']).any()
            if reference is None:
                reference = frame[['run_id', 'view_id', 'food', 'time', 'target']].copy()
            pd.testing.assert_frame_equal(reference, frame[reference.columns])
            frame['ae'] = abs(frame.prediction-frame.target); frame['se'] = (frame.prediction-frame.target)**2
            groups = frame.groupby(['food', 'run_id', 'view_id']).agg(mae=('ae', 'mean'), mse=('se', 'mean'), windows=('target', 'size')).reset_index()
            groups = groups.groupby(['food', 'run_id']).agg(mae=('mae', 'mean'), mse=('mse', 'mean'),
                windows=('windows', 'sum'), views=('view_id', 'nunique')).reset_index()
            if split == 'test':
                assert abs(groups.groupby('food').mae.mean().mean()-job['mae']) < 1e-6
                assert abs(np.sqrt(groups.groupby('food').mse.mean().mean())-job['rmse']) < 1e-6
            records.append(groups.assign(split=split, target=target, method=job['method'], seed=job['seed']))
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            print(f'Paired rows checked: {split}/{target}/{job["method"]}/s{job["seed"]}', flush=True)
frame = pd.concat(records, ignore_index=True)
frame.to_csv(ROOT/'run_errors_by_seed.csv', index=False)
frame = frame.groupby(['split', 'target', 'method', 'food', 'run_id']).agg(mae=('mae', 'mean'),
    seeds=('seed', 'nunique'), views=('views', 'first'), windows=('windows', 'first')).reset_index()
assert frame.seeds.eq(3).all()
frame.to_csv(ROOT/'run_errors_seed_mean.csv', index=False)
rng = np.random.default_rng(20261027)
records = []; contrasts = []; bootstrap = {}
for split in ['validation', 'test']:
    for target in ['probe_mean']:
        groups = frame[frame.split.eq(split) & frame.target.eq(target)].pivot(index=['food', 'run_id'], columns='method', values='mae').reindex(columns=methods)
        assert not groups.isna().any().any()
        baseline = np.zeros((5000, len(methods)))
        for food, values in groups.groupby(level='food'):
            indices = rng.integers(0, len(values), size=(5000, len(values)))
            baseline += values.to_numpy()[indices].mean(1)/groups.index.get_level_values('food').nunique()
        bootstrap[split+'_'+target] = baseline
        for mode, added in [(a, b) for a in methods for b in methods if set(a) < set(b) and len(b)-len(a)==1]:
            values = (groups[mode]-groups[added]).rename('improvement').reset_index()
            values['baseline_mae'] = groups[mode].to_numpy(); values['added_mae'] = groups[added].to_numpy()
            contrasts.append(values.assign(split=split, target=target, baseline=mode, added=added))
            indices = baseline[:, methods.index(mode)]-baseline[:, methods.index(added)]
            records.append(dict(split=split, target=target, baseline=mode, added=added,
                baseline_mae=groups[mode].groupby('food').mean().mean(),
                added_mae=groups[added].groupby('food').mean().mean(),
                improvement=values.groupby('food').improvement.mean().mean(),
                lower_95=float(np.quantile(indices, .025)), upper_95=float(np.quantile(indices, .975)),
                runs=len(groups), foods=groups.index.get_level_values('food').nunique(),
                singleton_foods=int(groups.groupby(level='food').size().eq(1).sum()),
                improved_runs=int(values.improvement.gt(0).sum()), bootstrap_draws=5000,
                uncertainty='fixed selected models; food-stratified run resampling; exploratory; no multiplicity correction'))
        print(f'Run bootstrap complete: {split}/{target}, {len(groups)} runs', flush=True)
pd.concat(contrasts, ignore_index=True).to_csv(ROOT/'paired_run_differences.csv', index=False)
summary = pd.DataFrame(records)
summary.to_csv(ROOT/'paired_bootstrap_summary.csv', index=False)
np.savez_compressed(ROOT/'bootstrap_replicates.npz', methods=np.asarray(methods), **bootstrap)
(ROOT/'statistics_verification.json').write_text(json.dumps(dict(status='passed', paired_cohorts=True,
    independently_recomputed_test_models=21, paired_run_seed_mean=True, fixed_food_run_bootstrap=True,
    bootstrap_draws=5000, random_seed=20261027, prediction_hashes=hashes,
    conditional_on_trained_models=True, model_selection_using_test=False), indent=2)+'\n')
print('Paired run differences and exploratory bootstrap intervals complete.', flush=True)
