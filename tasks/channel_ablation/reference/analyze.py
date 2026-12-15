"""Paired run-bootstrap channel importance, including food classification."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
assert json.loads((ROOT/'verification.json').read_text())['status']=='passed'
reference = json.loads((ROOT/'all_channel_reference.json').read_text())
SOURCE = Path(reference['source'])
assert hashlib.sha256((SOURCE/'verification.json').read_bytes()).hexdigest()==reference['source_verification_sha256']
jobs = [(ROOT,j) for j in json.loads((ROOT/'selection_lock.json').read_text())['jobs']]
jobs += [(SOURCE,j) for j in reference['jobs']]
metrics, units, cohorts, hashes = [], {}, {}, {}
for folder,job in jobs:
    trial = folder/'trials'/job['name']
    path = trial/'test_predictions.csv'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==json.loads((trial/'test_verified.json').read_text())['prediction_sha256']
    assert hashlib.sha256((trial/'model.pt').read_bytes()).hexdigest()==job['checkpoint_sha256']
    hashes[str(path)] = digest
    frame = pd.read_csv(path)
    meta = json.loads((trial/'test.json').read_text())
    mode,target,seed = job['mode'],job['target'],job['seed']
    cohort = frame[['food','run_id','view_id','time','target']].sort_values(['run_id','view_id','time']).reset_index(drop=True)
    if target in cohorts:
        pd.testing.assert_frame_equal(cohort,cohorts[target],check_dtype=False,atol=1e-6,rtol=1e-6)
    else:
        cohorts[target] = cohort
    if target == 'food':
        run_ids = sorted(frame.run_id.unique())
        confusion = np.zeros((len(run_ids),9,9))
        views = frame.groupby('view_id').size()
        hubs = frame.groupby('run_id').view_id.nunique()
        weight = 1/frame.view_id.map(views)/frame.run_id.map(hubs)
        np.add.at(confusion,([run_ids.index(r) for r in frame.run_id],frame.target.to_numpy(int),frame.prediction.to_numpy(int)),weight.to_numpy())
        total = confusion.mean(axis=0)
        f1 = (2*np.diag(total)/(total.sum(0)+total.sum(1))).mean()
        accuracy = np.trace(total)
        assert abs(f1-meta['macro_f1'])<1e-6 and abs(accuracy-meta['accuracy'])<1e-6
        units[(mode,target,seed)] = confusion
    else:
        frame['ae'] = abs(frame.prediction-frame.target)
        per_run = frame.groupby(['run_id','food','view_id']).ae.mean().groupby(['run_id','food']).mean()
        assert abs(per_run.groupby('food').mean().mean()-meta['mae'])<1e-6
        units[(mode,target,seed)] = per_run.sort_index().to_numpy()
    for metric in (['accuracy','macro_f1'] if target=='food' else ['mae','rmse']):
        metrics.append(dict(mode=mode,target=target,seed=seed,metric=metric,value=meta[metric]*(100 if target=='food' else 1)))
    print('Loaded verified predictions '+job['name'],flush=True)
frame = pd.DataFrame(metrics)
frame.to_csv(ROOT/'channel_metrics_by_seed.csv',index=False)
summary = frame.groupby(['mode','target','metric']).value.agg(['mean','std','count'])
assert summary['count'].eq(3).all()
summary.to_csv(ROOT/'channel_summary.csv')
contrasts = []
for target,cohort in cohorts.items():
    runs = cohort[['run_id','food']].drop_duplicates().sort_values('run_id').reset_index(drop=True)
    rng = np.random.default_rng(20261031)
    counts = np.zeros((5000,len(runs)))
    weights = np.zeros(len(runs))
    for food,group in runs.groupby('food'):
        indices = group.index.to_numpy()
        samples = rng.choice(indices,size=(5000,len(indices)),replace=True)
        np.add.at(counts,(np.repeat(np.arange(5000),len(indices)),samples.ravel()),1)
        weights[indices] = 1/len(indices)/runs.food.nunique() if target!='food' else 1/len(runs)
    counts *= weights[None,:]
    distributions = {}
    for mode in ['O']+[f'LOCO{i:02d}' for i in range(1,12)]+[f'ONLY{i:02d}' for i in range(1,12)]:
        values = np.stack([units[(mode,target,seed)] for seed in [0,1,2]])
        if target=='food':
            matrices = np.einsum('br,srij->bsij',counts,values,optimize=True)
            denominators = matrices.sum(axis=2)+matrices.sum(axis=3)
            scores = np.divide(2*np.diagonal(matrices,axis1=2,axis2=3),denominators,out=np.zeros_like(denominators),where=denominators>0)
            distributions[mode] = scores.mean(axis=(1,2))*100
        else:
            distributions[mode] = counts@values.mean(axis=0)
        if mode=='O':
            continue
        metric = 'macro_f1' if target=='food' else 'mae'
        baseline = summary.loc[('O',target,metric),'mean']
        score = summary.loc[(mode,target,metric),'mean']
        difference = distributions['O']-distributions[mode] if target=='food' else distributions[mode]-distributions['O']
        mean = baseline-score if target=='food' else score-baseline
        low,high = np.quantile(difference,[.025,.975])
        contrasts.append(dict(mode=mode,target=target,metric=metric,removal_or_restriction_cost=mean,lower95=low,upper95=high,
                              runs=len(runs),singleton_foods=int(runs.groupby('food').size().eq(1).sum()),unit='percentage_points' if target=='food' else 'stage_units_0to6'))
        print(f'Bootstrap {target}/{mode}: cost={mean:.4f} [{low:.4f},{high:.4f}]',flush=True)
pd.DataFrame(contrasts).to_csv(ROOT/'paired_channel_costs.csv',index=False)
(ROOT/'analysis_source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
