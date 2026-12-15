"""Matched stage-specific gains from verified stage-change test predictions."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parents[2]/'tasks/perception/reference'
assert json.loads((SOURCE/'verification.json').read_text())['status']=='passed'
lock=json.loads((SOURCE/'selection_lock.json').read_text())
records,hashes,cohorts=[],{},{}
for job in lock['jobs']:
    if job['target']=='food' or job['mode'] not in ['VO','AO','VA','VAO']:continue
    trial=SOURCE/'trials'/job['name']
    path=trial/'test_predictions.csv'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==json.loads((trial/'test_verified.json').read_text())['prediction_sha256']
    assert hashlib.sha256((trial/'model.pt').read_bytes()).hexdigest()==job['checkpoint_sha256']
    hashes[str(path)]=digest
    frame=pd.read_csv(path)
    keys=frame[['food','run_id','view_id','time','target']].sort_values(['run_id','view_id','time']).reset_index(drop=True)
    if job['target'] in cohorts:pd.testing.assert_frame_equal(keys,cohorts[job['target']])
    else:cohorts[job['target']]=keys
    assert frame.target.between(0,6).all()
    frame['stage']=pd.cut(frame.target,[0,2,4,np.nextafter(6.,np.inf)],labels=['early','middle','late'],right=False)
    assert frame.stage.notna().all()
    frame['error']=abs(frame.prediction-frame.target)
    view=frame.groupby(['stage','food','run_id','view_id'],observed=True).error.mean()
    run=view.groupby(['stage','food','run_id'],observed=True).mean().reset_index()
    records.append(run.assign(target=job['target'],mode=job['mode'],seed=job['seed']))
    print('Verified '+job['name'],flush=True)
data=pd.concat(records,ignore_index=True)
expected_seeds={job['seed'] for job in lock['jobs']}
assert len(hashes)==8*len(expected_seeds)
assert data.groupby(['target','mode','stage','food','run_id'],observed=True).seed.nunique().eq(len(expected_seeds)).all()
data.to_csv(ROOT/'run_errors_by_seed.csv',index=False)
paired=data.groupby(['target','stage','food','run_id','mode'],observed=True).error.mean().unstack('mode').reset_index()
assert paired[['VA','VO','AO','VAO']].notna().all().all()
for contribution,baseline in [('Audio','VO'),('Vision','AO'),('Gas','VA')]:paired[contribution]=paired[baseline]-paired.VAO
paired.to_csv(ROOT/'paired_run_gains.csv',index=False)
rng=np.random.default_rng(20261031)
rows=[]
for (target,stage),group in paired.groupby(['target','stage'],observed=True):
    draws=[]
    for food,g in group.groupby('food'):
        values=g[['Audio','Vision','Gas']].to_numpy()
        draws.append(values[rng.integers(0,len(values),size=(5000,len(values)))].mean(1))
    bounds=np.quantile(np.mean(draws,axis=0),[.025,.975],axis=0)
    counts=group.groupby('food').run_id.nunique()
    for i,(contribution,baseline) in enumerate([('Audio','VO'),('Vision','AO'),('Gas','VA')]):
        rows.append(dict(target=target,stage=stage,contribution=contribution,gain=group.groupby('food')[contribution].mean().mean(),lower95=bounds[0,i],upper95=bounds[1,i],baseline_mae=group.groupby('food')[baseline].mean().mean(),full_mae=group.groupby('food').VAO.mean().mean(),runs=group.run_id.nunique(),foods=len(counts),singleton_foods=int(counts.eq(1).sum())))
summary=pd.DataFrame(rows)
np.testing.assert_allclose(summary.gain,summary.baseline_mae-summary.full_mae,atol=1e-12)
summary.to_csv(ROOT/'stage_gains.csv',index=False)
(ROOT/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
(ROOT/'verification.json').write_text(json.dumps(dict(status='passed',models=len(hashes),paired_endpoint_targets_identical=True,three_seeds_per_run=len(expected_seeds)==3,bootstrap_draws=5000,groups='[0,2), [2,4), [4,6]',scale='0-6; no additional rescaling'),indent=2)+'\n')
print(summary.to_string(index=False),flush=True)
