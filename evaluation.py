"""Primary benchmark metrics and batched reference-model predictions."""
import numpy as np
import pandas as pd


def align_test_targets(frame, truth):
    """Validate test keys and submitted labels, then return official labels and coverage."""
    keys = ['run_id', 'view_id', 'time']
    assert set(keys) <= set(frame), 'Test rows require run_id, view_id and time.'
    if 'split' in frame:
        assert frame.split.eq('test').all(), 'The public evaluator scores test submissions only.'
    aligned = frame.drop(columns=frame.columns.intersection(['target', 'food'])).merge(
        truth, on=keys, how='left', validate='one_to_one', indicator=True)
    assert aligned.pop('_merge').eq('both').all(), 'Test rows contain unknown keys.'
    if 'target' in frame:
        np.testing.assert_allclose(frame.target, aligned.target, atol=1e-6, rtol=0,
            err_msg='Test labels differ from official targets.')
    if 'food' in frame:
        assert np.array_equal(frame.food, aligned.food), 'Test food labels differ from official targets.'
    return aligned, 'full' if len(aligned) == len(truth) else 'subset'


def score_predictions(frame, target):
    """Score recording-balanced food or food/recording/view-balanced state predictions."""
    assert target in ['food', 'visible', 'hidden']
    assert set(['run_id', 'view_id', 'food', 'time', 'target', 'prediction']) <= set(frame.columns)
    assert len(frame) and not frame[['run_id', 'view_id', 'food']].isna().any().any()
    for key in ['run_id', 'view_id', 'food']:
        assert frame[key].astype(str).str.strip().ne('').all()
    assert not frame.duplicated(['run_id', 'view_id', 'time']).any(), 'Duplicate prediction keys.'
    assert np.isfinite(frame[['time', 'target', 'prediction']].to_numpy(dtype=float)).all()
    assert (frame.groupby('run_id').food.nunique() == 1).all()
    assert (frame.groupby('view_id').run_id.nunique() == 1).all()
    frame = frame.copy()
    stats = {'windows': len(frame), 'recordings': int(frame.run_id.nunique()), 'foods': int(frame.food.nunique())}
    if target == 'food':
        assert np.array_equal(frame.target.to_numpy(), frame.target.to_numpy().astype(int))
        assert np.array_equal(frame.prediction.to_numpy(), frame.prediction.to_numpy().astype(int))
        assert sorted(frame.target.unique()) == list(range(9)), 'Food evaluation requires all nine classes.'
        assert frame.prediction.between(0, 8).all()
        assert (frame.groupby('food').target.nunique() == 1).all()
        assert (frame.groupby('target').food.nunique() == 1).all()
        if any('p' + str(key) in frame.columns for key in range(9)):
            assert all('p' + str(key) in frame.columns for key in range(9))
            counts = frame[['p' + str(key) for key in range(9)]].to_numpy(dtype=float)
            assert np.isfinite(counts).all() and ((counts >= 0) & (counts <= 1)).all()
            np.testing.assert_allclose(counts.sum(1), 1, rtol=0, atol=2e-6)
            assert np.array_equal(counts.argmax(1), frame.prediction.to_numpy())
        weights = 1 / frame.view_id.map(frame.groupby('view_id').size()) / frame.run_id.map(frame.groupby('run_id').view_id.nunique())
        weights /= weights.sum()
        counts = np.zeros((9, 9))
        np.add.at(counts, (frame.target.to_numpy(dtype=int), frame.prediction.to_numpy(dtype=int)), weights.to_numpy())
        assert ((counts.sum(0) + counts.sum(1)) > 0).all()
        stats.update(accuracy=float(np.trace(counts) / counts.sum()),
            macro_f1=float((2 * np.diag(counts) / (counts.sum(0) + counts.sum(1))).mean()))
    else:
        assert frame.target.between(0, 6).all(), 'State truth must use the 0-6 scale.'
        frame['ae'] = abs(frame.prediction - frame.target)
        frame['se'] = (frame.prediction - frame.target) ** 2
        grouped = frame.groupby(['food', 'run_id', 'view_id'])[['ae', 'se']].mean()
        grouped = grouped.groupby(['food', 'run_id']).mean().groupby('food').mean().mean()
        stats.update(mae=float(grouped.ae), rmse=float(np.sqrt(grouped.se)))
    return stats


def predict_features(model, data, target):
    """Infer normalized feature batches, export the prediction contract and apply benchmark metrics."""
    import torch

    assert target in ['food', 'visible', 'hidden']
    assert len(data['frame']) == len(data['target'])
    assert model.outputs == (9 if target == 'food' else 1)
    assert all(data[key].device == next(model.parameters()).device for key in ['rgb', 'audio', 'voc', 'length'])
    stats = {'training': model.training, 'grad_enabled': torch.is_grad_enabled()}
    model.eval()
    torch.set_grad_enabled(False)
    records = []
    for key in range(0, len(data['target']), 512):
        indices = slice(key, key + 512)
        output = model(data['rgb'][indices], data['audio'][indices], data['voc'][indices], data['length'][indices])
        assert torch.isfinite(output).all()
        records.append((output.softmax(1) if target == 'food' else output + data['offset']).detach().cpu().numpy())
    output = np.concatenate(records)
    frame = data['frame'].copy()
    if target == 'food':
        assert output.shape == (len(frame), 9)
        frame['prediction'] = output.argmax(1)
        for key in range(9):
            frame['p' + str(key)] = output[:, key]
        frame['weight'] = data['weights'].cpu().numpy()
    else:
        assert output.shape == (len(frame),)
        frame['prediction'] = output
        frame['ae'] = abs(frame.prediction - frame.target)
        frame['se'] = (frame.prediction - frame.target) ** 2
    stats['metrics'] = score_predictions(frame, target)
    model.train(stats['training'])
    torch.set_grad_enabled(stats['grad_enabled'])
    return stats['metrics'], frame
