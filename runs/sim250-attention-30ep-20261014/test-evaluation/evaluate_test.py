"""Evaluate the frozen validation-selected checkpoint; never update its weights."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from flow_cnn.data import check_splits, flight_pairs, metrics, pair_indices
from flow_cnn.model import load_model

root = Path.cwd()
run = root / 'runs/sim250-attention-30ep-20261014'
out = run / 'test-evaluation'
checkpoint = run / 'model.pt'
sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
files = sorted((root / 'data/sim-250/test').glob('*.npz'))
check_splits(ckpt['train_paths'], ckpt['val_paths'], files)
model = load_model(checkpoint)
model.eval()
torch.set_num_threads(4)
manifest = {r['id']: r for r in json.loads((root/'data/sim-250/manifest.json').read_text())}
all_pred, all_truth, ids, flight_reports = [], [], [], []
raw_total = 0
for file in files:
    images, truth, times, _ = flight_pairs(file, height_range=ckpt['height_range_m'])
    with np.load(file) as a:
        raw_count = len(pair_indices(a['image_times']))
    raw_total += raw_count
    batches = []
    with torch.inference_mode():
        for start in range(0, len(images), 128):
            x = torch.from_numpy(images[start:start+128].astype(np.float32)/255)
            batches.append(model(x).numpy())
    pred = np.concatenate(batches)
    assert pred.shape == truth.shape and np.isfinite(pred).all()
    np.savez_compressed(out/(file.stem+'.npz'), prediction=pred, truth=truth, times=times)
    row = manifest[file.stem]
    flight_reports.append(dict(id=file.stem, seed=row['seed'], height=row['height'], velocity=row['velocity'], lighting=row['lighting'], pairs=len(truth), raw_pairs=raw_count, **metrics(pred,truth)))
    all_pred.append(pred); all_truth.append(truth); ids.extend([file.stem]*len(truth))
    print(file.stem, len(truth), metrics(pred,truth)['rmse_vector_mps'], flush=True)
pred, truth = np.concatenate(all_pred), np.concatenate(all_truth)
ids = np.array(ids)
report = dict(checkpoint_sha256=sha, selected_epoch=ckpt['epoch'], flights=len(files), eligible_pairs=len(truth), raw_pairs=raw_total, eligible_fraction=len(truth)/raw_total, height_range_m=ckpt['height_range_m'], cnn=metrics(pred,truth), zero_baseline=metrics(np.zeros_like(truth),truth), training_mean_baseline=metrics(np.broadcast_to(ckpt['training_mean'],truth.shape),truth), per_flight=flight_reports)
report['equal_flight_weight_rmse_mps'] = float(np.sqrt(np.mean([r['rmse_vector_mps']**2 for r in flight_reports])))
report['bias_forward_right_mps'] = (pred-truth).mean(axis=0).tolist()
moving = np.linalg.norm(truth,axis=1)>=.2
report['moving_pairs_speed_at_least_0_2mps'] = dict(pairs=int(moving.sum()), **metrics(pred[moving],truth[moving]))
report['by_height'] = {}
report['by_lighting'] = {}
for field,key in [('height','by_height'),('lighting','by_lighting')]:
    for value in sorted({r[field] for r in flight_reports}):
        names = [r['id'] for r in flight_reports if r[field]==value]
        keep = np.isin(ids,names)
        report[key][str(value)] = dict(flights=len(names),pairs=int(keep.sum()),**metrics(pred[keep],truth[keep]))
# Resample scene-seed groups, not individual overlapping frame pairs.
seeds = sorted({r['seed'] for r in flight_reports})
stats=[]
for seed in seeds:
    names=[r['id'] for r in flight_reports if r['seed']==seed]
    keep=np.isin(ids,names)
    stats.append([float(np.square(pred[keep].astype(np.float64)-truth[keep]).sum()),int(keep.sum())])
stats=np.asarray(stats); rng=np.random.default_rng(7)
samples=stats[rng.integers(0,len(stats),size=(2000,len(stats)))].sum(axis=1)
report['scene_group_bootstrap_95_interval_rmse_mps']=np.percentile(np.sqrt(samples[:,0]/samples[:,1]),[2.5,97.5]).tolist()
report['independent_scene_groups']=len(seeds)
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==sha
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('per_flight','by_height','by_lighting')},indent=2))
