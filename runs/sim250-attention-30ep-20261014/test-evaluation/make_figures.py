"""Reproduce local reporting artifacts; never train or modify source recordings."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from flow_cnn.data import flight_pairs, metrics
from flow_cnn.model import load_model

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
ROOT = RUN.parents[1]
FIG = OUT / 'figures'
FIG.mkdir(exist_ok=True)
checkpoint = RUN / 'model.pt'
sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
model = load_model(checkpoint)
torch.set_num_threads(4)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name):
    fig.savefig(FIG / (name + '.png'), dpi=180, bbox_inches='tight')
    fig.savefig(FIG / (name + '.svg'), bbox_inches='tight')
    plt.close(fig)


def predict(images):
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(images[i:i+128])).numpy()
                               for i in range(0, len(images), 128)])


# Export exact unsmoothed TensorBoard scalar values, with separate units.
events = EventAccumulator(str(RUN / 'tensorboard')).Reload()
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
scalars = {}
for ax, tag, title, ylabel in zip(axes,
        ['loss/train_mse', 'error/validation_vector_rmse_mps'],
        ['Training loss during optimization', 'Validation error after each epoch'],
        ['Mean squared component error (m²/s²)', 'Two-axis vector RMSE (m/s)']):
    rows = events.Scalars(tag)
    scalars[tag] = [{'epoch': r.step, 'value': r.value} for r in rows]
    ax.plot([r.step for r in rows], [r.value for r in rows], color='#2166ac')
    ax.axvline(ckpt['epoch'], color='#d6604d', ls='--', label='Selected checkpoint: epoch 24')
    ax.set(title=title, xlabel='Epoch', ylabel=ylabel)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
save(fig, 'tensorboard-training-curves')
(OUT / 'tensorboard-scalars.json').write_text(json.dumps(scalars, indent=2))

# Measure training error at the frozen checkpoint, not while weights are changing.
cache = OUT / 'training-predictions.npz'
if not cache.exists():
    preds, truths = [], []
    for i, path in enumerate(ckpt['train_paths']):
        images, truth, _, _ = flight_pairs(ROOT / path, height_range=ckpt['height_range_m'], allow_empty=True)
        if len(truth):
            preds.append(predict(images.astype(np.float32) / 255))
            truths.append(truth)
        if i % 20 == 0:
            print(f'Training evaluation: {i+1}/{len(ckpt["train_paths"])} flights', flush=True)
    np.savez_compressed(cache, prediction=np.concatenate(preds), truth=np.concatenate(truths), checkpoint_sha256=sha)
with np.load(cache) as a:
    assert str(a['checkpoint_sha256']) == sha
    train_pred, train_truth = a['prediction'], a['truth']
files = sorted((ROOT / 'data/sim-250/test').glob('*.npz'))
test_pred, test_truth = [], []
for path in files:
    with np.load(OUT / path.name) as a:
        test_pred.append(a['prediction']); test_truth.append(a['truth'])
test_pred, test_truth = np.concatenate(test_pred), np.concatenate(test_truth)
report = {'checkpoint_sha256': sha, 'train': metrics(train_pred, train_truth),
          'test': metrics(test_pred, test_truth), 'train_pairs': len(train_truth), 'test_pairs': len(test_truth)}
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
names = ['Training', 'Validation', 'Test']
validation = json.loads((RUN / 'report.json').read_text())['best_validation_rmse_mps']
values = [report['train']['rmse_vector_mps'], validation, report['test']['rmse_vector_mps']]
bars = axes[0].bar(names, values, color=['#67a9cf', '#aaa', '#ef8a62'])
axes[0].bar_label(bars, fmt='%.3f m/s', padding=3)
axes[0].set(ylabel='Two-axis vector RMSE (m/s)', ylim=(0, max(values)*1.3), title='Same frozen checkpoint (epoch 24)')
for name, pred, truth in [('Training', train_pred, train_truth), ('Test', test_pred, test_truth)]:
    error = np.sort(np.linalg.norm(pred-truth, axis=1))
    axes[1].plot(error, np.arange(1, len(error)+1)/len(error), label=name)
axes[1].set(xlabel='Velocity error magnitude (m/s)', ylabel='Fraction of accepted pairs', title='Cumulative error distribution')
axes[1].legend(); axes[1].grid(alpha=.2)
save(fig, 'training-and-test-error')
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
for axis, ax in enumerate(axes):
    hb = ax.hexbin(test_truth[:, axis], test_pred[:, axis], gridsize=45, mincnt=1, bins='log', cmap='viridis')
    low = min(test_truth[:, axis].min(), test_pred[:, axis].min())
    high = max(test_truth[:, axis].max(), test_pred[:, axis].max())
    ax.plot([low, high], [low, high], '--', color='tomato', label='Perfect prediction')
    ax.set(title=['Forward', 'Right'][axis], xlabel='Reference velocity (m/s)', ylabel='CNN velocity (m/s)')
    ax.legend(fontsize=8); fig.colorbar(hb, ax=ax, label='Pairs per bin (log scale)')
save(fig, 'test-predicted-versus-reference')

# Inject perturbations after clean selection; retain identical pairs and labels.
# Seed per flight makes the stress tests repeatable. Shadows share a mask across both frames.
conditions = ['Clean', 'Gaussian σ=5/255', 'Gaussian σ=15/255', '50% shadow', '80% shadow']
noise_predictions = [[] for _ in conditions]
y, x = np.mgrid[:64, :64]
mask = (x + .45*y > 35) & (x + .45*y < 65)

def perturb(images, condition, seed):
    x = images.astype(np.float32) / 255
    if condition in (1, 2):
        sigma = [0, 5, 15][condition] / 255
        x = np.clip(x + np.random.default_rng(seed).normal(0, sigma, x.shape).astype(np.float32), 0, 1)
    elif condition in (3, 4):
        x[:, :, mask] *= .5 if condition == 3 else .2
    return x

for i, path in enumerate(files):
    images, truth, _, _ = flight_pairs(path, height_range=ckpt['height_range_m'])
    for c in range(len(conditions)):
        if c == 0:
            with np.load(OUT / path.name) as a:
                noise_predictions[c].append(a['prediction'])
        else:
            noise_predictions[c].append(predict(perturb(images, c, 7000+i)))
    print(f'Noise evaluation: {i+1}/{len(files)} test flights', flush=True)
report['stress_tests'] = {name: metrics(np.concatenate(pred), test_truth)
                          for name, pred in zip(conditions, noise_predictions)}
fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
values = [report['stress_tests'][name]['rmse_vector_mps'] for name in conditions]
bars = ax.bar(conditions, values, color=['#67a9cf']+['#ef8a62']*4)
ax.bar_label(bars, fmt='%.3f', padding=3)
ax.set(ylabel='Two-axis vector RMSE (m/s)', ylim=(0, max(values)*1.2), title='Post-training stress test • identical 19,524 test pairs • no retraining')
save(fig, 'injected-noise-and-shadow-error')

# Select median and worst flight by measured per-flight RMSE, explicitly, not by appearance.
original = json.loads((OUT / 'report.json').read_text())
ranked = sorted(original['per_flight'], key=lambda r: r['rmse_vector_mps'])
selected = [('median', ranked[len(ranked)//2]), ('highest-error', ranked[-1])]
report['gif_selection'] = {role: row['id'] for role, row in selected}
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
for role, row in selected:
    name = row['id']
    with np.load(ROOT / 'data/sim-250/test' / (name+'.npz')) as a:
        raw_images, raw_times, poses, pose_times = a['images'], a['image_times'], a['poses'], a['truth_times']
    with np.load(OUT / (name+'.npz')) as a:
        pred, truth, times = a['prediction'], a['truth'], a['times']
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout='constrained')
    # Break lines at excluded intervals rather than implying continuous predictions.
    breaks = np.where(np.diff(times) > .15)[0] + 1
    for axis, ax in enumerate(axes):
        for k, indices in enumerate(np.split(np.arange(len(times)), breaks)):
            ax.plot(times[indices]-raw_times[0], truth[indices, axis], color='#1b9e77', label='Gazebo reference' if k == 0 else None)
            ax.plot(times[indices]-raw_times[0], pred[indices, axis], color='#d95f02', alpha=.8, label='Offline CNN' if k == 0 else None)
        ax.set(ylabel=['Forward (m/s)', 'Right (m/s)'][axis], xlabel='Simulation seconds from recording start')
        ax.legend(); ax.grid(alpha=.2)
    fig.suptitle(f'{name} • {role} test-flight error • RMSE {row["rmse_vector_mps"]:.3f} m/s')
    save(fig, name+'-velocity')
    frames = []
    # Uniform simulation-time sampling: 5× playback, including unscored intervals.
    samples = np.arange(raw_times[0], raw_times[-1], .5)
    xy = poses[:, :2] - poses[0, :2]
    span = max(float(np.ptp(xy, axis=0).max()), 1.)
    def point(p):
        q = (p-xy.min(axis=0))/span
        return (int(370+q[0]*230), int(305-q[1]*230))
    for t in samples:
        j = int(np.argmin(abs(raw_times-t)))
        k = int(np.argmin(abs(times-raw_times[j])))
        p = int(np.argmin(abs(pose_times-raw_times[j])))
        canvas = Image.new('RGB', (740, 450), '#14202b')
        canvas.paste(Image.fromarray(raw_images[j]).resize((256, 256), Image.Resampling.NEAREST).convert('RGB'), (20, 65))
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 10), f'{name} | {role} test flight | offline CNN observer', font=font, fill='white')
        draw.text((20, 38), f'Simulation t={raw_times[j]-raw_times[0]:.1f}s | 5x playback', font=font, fill='white')
        draw.text((335, 40), 'Recorded trajectory: world ENU (m)', font=font, fill='white')
        draw.line([point(q) for q in xy[::5]], fill='#657582', width=2)
        if p > 5:
            draw.line([point(q) for q in xy[:p:5]], fill='#74db96', width=3)
        px, py = point(xy[p]); draw.ellipse((px-5, py-5, px+5, py+5), fill='#f4c773')
        draw.text((335, 315), f'E={xy[p,0]:+.2f}, N={xy[p,1]:+.2f}, height={poses[p,2]:.2f}', font=font, fill='white')
        draw.text((20, 340), 'Recorded 64x64 camera image (enlarged)', font=font, fill='white')
        if abs(times[k]-raw_times[j]) < .04:
            draw.text((20, 369), f'Reference F/R: {truth[k,0]:+.2f} / {truth[k,1]:+.2f} m/s', font=font, fill='#74db96')
            draw.text((20, 396), f'CNN       F/R: {pred[k,0]:+.2f} / {pred[k,1]:+.2f} m/s', font=font, fill='#f4c773')
        else:
            draw.text((20, 379), 'No scored CNN pair at this time (selection filters).', font=font, fill='#f4c773')
        draw.text((20, 425), 'Trajectory reconstruction; not external-view video or live flight control.', font=font, fill='white')
        frames.append(canvas)
    frames[0].save(FIG/(name+'-camera-and-velocity.gif'), save_all=True, append_images=frames[1:], duration=100, loop=0)
    if role == 'median':
        images, truth, _, _ = flight_pairs(ROOT/'data/sim-250/test'/(name+'.npz'), height_range=ckpt['height_range_m'])
        sample = int(np.argmax(np.linalg.norm(truth, axis=1)))
        fig, axes = plt.subplots(1, 5, figsize=(14, 3), layout='constrained')
        for c, ax in enumerate(axes):
            ax.imshow(perturb(images[sample:sample+1], c, 7)[0, 1], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_title(conditions[c]); ax.axis('off')
        fig.suptitle(f'Illustrative input perturbations • {name} • original 64×64 resolution')
        save(fig, 'injected-noise-and-shadow-examples')
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == sha
(OUT/'figure-metrics.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2), flush=True)
