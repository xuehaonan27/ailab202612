"""Replay both archives without torch. Requires numpy. Run from any directory."""
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results'
GROUPS = ('Fixed25', 'Early', 'Late', 'Shuffled')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(schedule, labels, splits):
    suffix = '' if schedule == 'cosine' else '_constant'
    csv_name = 'course_main_s5_runs.csv' if not suffix else 'constant.csv'
    with (ROOT / csv_name).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    index = {r['run']: r for r in rows}
    require(len(rows) == len(index) == 20, csv_name)
    scores = {}
    with zipfile.ZipFile(ROOT / f'e100_{schedule}.zip') as z:
        require(len(z.namelist()) == len(set(z.namelist())) == 40, 'archive members')
        for g in GROUPS:
            correct = []
            for s in range(5):
                name = f'dyn_{g.lower()}_e100{suffix}_s{s}'
                row = index[name]
                rec = json.loads(z.read(name + '/result.json'))
                a, m = rec['args'], rec['metrics']
                require(a.get('lr_schedule', 'cosine') == schedule and a['seed'] == a['split_seed'] == s
                        and a['temperature_unlabeled'] == .5 and a['temperature'] == .1
                        and a['lr'] == .25 and a['warmup_frac'] == .05 and a['pair_streams'] == 1
                        and rec['steps'] == 9700 and rec['labeled_draws_total'] == 1241600, name)
                counts = np.repeat([192, 64], 4850)
                if g == 'Fixed25':
                    counts[:] = 128
                elif g == 'Late':
                    counts = counts[::-1]
                elif g == 'Shuffled':
                    np.random.RandomState(s).shuffle(counts)
                pos = 0
                for start, n, size in rec['labeled_segments']:
                    require(start == pos and size > 0 and np.all(counts[pos:pos+size] == n), name)
                    pos += size
                require(pos == 9700 and int(row['labeled_draws_first_half']) == counts[:4850].sum(), name)
                with np.load(io.BytesIO(z.read(name + '/preds.npz')), allow_pickle=False) as data:
                    ids, pred = data['labeled_idx'], data['linear_lab']
                require(ids.shape == (5000,) and len(np.unique(ids)) == 5000 and ids.min() >= 0
                        and ids.max() < 50000 and np.array_equal(splits.setdefault(s, ids), ids), name)
                require(pred.shape == labels.shape and pred.min() >= 0 and pred.max() < 10, name)
                hits = (pred == labels).astype(np.int8)
                require(abs(hits.mean()*100 - m['linear_lab_acc']) < .0001 and
                        abs(hits.mean()*100 - float(row['lp5k'])) < .0001, name)
                for key, col in [('labeled_cdnv', 'cdnv_labeled'), ('test_cdnv', 'cdnv_test')]:
                    require(abs(m[key]-float(row[col])) <= .000051, name)
                correct.append(hits)
            scores[g] = np.stack(correct)
            values = scores[g].mean(axis=1)*100
            print(schedule, g, np.round(values, 2), f'{values.mean():.3f} ± {values.std(ddof=1):.3f}')
    return scores


def contrast(delta):
    # Each image has a vector of five paired differences. Sampling counts of identical
    # vectors is equivalent in distribution to resampling the 10,000 image IDs jointly.
    patterns, counts = np.unique(delta.T, axis=0, return_counts=True)
    rng = np.random.default_rng(20261221)
    samples = []
    for _ in range(100):
        images = rng.multinomial(delta.shape[1], counts / counts.sum(), size=200)
        seeds = rng.multinomial(5, np.full(5, .2), size=200)
        samples.extend(((images @ patterns) * seeds).sum(axis=1) * 100 / delta.size)
    print('per seed (pp)', np.round(delta.mean(axis=1)*100, 2), 'mean', round(delta.mean()*100, 3),
          '95% paired bootstrap CI', np.round(np.percentile(samples, [2.5, 97.5]), 3))


if __name__ == '__main__':
    y = np.load(ROOT / 'test_labels_cifar10.npy', allow_pickle=False)
    require(y.shape == (10000,) and np.array_equal(np.bincount(y), np.full(10, 1000)), 'test labels')
    splits = {}
    cos = load('cosine', y, splits)
    flat = load('constant', y, splits)
    print('Exploratory interaction: (Early - Late) constant minus (Early - Late) cosine')
    contrast((flat['Early'] - flat['Late']) - (cos['Early'] - cos['Late']))
