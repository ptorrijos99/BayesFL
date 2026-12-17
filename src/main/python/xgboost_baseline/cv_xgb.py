"""XGBoost 3.0.2 on a tabular or discrete dataset: stratified 5-fold CV with one seed, one thread.

Same model and preprocessing as the microarray runs (baselines_sklearn.make_model / one_fold):
mean imputation of numeric attributes fitted on the training fold, no standardisation. Nominal
attributes are one-hot encoded with the values declared in the ARFF header (missing -> all zeros).
The class is the last attribute. Writes one row per fold with its accuracy and build time, in
results/xgb_cv. The dataset is res/classification/<folder>/<dataset>.arff (plain or gzipped).

    python cv_xgb.py <folder> <dataset> <seed>
"""
import csv
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines_sklearn as B



def parse_values(spec):
    """Values of a nominal attribute from the text inside {...}."""
    return [v.strip().strip("'\"") for v in next(csv.reader([spec], quotechar="'", skipinitialspace=True))]


def read_arff(path):
    """Mixed numeric/nominal ARFF (dense or sparse rows) -> float matrix with one-hot nominals, labels."""
    attrs, rows, in_data = [], [], False
    with B.open_arff(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            if not in_data:
                low = line.lower()
                if low.startswith('@attribute'):
                    rest = line[len('@attribute'):].strip()
                    if '{' in rest:
                        attrs.append(parse_values(rest[rest.index('{') + 1:rest.rindex('}')]))
                    else:
                        attrs.append(None)
                elif low.startswith('@data'):
                    in_data = True
                continue
            rows.append(line)
    d = len(attrs) - 1
    raw = []
    for line in rows:
        if line.startswith('{'):
            vals = [None] * len(attrs)
            for item in line[1:-1].split(','):
                idx, val = item.strip().split(None, 1)
                vals[int(idx)] = val.strip().strip("'\"")
            for j, a in enumerate(attrs):        # Sparse rows omit zeros / first nominal value
                if vals[j] is None:
                    vals[j] = '0' if a is None else a[0]
        else:
            vals = [v.strip().strip("'\"") for v in next(csv.reader([line], quotechar="'",
                                                                    skipinitialspace=True))]
        raw.append(vals)
    cols = []
    for j, a in enumerate(attrs[:-1]):
        col = [r[j] for r in raw]
        if a is None:
            cols.append(np.array([[np.nan if v == '?' else float(v)] for v in col], dtype=np.float32))
        else:
            index = {v: k for k, v in enumerate(a)}
            block = np.zeros((len(col), len(a)), dtype=np.float32)
            for i, v in enumerate(col):
                if v != '?':
                    block[i, index[v]] = 1.0
            cols.append(block)
    X = np.hstack(cols)
    y = np.array([r[d] for r in raw])
    return X, y


def one_fold(X, codes, tr, te):
    warnings.filterwarnings('ignore')
    Xtr, Xte = X[tr], X[te]
    start = time.time()
    mean = np.nanmean(Xtr, axis=0)
    mean = np.where(np.isnan(mean), 0.0, mean)
    Xtr = np.where(np.isnan(Xtr), mean, Xtr)
    Xte = np.where(np.isnan(Xte), mean, Xte)
    present = np.unique(codes[tr])
    model = B.make_model('XGB').fit(Xtr, np.searchsorted(present, codes[tr]))
    pred = present[model.predict_proba(Xte).argmax(axis=1)]
    return float(np.mean(pred == codes[te])), time.time() - start


if __name__ == '__main__':
    folder, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    out_dir = os.path.join(B.ROOT, 'results', 'xgb_cv')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'{name}_XGB_{seed}.csv')
    if os.path.isfile(out):
        sys.exit(0)
    X, y = read_arff(os.path.join(B.ROOT, 'res', 'classification', folder, name + '.arff'))
    classes, codes = np.unique(y, return_inverse=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for cv, (tr, te) in enumerate(skf.split(X, codes)):
        acc, t = one_fold(X, codes, tr, te)
        rows.append((name, 'XGB', seed, cv, len(y), X.shape[1], len(classes), acc, t))
    pd.DataFrame(rows, columns=['bbdd', 'algorithm', 'seed', 'cv', 'instances', 'features', 'classes',
                                'teAcc', 'time']).to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
