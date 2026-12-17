"""XGBoost on the raw numeric microarrays, with leave-one-out cross-validation.

The preprocessing (mean imputation) is fitted on each training fold. Writes one CSV per dataset
and method with one row per left-out case (true class, predicted class, class scores), so that
accuracy, macro-F1, AUC and log-loss can all be computed afterwards. The datasets are read from
res/classification/Microarray (plain or gzipped ARFF) and the results go to results/sk_baselines.

The methods SVM and LR-L1 run the scikit-learn linear SVM and L1 logistic regression on standardised
data. bayesfl.experiments.ClassificationExperiment has its own SVM and L1 logistic regression (SMO, L1LR).

    python baselines_sklearn.py --datasets Colon ... [--methods XGB] [--jobs 20]
"""
import argparse
import gzip
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
MICRO_DIR = os.path.join(ROOT, 'res', 'classification', 'Microarray')
OUT = os.path.join(ROOT, 'results', 'sk_baselines')
METHODS = ['SVM', 'LR-L1', 'XGB']


def find_arff(name):
    for sub in ('', 'CuMiDA', 'ASD'):
        p = os.path.join(MICRO_DIR, sub, name + '.arff')
        if os.path.isfile(p) or os.path.isfile(p + '.gz'):
            return p
    raise FileNotFoundError(name)


def open_arff(path):
    """The ARFF file as text; the gzipped copy next to it is read when the plain one is missing."""
    if not os.path.isfile(path) and os.path.isfile(path + '.gz'):
        return gzip.open(path + '.gz', 'rt', encoding='utf-8', errors='replace')
    return open(path, encoding='utf-8', errors='replace')


def arff_size(path):
    return os.path.getsize(path if os.path.isfile(path) else path + '.gz')


def read_arff(path):
    """Numeric attributes with the class last; dense or sparse rows, '?' as missing."""
    n_att, rows, in_data = 0, [], False
    with open_arff(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            if not in_data:
                low = line.lower()
                if low.startswith('@attribute'):
                    n_att += 1
                elif low.startswith('@data'):
                    in_data = True
                continue
            rows.append(line)
    d = n_att - 1
    X = np.zeros((len(rows), d), dtype=np.float32)
    y = []
    for r, line in enumerate(rows):
        if line.startswith('{'):
            label = None
            for item in line[1:-1].split(','):
                idx, val = item.strip().split(None, 1)
                if int(idx) == d:
                    label = val
                else:
                    X[r, int(idx)] = np.nan if val == '?' else float(val)
            y.append(label)      # A sparse row that omits the class holds its first value
        else:
            body, label = line.rsplit(',', 1)
            X[r] = np.array([np.nan if v.strip() == '?' else float(v) for v in body.split(',')],
                            dtype=np.float32)
            y.append(label.strip().strip("'"))
    if any(v is None for v in y):
        first = first_class_value(path)
        y = [first if v is None else v for v in y]
    return X, np.array(y)


def first_class_value(path):
    last = None
    with open_arff(path) as f:
        for line in f:
            if line.lower().startswith('@attribute'):
                last = line
            elif line.lower().startswith('@data'):
                break
    return last[last.index('{') + 1:last.index('}')].split(',')[0].strip()


def make_model(method):
    if method == 'SVM':
        from sklearn.svm import SVC      # With d >> m the kernel form is exact and fast
        return SVC(kernel='linear', C=1.0)
    if method == 'LR-L1':
        from sklearn.linear_model import LogisticRegression
        from sklearn.multiclass import OneVsRestClassifier
        return OneVsRestClassifier(LogisticRegression(penalty='l1', solver='liblinear', C=1.0, max_iter=1000))
    if method == 'XGB':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, tree_method='hist', n_jobs=1, random_state=1, verbosity=0)
    raise ValueError(method)


def one_fold(X, codes, n_classes, i, method):
    warnings.filterwarnings('ignore')
    tr = np.ones(len(codes), dtype=bool)
    tr[i] = False
    Xtr, Xte = X[tr], X[i:i + 1]
    start = time.time()
    mean = np.nanmean(Xtr, axis=0)
    mean = np.where(np.isnan(mean), 0.0, mean)
    Xtr = np.where(np.isnan(Xtr), mean, Xtr)
    Xte = np.where(np.isnan(Xte), mean, Xte)
    if method != 'XGB':
        sd = Xtr.std(axis=0)
        sd[sd == 0] = 1.0
        Xtr, Xte = (Xtr - mean) / sd, (Xte - mean) / sd
    present = np.unique(codes[tr])                   # A class may vanish from a training fold
    ytr = np.searchsorted(present, codes[tr])
    model = make_model(method).fit(Xtr, ytr)
    if hasattr(model, 'predict_proba'):
        s = model.predict_proba(Xte)[0]
    else:
        s = np.atleast_1d(model.decision_function(Xte)[0])
        if len(present) == 2:
            s = np.array([-s[0], s[0]])
    scores = np.full(n_classes, np.nan)
    scores[present] = s
    pred = present[int(np.argmax(s))]
    return i, pred, scores, time.time() - start


def run(name, method, jobs):
    out = os.path.join(OUT, f'{name}_{method}.csv')
    if os.path.isfile(out):
        return
    X, y = read_arff(find_arff(name))
    classes, codes = np.unique(y, return_inverse=True)
    t0 = time.time()
    res = Parallel(n_jobs=jobs)(delayed(one_fold)(X, codes, len(classes), i, method) for i in range(len(y)))
    df = pd.DataFrame({'bbdd': name, 'algorithm': method, 'cv': [r[0] for r in res], 'y': codes,
                       'pred': [r[1] for r in res], 'time': [r[3] for r in res]})
    for k in range(len(classes)):
        df[f's{k}'] = [r[2][k] for r in res]
    df.to_csv(out + '.tmp', index=False)
    os.replace(out + '.tmp', out)
    print(f'{name:24s} {method:6s} m={len(y):4d} d={X.shape[1]:6d} o={len(classes):2d} '
          f'acc={np.mean(df.y == df.pred):.4f}  {time.time() - t0:7.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', default=['XGB'], choices=METHODS)
    ap.add_argument('--datasets', nargs='+', required=True)
    ap.add_argument('--jobs', type=int, default=20)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sizes = {n: arff_size(find_arff(n)) for n in args.datasets}
    for method in args.methods:
        for name in sorted(args.datasets, key=sizes.get):
            run(name, method, args.jobs)
