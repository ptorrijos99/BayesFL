"""Timing run of XGBoost: first 6 leave-one-out folds of one microarray, one thread. The dataset is
res/classification/<folder>/<dataset>.arff (plain or gzipped) and the times go to results/timing.

    python time_xgb.py <folder> <dataset>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines_sklearn as B

folder, name = sys.argv[1], sys.argv[2]
X, y = B.read_arff(os.path.join(B.ROOT, 'res', 'classification', folder, name + '.arff'))
classes, codes = np.unique(y, return_inverse=True)
rows = [B.one_fold(X, codes, len(classes), i, 'XGB') for i in range(6)]
out = os.path.join(B.ROOT, 'results', 'timing')
os.makedirs(out, exist_ok=True)
pd.DataFrame({'bbdd': name, 'algorithm': 'XGB', 'cv': [r[0] for r in rows], 'time': [r[3] for r in rows],
              'correct': [int(r[1] == codes[r[0]]) for r in rows]}).to_csv(
    os.path.join(out, f'{name}_XGB.csv'), index=False)
