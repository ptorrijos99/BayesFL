"""Sample the client datasets of the bnlearn networks.

Each network gets 100 datasets of 5000 rows drawn from its BIF by forward
sampling, written as res/networks/BBDD/<net>/<net>.<i>.csv.gz. Existing files
are kept, so an interrupted run resumes.

python bnlearn returns every value as the index of its state; the labels are
taken from the BIF itself, in its declared order, and written as they are. They
never go through pandas' missing-value parsing, which reads labels such as
"NA" and "None" as NaN and would merge two states of one variable (pathfinder's
F5 has both). Every file is read back as text and checked against the declared
states before it is saved.

The datasets in the repository were drawn with this procedure (python bnlearn,
methodtype='bayes') but without a fixed seed, so a rerun gives different
samples, not the same files.

Usage (from the repository root): python res/networks/generators/bnlearn_samples.py [net ...]
"""
import csv
import gzip
import io
import os
import re
import sys

import bnlearn as bn
from tqdm import tqdm

NETWORKS = ['alarm', 'andes', 'asia', 'barley', 'cancer', 'child', 'diabetes', 'earthquake',
            'hailfinder', 'hepar2', 'insurance', 'link', 'mildew', 'munin', 'munin1', 'munin2',
            'munin3', 'munin4', 'pathfinder', 'pigs', 'survey', 'water', 'win95pts']
N_DATASETS = 100
N_ROWS = 5000
VARIABLE = re.compile(r"variable\s+(\S+)\s*\{\s*type\s+discrete\s*\[\s*\d+\s*\]\s*\{([^}]*)\}", re.S)


def bif_states(path):
    """State labels of every variable, in the order the BIF declares them."""
    with open(path) as f:
        text = f.read()
    return {name: [s.strip() for s in states.split(',')] for name, states in VARIABLE.findall(text)}


def labelled_csv(sample, states):
    """The sample as CSV text with state labels; sampled values are state indices."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator='\n')
    cols = list(sample.columns)
    w.writerow(cols)
    labels = [states[c] for c in cols]
    for row in sample.itertuples(index=False):
        w.writerow([labels[j][int(v)] for j, v in enumerate(row)])
    return out.getvalue()


def check(text, states, n_rows):
    """Every value is a declared state of its column, read as plain text."""
    rows = list(csv.reader(io.StringIO(text)))
    header, body = rows[0], rows[1:]
    if len(body) != n_rows:
        raise ValueError(f'{len(body)} rows instead of {n_rows}')
    for j, name in enumerate(header):
        bad = {r[j] for r in body} - set(states[name])
        if bad:
            raise ValueError(f'{name}: values {sorted(bad)} are not states of the network')


if __name__ == '__main__':
    for network in sys.argv[1:] or NETWORKS:
        print('\n' + network)
        bif = 'res/networks/BIF/' + network + '.bif'
        model = bn.import_DAG(bif, checkmodel=False)
        states = bif_states(bif)
        out_dir = 'res/networks/BBDD/' + network
        os.makedirs(out_dir, exist_ok=True)

        for i in tqdm(range(N_DATASETS)):
            path = out_dir + '/' + network + '.' + str(i) + '.csv.gz'
            if os.path.exists(path):
                continue
            sample = bn.sampling(model, n=N_ROWS, methodtype='bayes')
            text = labelled_csv(sample, states)
            check(text, states, N_ROWS)
            with open(path, 'wb') as f:
                f.write(gzip.compress(text.encode(), mtime=0))
