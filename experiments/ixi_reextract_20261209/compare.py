"""Compare re-extracted IXI graphs with the surviving originals (9 Dec 2026): byte-identity per file, else node / edge
counts and max node-position difference."""
import os, sys, filecmp, csv
import numpy as np
new_root, manifest = sys.argv[1], sys.argv[2]
G = os.environ['SCRATCH'] + '/datasets/IXI/vascular_graphs/optimal_radius_0p75x_c095_vedo_original/mra/train'
same = total = 0
for r in csv.DictReader(open(manifest)):
    s = r['subject']
    for rep in ('adaptive', 'dense', 'junction_only'):
        for f in ('nodes.csv', 'edges.csv', 'graph.vvg'):
            a, b = f'{G}/{s}/graphs/{rep}/{f}', f'{new_root}/ixi/mra/train/{s}/graphs/{rep}/{f}'
            if not os.path.exists(a):
                continue
            total += 1
            if os.path.exists(b) and filecmp.cmp(a, b, shallow=False):
                same += 1
            else:
                msg = 'missing' if not os.path.exists(b) else f'differs ({os.path.getsize(a)} vs {os.path.getsize(b)} bytes)'
                if f == 'nodes.csv' and os.path.exists(b):
                    x = np.genfromtxt(a, delimiter=';', names=True); y = np.genfromtxt(b, delimiter=';', names=True)
                    if len(x) == len(y):
                        p = np.stack([x[k] - y[k] for k in ('pos_x', 'pos_y', 'pos_z')], 1)
                        msg += f'; nodes {len(x)} = {len(y)}, max pos diff {np.abs(p).max():.2e}'
                    else:
                        msg += f'; nodes {len(x)} vs {len(y)}'
                print(s, rep, f, msg)
print(f'byte-identical files: {same} / {total}')
