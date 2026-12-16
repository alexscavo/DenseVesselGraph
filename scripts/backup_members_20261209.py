#!/usr/bin/env python3
"""Member lists for the 9 Dec 2026 STORE backup (cluster/jean_zay/archive_backup_20261209.slurm).

links items: top-level paths relative to the base, plus a count of symlinks whose target lies OUTSIDE the archived
paths (those would be saved only as links, without content: reported so such an item can be switched to deref).
deref items (training caches): every split-folder entry (train / val / test; raw, seg, vtp, spline) that resolves to a
file, plus the cache's top-level regular files; candidates/ excluded; dangling links (unused patches purged from
SCRATCH) counted and left out.
usage: backup_members_20261209.py OUTDIR
"""
import json
import os
import sys
from pathlib import Path

SCR = Path(os.environ['SCRATCH'])
EXP, DS = SCR / 'experiments', SCR / 'datasets'
GNBM_BIG = ('dense_graph_20261030', 'stitching_20261112')
LINKS = {
    'run-dense_graph_20261030': (EXP, ['gnbm/dense_graph_20261030']),
    'run-stitching_20261112': (EXP, ['gnbm/stitching_20261112']),
    'run-gnbm-rest': (EXP, sorted(f'gnbm/{d.name}' for d in (EXP / 'gnbm').iterdir() if d.name not in GNBM_BIG)),
    'run-graph-competitors': (EXP, ['graph-competitors']),
    'run-other': (EXP, [p for p in ('gnbm-debug', 'ixi_e2e', 'ixi_qc') if (EXP / p).exists()]),
    'download-drive-vesselgraph': (DS, ['DRIVE_paddleseg_mirror_20261116', 'VesselGraph']),
    'download-20cities': (DS, ['20cities']),
    'data-parse': (DS, ['PARSE2022_dvg_20261123', 'PARSE2022_resampled05_20261123', 'PARSE2022_train_20261123', 'TrexplorerSuper_organized_20261120']),
    'data-2d-pretrain-nnunet': (DS, ['native2d_fundus_20261116', 'native2d_graphs_20261116', 'native2d_leaves_20261117', 'rendered_sources_20261116',
                                     'render_inputs_20261117', 'RETA_extracted_20261116', 'nnUNet_centreline']),
}
DEREF = {
    'cache-ixi': (DS, ['IXI/transfer_splines_k8_loops_simp2mm_20261110', 'IXI/transfer_splines_k8_loops_simp1mm_20261110', 'IXI/radius_cache_20261209']),
    'cache-brava': (DS, ['Brava/prepared_swc_20261020-132057/transfer_splines_k8_simp2mm_20261110']),
    'cache-topbrain-ct': (DS, ['TopBrain_tight_20261105/transfer_splines_k8_loops_simp2mm_20261110/ct']),
    'cache-synthetic': (DS, ['syntheticMRI/transfer_source_k8_25k_loops_simp2mm_20261110']),
}


def outside_links(base, paths):
    roots = [str((base / p).resolve()) for p in paths]
    n = total = 0
    for p in paths:
        for dirpath, dirs, files in os.walk(base / p):
            for f in files + [d for d in dirs if os.path.islink(os.path.join(dirpath, d))]:
                q = os.path.join(dirpath, f)
                if os.path.islink(q):
                    total += 1
                    t = os.path.realpath(q)
                    if not any(t == r or t.startswith(r + '/') for r in roots):
                        n += 1
    return total, n


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, (base, paths) in LINKS.items():
        (out / f'{name}.txt').write_text('\n'.join(paths) + '\n')
        total, outside = outside_links(base, paths)
        report[name] = dict(mode='links', base=str(base), paths=len(paths), symlinks=total, symlinks_pointing_outside=outside)
        print(name, report[name], flush=True)
    for name, (base, caches) in DEREF.items():
        members, dangling = [], 0
        for c in caches:
            root = base / c
            members += [str(Path(c) / f.name) for f in sorted(root.iterdir()) if f.is_file() and not f.is_symlink()]
            for split in ('train', 'val', 'test'):
                for sub in ('raw', 'seg', 'vtp', 'spline', 'sdf'):
                    d = root / split / sub
                    if not d.is_dir():
                        continue
                    for f in sorted(os.listdir(d)):
                        if os.path.exists(d / f):
                            members.append(str(Path(c) / split / sub / f))
                        else:
                            dangling += 1
        (out / f'{name}.txt').write_text('\n'.join(members) + '\n')
        report[name] = dict(mode='deref', base=str(base), files=len(members), dangling_skipped=dangling)
        print(name, report[name], flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
