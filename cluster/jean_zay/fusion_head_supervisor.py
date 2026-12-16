#!/usr/bin/env python3
"""Supervisor of the learned patch-graph fusion pipeline (2 Dec 2026; user: "until we finish testing the full approach,
automatically resubmit broken jobs or queued ones"). Standard library only; runs detached on the login node
(setsid nohup), so it outlives the Claude session. Python reads this file once at start, so editing it never breaks a
running copy (the bash watchers broke that way); a running copy keeps the stages it started with.

Stages run in order. Each stage has parts; each part knows its work units (patients) and checks on disk which are
DONE (complete, valid output: atomically written rows + their meta file; maps that open as a valid zip with prob_u8).
A round submits jobs for the MISSING units only (sbatch --wait: a Slurm event, no polling), waits for all of them, then
re-checks the disk:
  - progress (fewer missing units)       -> next round right away;
  - TIMEOUT in the round                 -> later walltimes x 1.5;
  - only DEADLINE (never scheduled before its deadline: queue full / Resources) -> resubmit, up to 6 such rounds;
  - FAILED / OOM / NODE_FAIL without progress twice in a row -> STOP and report the error tails (a code bug needs a
    person, resubmitting it would only burn GPU hours);
  - at most 8 rounds per stage; at most 8 jobs at once.
Before a stage's first round, jobs of that stage already queued or running (submitted by an earlier watcher or an
earlier supervisor) are adopted, not duplicated: a 1-CPU waiter job with --dependency=afterany on them ends when they
do (again a Slurm event).
Stop it: touch <state>/STOP (it exits before the next submission) or kill its PID (jobs keep running; a new
supervisor adopts them). One supervisor at a time: an exclusive flock on --lock (local file); waiting on that lock
(flock -s) is how the Claude session is woken when it ends.
When every stage it knows is done it exits, naming the next stage still to be written.
v2 stages (3 Dec 2026; user: "go ahead with v2"): feat-smoke, feat (frozen-model features at patch nodes / edges,
GPU), train2 (heads with those features), select2 (thresholds + validation, paired also against v1).
usage: fusion_head_supervisor.py --lock FILE [--stages smoke decode ...]
"""
import argparse
import fcntl
import json
import math
import os
import re
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOGS = REPO / 'experiments/parse_dvg_20261123/logs'
STATE = LOGS / 'fusion_head_supervisor'
ST = Path(os.environ['SCRATCH']) / 'experiments/gnbm/stitching_20261112'
E, RUN = 'PARSE-simp2', 'traced_unet_wide_long_r1128'
T72 = ST / 'rows' / f'{E}-{RUN}-nms5-flipavg-edges-train72'
MAPS = ST / 'centreline_maps_20261202/train'
SMOKE = ST / 'fusion_head_smoke_20261202'
FH = ST / 'fusion_head_20261202'
VROWS = ST / 'rows' / f'{E}-{RUN}-nms5-flipavg-edges'  # validation rows
VMAPS = ST / 'direction1_20261202/val'  # validation averaged maps
VAL = '000239 000242 000245 000247 000255 000261 000263 000273'.split()
FIT24 = ('000005 000016 000024 000026 000027 000036 000038 000042 000046 000047 000053 000056 000060 000063 000070 000073 '
         '000074 000078 000080 000082 000090 000091 000092 000096').split()
DEC = ['--flip-average', '--flip-average-edges', '--nms', '5', '--workers', '8', '--node-thresholds', '0.2']
REST = ('000099 000100 000106 000107 000109 000115 000116 000118 000120 000121 000124 000125 000127 000128 000132 000133 '
        '000137 000138 000144 000147 000148 000150 000157 000162 000168 000169 000174 000183 000190 000194 000195 000198 '
        '000201 000202 000203 000207 000209 000212 000217 000223 000226 000229 000233 000234 000235 000236 000237 000238').split()
MAX_ROUNDS, MAX_STALLS, MAX_QUEUE_ROUNDS, MAX_JOBS = 8, 2, 6, 8
RESUBMIT = {'FAILED', 'DEADLINE', 'TIMEOUT', 'NODE_FAIL', 'CANCELLED', 'OUT_OF_MEMORY', 'PREEMPTED', 'BOOT_FAIL'}
NEXT_STAGE = 'none: the stages asked for are done (report the validation comparison)'


def log(msg):
    print(f'{datetime.now().isoformat(timespec="seconds")} {msg}', flush=True)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)


def status(**kw):
    STATE.mkdir(parents=True, exist_ok=True)
    tmp = STATE / f'status.json.tmp{os.getpid()}'
    tmp.write_text(json.dumps(dict(time=datetime.now().isoformat(timespec='seconds'), pid=os.getpid(), **kw), indent=1) + '\n')
    os.replace(tmp, STATE / 'status.json')


def job_state(jid):
    """Final state: the controller's record first (sacct can lag a few seconds behind the end of sbatch --wait)."""
    sc = run(['scontrol', 'show', 'job', str(jid), '-o']).stdout
    st = re.search(r'JobState=(\S+)', sc)
    if st and st.group(1) not in ('PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING'):
        rt = re.search(r'RunTime=(\S+)', sc)
        return st.group(1), rt.group(1) if rt else ''
    out = run(['sacct', '-X', '-n', '-P', '-j', str(jid), '-o', 'State,Elapsed']).stdout.strip().splitlines()
    if not out:
        return 'UNKNOWN', ''
    state, elapsed = (out[0].split('|') + [''])[:2]
    return state.split()[0], elapsed  # 'CANCELLED by 123' -> 'CANCELLED'


def error_tail(name, jid, n=8):
    f = LOGS / f'{name}-{jid}.err'
    if not f.exists():
        return ''
    skip = ('_virtualenv', 'ModuleNotFound', 'Error processing', 'TripleDES', 'Blowfish', 'torchvision', 'warn(', 'Loading',
            'requirement', 'gcc', 'sox', 'huggingface')
    lines = [x for x in f.read_text(errors='replace').splitlines() if x.strip() and not any(s in x for s in skip)]
    return '\n'.join('    ' + x for x in lines[-n:])


def submit_all(jobs):
    """jobs: (name, kind, budget minutes, sbatch args). All submitted at once with --wait; returns [(name, id, state)]."""
    procs = []
    for name, kind, budget, args in jobs:
        extra = ['--partition=prepost,cpu_p1'] if kind == 'cpu' else []
        cmd = ['sbatch', '--wait', '--parsable', f'--job-name={name}', f'--deadline=now+{budget}minutes', *extra,
               f'--output={LOGS}/%x-%j.out', f'--error={LOGS}/%x-%j.err', *args]
        procs.append((name, subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
        log(f'submitted {name} ({kind}, deadline now+{budget} min): {" ".join(args)[:260]}')
    res = []
    for name, p in procs:  # each wait is a blocking wait on sbatch --wait: returns when Slurm ends the job
        out, err = p.communicate()
        jid = out.strip().split(';')[0].splitlines()[0] if out.strip() else ''
        state, elapsed = job_state(jid) if jid else ('NOT_SUBMITTED', '')
        log(f'{name}: job {jid or "-"} {state} ({elapsed})' + (f' sbatch: {err.strip()[-300:]}' if not jid else ''))
        res.append((name, jid, state))
    return res


def adopt(prefixes):
    """Wait for jobs of this stage that are already queued or running (an earlier watcher's), without duplicating them."""
    out = run(['squeue', '-u', os.environ['USER'], '-h', '-o', '%i|%j|%T']).stdout.strip().splitlines()
    ids = [line.split('|')[0] for line in out if any(line.split('|')[1].startswith(p) for p in prefixes)]
    if not ids:
        return
    log(f'adopting {len(ids)} running / queued jobs of this stage: {" ".join(ids)}; waiting for them to end')
    for _ in range(3):
        r = submit_all([('fh-wait', 'cpu', 1440, ['--account=vnc@cpu', '--ntasks=1', '--cpus-per-task=1', '--time=00:05:00',
                                                  f'--dependency=afterany:{":".join(ids)}', '--wrap=true'])])
        if r[0][2] == 'COMPLETED':
            return
    raise SystemExit('could not wait for the adopted jobs (waiter job failed 3 times)')


def chunks(units, max_jobs, max_per_job):
    n = max(1, min(max_jobs, math.ceil(len(units) / max_per_job), len(units)))
    k = math.ceil(len(units) / n)
    return [units[i:i + k] for i in range(0, len(units), k)]


def walltime(minutes):
    m = int(math.ceil(minutes))
    return f'--time={m // 60:02d}:{m % 60:02d}:00'


# ---------------------------------------------------------------------------------------------------------- parts
def rows_done(root, p):
    m = root / 'overlap' / 'meta' / f'{p}.json'
    pk = root / 'overlap' / f'{p}-node0.2.pkl'
    if not (m.is_file() and not m.is_symlink() and pk.is_file() and pk.stat().st_size > 0):
        return False  # the predictor writes the rows atomically, then the meta file: meta present = rows complete
    try:
        return 0.2 in json.loads(m.read_text())['node_thresholds']
    except Exception:
        return False


def map_done(root, p):
    f = root / f'{p}-centreline.npz'
    if not f.is_file() or f.is_symlink():
        return False
    try:
        with zipfile.ZipFile(f) as z:
            return 'prob_u8.npy' in z.namelist() and z.testzip() is None
    except Exception:
        return False


def rows_jobs(prefix, root, units, scale):
    out = []
    for k, ch in enumerate(chunks(units, 4, 12)):
        t = (len(ch) * 4.5 * 1.3 + 8) * scale  # 4.5 min per volume = the largest volume seen (000099, 892x892x646)
        out.append((f'{prefix}-{k}', 'gpu', int(t) + 240, [walltime(t), 'cluster/jean_zay/predict_volume_grid_gpu.slurm', E, RUN,
                    '--split', 'train', '--patients', *ch, '--grids', 'overlap', *DEC, '--out', str(root)]))
    return out


def maps_jobs(prefix, root, units, scale):
    out = []
    for k, ch in enumerate(chunks(units, 4, 12)):
        t = (len(ch) * 4.5 * 1.3 + 8) * scale  # 000099: 232 s fuse + loading
        out.append((f'{prefix}-{k}', 'gpu', int(t) + 240, [walltime(t), 'cluster/jean_zay/direction1_gpu.slurm', E, RUN,
                    '--split', 'train', '--patients', *ch, '--maps-only', '--out', str(root)]))
    return out


def extract_done(root, p):
    f = root / f'{p}.npz'
    try:
        with zipfile.ZipFile(f) as z:
            return {'edge_x.npy', 'pair_x.npy', 'on_x.npy', 'pair_y.npy'} <= set(z.namelist())
    except Exception:
        return False


def extract_jobs(prefix, split, rows, maps, out, units, scale, per_job=24, cpus=40):
    jobs = []
    for k, ch in enumerate(chunks(units, 4, per_job)):
        t = (math.ceil(len(ch) / (cpus // 2)) * 12 * 1.3 + 10) * scale  # ~12 min per volume per worker (estimate; smoke measures it)
        jobs.append((f'{prefix}-{k}', 'cpu', int(t) + 180, [walltime(t), f'--cpus-per-task={cpus}', 'cluster/jean_zay/fusion_head_extract_cpu.slurm',
                     '--rows', str(rows), '--maps', str(maps), '--split', split, '--out', str(out), '--patients', *ch]))
    return jobs


HOLD = '000080 000082 000090 000091 000092 000096'.split()
SELECT_OUT = LOGS.parent / 'select_fusion_head_20261202.json'
D1_SELECT = LOGS.parent / 'select_d1_traced_20261202.json'


def train_done(_):
    pr = FH / 'train' / 'pred'
    return (FH / 'train' / 'train_log.json').is_file() and all((pr / 'train' / f'{p}.npz').is_file() for p in HOLD) \
        and all((pr / 'val' / f'{p}.npz').is_file() for p in VAL)


def train_jobs(units, scale):
    t = 40 * scale
    return [('fh-train', 'gpu', int(t) + 240, [walltime(t), 'cluster/jean_zay/fusion_head_train_gpu.slurm', '--data', str(FH / 'extract'),
                                                '--out', str(FH / 'train')])]


def select_done(_):
    return SELECT_OUT.is_file()


def select_jobs(units, scale):
    t = 75 * scale
    return [('fh-select', 'cpu', int(t) + 180, [walltime(t), '--cpus-per-task=40', 'cluster/jean_zay/fusion_head_select_cpu.slurm',
                                                 '--rows-train', str(T72), '--rows-val', str(VROWS), '--data', str(FH / 'extract'),
                                                 '--pred', str(FH / 'train' / 'pred'), '--vs', str(D1_SELECT), '--out', str(SELECT_OUT)])]


FH2 = ST / 'fusion_head_v2_20261203'
SELECT2_OUT = LOGS.parent / 'select_fusion_head_v2_20261203.json'


def feat_done(root, p):
    try:
        with zipfile.ZipFile(root / f'{p}.npz') as z:
            return {'node_feat.npy', 'edge_feat.npy', 'edge_ab.npy', 'check.npy'} <= set(z.namelist())
    except Exception:
        return False


def feat_jobs(prefix, split, rows, out, units, scale, per_job=18):
    jobs = []
    for k, ch in enumerate(chunks(units, 4, per_job)):
        t = (len(ch) * 2.0 * 1.3 + 10) * scale  # ~2 min per volume (estimate: load + one plain forward per window; smoke measures it)
        jobs.append((f'{prefix}-{k}', 'gpu', int(t) + 240, [walltime(t), 'cluster/jean_zay/fusion_head_feat_gpu.slurm', '--rows', str(rows),
                     '--split', split, '--out', str(out), '--data', str(FH / 'extract'), '--patients', *ch]))
    return jobs


def train2_done(_):
    pr = FH2 / 'train' / 'pred'
    return (FH2 / 'train' / 'train_log.json').is_file() and all((pr / 'train' / f'{p}.npz').is_file() for p in HOLD) \
        and all((pr / 'val' / f'{p}.npz').is_file() for p in VAL)


def train2_jobs(units, scale):
    t = 40 * scale
    return [('fh-train2', 'gpu', int(t) + 240, [walltime(t), 'cluster/jean_zay/fusion_head_train_gpu.slurm', '--data', str(FH / 'extract'),
                                                 '--feat', str(FH2 / 'feat'), '--edge-width', '256', '--out', str(FH2 / 'train')])]


def select2_done(_):
    return SELECT2_OUT.is_file()


def select2_jobs(units, scale):
    t = 75 * scale
    return [('fh-select2', 'cpu', int(t) + 180, [walltime(t), '--cpus-per-task=40', 'cluster/jean_zay/fusion_head_select_cpu.slurm',
                                                  '--rows-train', str(T72), '--rows-val', str(VROWS), '--data', str(FH / 'extract'),
                                                  '--pred', str(FH2 / 'train' / 'pred'), '--vs', str(D1_SELECT), '--prev', str(SELECT_OUT),
                                                  '--name', 'fusion_head_v2', '--out', str(SELECT2_OUT)])]


class Part:
    def __init__(self, name, units, done, jobs):
        self.name, self.units, self.done, self.jobs = name, units, done, jobs

    def missing(self):
        return [u for u in self.units if not self.done(u)]


STAGES = {
    'smoke': (['fh-smoke'], [
        Part('smoke-rows', REST[:1], lambda p: rows_done(SMOKE / 'rows', p), lambda u, s: rows_jobs('fh-smoke-rows', SMOKE / 'rows', u, s)),
        Part('smoke-maps', REST[:1], lambda p: map_done(SMOKE / 'maps', p), lambda u, s: maps_jobs('fh-smoke-maps', SMOKE / 'maps', u, s)),
    ]),
    'decode': (['fh-rows', 'fh-maps'], [
        Part('rows', REST, lambda p: rows_done(T72, p), lambda u, s: rows_jobs('fh-rows', T72, u, s)),
        Part('maps', REST, lambda p: map_done(MAPS, p), lambda u, s: maps_jobs('fh-maps', MAPS, u, s)),
    ]),
    'extract-smoke': (['fh-xsmoke'], [
        Part('extract-smoke', ['000080'], lambda p: extract_done(FH / 'smoke' / 'train', p),
             lambda u, s: extract_jobs('fh-xsmoke', 'train', T72, MAPS, FH / 'smoke', u, s, per_job=1, cpus=8)),
    ]),
    'extract': (['fh-xtrain', 'fh-xval'], [
        Part('extract-train', FIT24 + REST, lambda p: extract_done(FH / 'extract' / 'train', p),
             lambda u, s: extract_jobs('fh-xtrain', 'train', T72, MAPS, FH / 'extract', u, s)),
        Part('extract-val', VAL, lambda p: extract_done(FH / 'extract' / 'val', p),
             lambda u, s: extract_jobs('fh-xval', 'val', VROWS, VMAPS, FH / 'extract', u, s, cpus=16)),
    ]),
    'train': (['fh-train'], [Part('train', ['heads'], train_done, train_jobs)]),
    'select': (['fh-select'], [Part('select', ['thresholds+validation'], select_done, select_jobs)]),
    'feat-smoke': (['fh-fsmoke'], [
        Part('feat-smoke', ['000080'], lambda p: feat_done(FH2 / 'smoke' / 'train', p),
             lambda u, s: feat_jobs('fh-fsmoke', 'train', T72, FH2 / 'smoke', u, s, per_job=1)),
    ]),
    'feat': (['fh-feat'], [
        Part('feat-train', FIT24 + REST, lambda p: feat_done(FH2 / 'feat' / 'train', p),
             lambda u, s: feat_jobs('fh-feat-train', 'train', T72, FH2 / 'feat', u, s)),
        Part('feat-val', VAL, lambda p: feat_done(FH2 / 'feat' / 'val', p),
             lambda u, s: feat_jobs('fh-feat-val', 'val', VROWS, FH2 / 'feat', u, s)),
    ]),
    'train2': (['fh-train2'], [Part('train2', ['heads v2'], train2_done, train2_jobs)]),
    'select2': (['fh-select2'], [Part('select2', ['thresholds+validation v2'], select2_done, select2_jobs)]),
}


def run_stage(name):
    prefixes, parts = STAGES[name]
    adopt(prefixes)
    scale, stalls, queue_rounds = 1.0, 0, 0
    for rnd in range(1, MAX_ROUNDS + 1):
        miss = {p.name: p.missing() for p in parts}
        left = sum(len(v) for v in miss.values())
        status(stage=name, round=rnd, missing={k: len(v) for k, v in miss.items()}, scale=scale, stalls=stalls)
        if not left:
            log(f'STAGE {name} DONE')
            return True
        if (STATE / 'STOP').exists():
            log(f'STOP file present: not submitting round {rnd} of {name}')
            return False
        log(f'stage {name} round {rnd}: missing ' + ', '.join(f'{k} {len(v)}' for k, v in miss.items()))
        jobs = [j for p in parts if miss[p.name] for j in p.jobs(miss[p.name], scale)][:MAX_JOBS]
        res = submit_all(jobs)
        after = sum(len(p.missing()) for p in parts)
        states = [s for _, _, s in res]
        bad = [(n, j, s) for n, j, s in res if s != 'COMPLETED']
        for n, j, s in bad:
            if s != 'DEADLINE':
                tail = error_tail(n, j)
                log(f'{n} job {j} {s}' + (f', last error lines:\n{tail}' if tail else ''))
        if 'TIMEOUT' in states:
            scale *= 1.5
            log(f'a job hit its walltime: later walltimes x{scale:.2f}')
        if after < left:
            stalls = 0
        elif bad and all(s == 'DEADLINE' for _, _, s in bad):
            queue_rounds += 1
            log(f'no progress: jobs never scheduled before their deadline (queue), resubmitting ({queue_rounds}/{MAX_QUEUE_ROUNDS})')
            if queue_rounds >= MAX_QUEUE_ROUNDS:
                log(f'STAGE {name} STOPPED: never scheduled in {queue_rounds} rounds')
                return False
        elif bad:
            stalls += 1
            if stalls >= MAX_STALLS:
                log(f'STAGE {name} STOPPED: {stalls} rounds of failures without progress (likely a code bug; see the error lines above)')
                return False
        elif after >= left:
            log(f'STAGE {name} STOPPED: all jobs COMPLETED but {after} units still missing (output check or job arguments wrong)')
            return False
    log(f'STAGE {name} STOPPED: {MAX_ROUNDS} rounds used')
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lock', type=Path, required=True)
    ap.add_argument('--stages', nargs='+', default=list(STAGES))
    a = ap.parse_args()
    lock = open(a.lock, 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'another supervisor holds {a.lock}')
    STATE.mkdir(parents=True, exist_ok=True)
    log(f'supervisor pid {os.getpid()} on {os.uname().nodename}: stages {a.stages}; state {STATE}')
    for s in a.stages:
        if not run_stage(s):
            status(stage=s, result='STOPPED')
            log(f'SUPERVISOR END: stage {s} stopped (see above)')
            return 1
    status(stage=a.stages[-1], result='ALL DONE', next=NEXT_STAGE)
    log(f'SUPERVISOR END: all known stages done; next: {NEXT_STAGE}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
