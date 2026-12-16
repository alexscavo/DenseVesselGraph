#!/usr/bin/env bash
# Track A: T3 scale augmentation {0.71, 1.0, 1.41} + --flip + --intensity-aug on PARSE and IXI (12 Dec 2026).
# Both arms trained from scratch with --sigma-radius-scale 0.5 --flip --intensity-aug, Stage 2 --radius-controls 6 --radius-weight 1.0,
# unet_wide, seed 364505, 60k + 7.5k updates; decoded with --save-radius --bidirectional-edges.
#
# usage (repo root):
#   t3_aug_20261212.sh smoke              IXI-t3-aug, 200+200 updates + 1 val vol decode (--check --save-radius --bidirectional-edges)
#   t3_aug_20261212.sh full               PARSE t3_aug + IXI t3_aug + baseline robustness/transfer decodes + t3-eval CPU job
#   t3_aug_20261212.sh eval J1 J2 J3 J4   submit only the t3-eval CPU job after decode job IDs
set -euo pipefail
cd "$(dirname "$0")/../.."

O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
PDEC="$SCRATCH/experiments/gnbm/t3_aug_20261212/parse_decode"
IDEC="$SCRATCH/experiments/gnbm/t3_aug_20261212/ixi_decode"
W=experiments/t3_aug_20261212; L="$W/logs"; mkdir -p "$L"

submit_eval() {
  local dep="$1"
  local ev
  ev=$(sbatch --parsable --job-name=t3-eval --dependency=afterok:$dep --account=vnc@cpu --partition=cpu_p1 \
        --ntasks=1 --cpus-per-task=20 --hint=nomultithread --time=02:00:00 \
        --output=$L/%x-%j.out --error=$L/%x-%j.err --wrap 'set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap "rm -rf -- $JOBSCRATCH" EXIT
source cluster/jean_zay/env.sh
mkdir -p $SCRATCH/tmp/t3e-$SLURM_JOB_ID; export TMPDIR=$SCRATCH/tmp/t3e-$SLURM_JOB_ID
PY="$(python -c "import sys; print(sys.base_prefix)")/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
$PY -u scripts/t3_aug_eval_20261212.py \
  --parse-sig-rob '"$PDEC"'/sig \
  --parse-t3 '"$PDEC"'/t3_aug \
  --parse-t3-071 '"$PDEC"'/t3_aug/gate_071 \
  --ixi-t3 '"$IDEC"'/t3_aug \
  --tb-iso-sig '"$IDEC"'/topbrain_iso_sig \
  --tb-t3 '"$IDEC"'/topbrain_t3_aug \
  --out '"$W"'/t3_aug_eval_20261212.json')
  echo "$(date -Is) eval: $ev (afterok:$dep)" | tee -a "$W/jobs.txt"
  echo "eval job: $ev"
}

case "${1:?smoke|full|eval}" in
  smoke)
    E=IXI-t3-aug
    python3 -c "import json,sys; sys.exit(0 if '$E' in json.load(open('experiments/multidataset_continuous/plan.json'))['datasets'] else 1)" \
      || { echo "plan entry $E missing" >&2; exit 3; }
    s1=spline6_unet_wide_t3_aug_smoke_r1212
    s2=traced_unet_wide_t3_aug_smoke_r1212
    sdec="$IDEC/t3_aug_smoke"
    for r in "$O/$E/$s1" "$O/$E/$s2" "$sdec"; do
      [ -e "$r" ] && { echo "exists, not overwriting: $r" >&2; exit 3; }
    done
    t1=${T1:-00:30:00}; t2=${T2:-00:40:00}; t3=${T3:-00:25:00}
    j1=$(sbatch --parsable --job-name=t3s1-smoke --time=$t1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
          cluster/jean_zay/dense_graph.slurm "$E" --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 \
          --seed 364505 --sigma-radius-scale 0.5 --flip --intensity-aug --run-name "$s1" --updates 200 --eval-every 100 --eval-at-start --smoke)
    j2=$(sbatch --parsable --job-name=t3s2-smoke --time=$t2 --dependency=afterok:$j1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
          cluster/jean_zay/pu_stage2_20261126.slurm "$E" "$s1" "$s2" --radius-controls 6 --radius-weight 1.0 \
          --sigma-radius-scale 0.5 --flip --intensity-aug --smoke --updates 200 --eval-every 100)
    j3=$(sbatch --parsable --job-name=t3dec-smoke --time=$t3 --dependency=afterok:$j2 --output=$L/%x-%j.out --error=$L/%x-%j.err \
          cluster/jean_zay/t3_ixi_decode_gpu.slurm smoke "$E" "$s2" "$sdec")
    echo "$(date -Is) smoke IXI-t3-aug: stage1 $j1 -> stage2 $j2 -> decode $j3" | tee -a "$W/jobs.txt"
    echo "smoke jobs: $j1 $j2 $j3"
    ;;
  full)
    for E in PARSE-t3-aug IXI-t3-aug; do
      python3 -c "import json,sys; sys.exit(0 if '$E' in json.load(open('experiments/multidataset_continuous/plan.json'))['datasets'] else 1)" \
        || { echo "plan entry $E missing" >&2; exit 3; }
    done
    t1p=${T1P:?set T1P}; t2p=${T2P:?set T2P}; t3pm=${T3PM:?set T3PM}; t3p071=${T3P071:?set T3P071}
    t1i=${T1I:?set T1I}; t2i=${T2I:?set T2I}; t3i=${T3I:?set T3I}
    tsig=${TSIG:-03:30:00}; tisotb=${TISOTB:-00:50:00}

    ps1=spline6_unet_wide_t3_aug_r1212; ps2=traced_unet_wide_t3_aug_r1212
    is1=spline6_unet_wide_t3_aug_r1212; is2=traced_unet_wide_t3_aug_r1212
    for r in "$O/PARSE-t3-aug/$ps1" "$O/PARSE-t3-aug/$ps2" "$O/PARSE-simp2/$ps2" "$O/IXI-t3-aug/$is1" "$O/IXI-t3-aug/$is2" \
             "$PDEC/t3_aug" "$PDEC/sig" "$IDEC/t3_aug" "$IDEC/topbrain_t3_aug" "$IDEC/topbrain_iso_sig"; do
      { [ -e "$r" ] || [ -L "$r" ]; } && { echo "exists, not overwriting: $r" >&2; exit 3; }
    done

    # Create symlink before dependent decode jobs launch concurrently
    ln -s "$O/PARSE-t3-aug/$ps2" "$O/PARSE-simp2/$ps2"

    # 1. PARSE t3_aug chain: Stage 1 -> Stage 2 -> (val+gate10+gate141 decode || gate071 decode)
    jp1=$(sbatch --parsable --job-name=t3p-s1 --time=$t1p --output=$L/%x-%j.out --error=$L/%x-%j.err \
           cluster/jean_zay/dense_graph.slurm PARSE-t3-aug --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 \
           --seed 364505 --sigma-radius-scale 0.5 --flip --intensity-aug --run-name "$ps1" --updates 60000 --eval-every 10000)
    jp2=$(sbatch --parsable --job-name=t3p-s2 --time=$t2p --dependency=afterok:$jp1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
           cluster/jean_zay/pu_stage2_20261126.slurm PARSE-t3-aug "$ps1" "$ps2" --radius-controls 6 --radius-weight 1.0 \
           --sigma-radius-scale 0.5 --flip --intensity-aug)
    jp_dec=$(sbatch --parsable --job-name=t3p-dec --time=$t3pm --dependency=afterok:$jp2 --output=$L/%x-%j.out --error=$L/%x-%j.err \
              cluster/jean_zay/t3_parse_decode_gpu.slurm main PARSE-t3-aug "$ps2" "$PDEC/t3_aug")
    jp_071=$(sbatch --parsable --job-name=t3p-dec071 --time=$t3p071 --dependency=afterok:$jp2 --output=$L/%x-%j.out --error=$L/%x-%j.err \
              cluster/jean_zay/t3_parse_decode_gpu.slurm gate071 PARSE-t3-aug "$ps2" "$PDEC/t3_aug")

    # 2. Existing PARSE sig decode on 0.71x & 1.41x gate volumes (bidir)
    jsig=$(sbatch --parsable --job-name=t3sig-rob --time=$tsig --output=$L/%x-%j.out --error=$L/%x-%j.err \
            cluster/jean_zay/t3_parse_decode_gpu.slurm sig_rob traced_unet_wide_t2_sig_r1210 "$PDEC/sig")

    # 3. IXI t3_aug chain: Stage 1 -> Stage 2 -> decode (val + train16 + TopBrain native/0332/0469)
    ji1=$(sbatch --parsable --job-name=t3i-s1 --time=$t1i --output=$L/%x-%j.out --error=$L/%x-%j.err \
           cluster/jean_zay/dense_graph.slurm IXI-t3-aug --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 \
           --seed 364505 --sigma-radius-scale 0.5 --flip --intensity-aug --run-name "$is1" --updates 60000 --eval-every 10000)
    ji2=$(sbatch --parsable --job-name=t3i-s2 --time=$t2i --dependency=afterok:$ji1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
           cluster/jean_zay/pu_stage2_20261126.slurm IXI-t3-aug "$is1" "$is2" --radius-controls 6 --radius-weight 1.0 \
           --sigma-radius-scale 0.5 --flip --intensity-aug)
    ji_dec=$(sbatch --parsable --job-name=t3i-dec --time=$t3i --dependency=afterok:$ji2 --output=$L/%x-%j.out --error=$L/%x-%j.err \
              cluster/jean_zay/t3_ixi_decode_gpu.slurm full IXI-t3-aug "$is2" "$IDEC/t3_aug" "$IDEC/topbrain_t3_aug")

    # 4. Existing IXI iso_sig decode on TopBrain MRA (native/0332/0469, bidir)
    jisig=$(sbatch --parsable --job-name=t3iso-tb --time=$tisotb --output=$L/%x-%j.out --error=$L/%x-%j.err \
             cluster/jean_zay/t3_ixi_decode_gpu.slurm iso_sig_tb IXI-t1-iso0469 traced_unet_wide_t1_iso_sig_r1211 "$IDEC/topbrain_iso_sig")

    echo "$(date -Is) full PARSE t3_aug: s1=$jp1 s2=$jp2 dec=$jp_dec dec071=$jp_071 | PARSE sig_rob=$jsig" | tee -a "$W/jobs.txt"
    echo "$(date -Is) full IXI t3_aug: s1=$ji1 s2=$ji2 dec=$ji_dec | IXI iso_sig_tb=$jisig" | tee -a "$W/jobs.txt"
    submit_eval "$jp_dec:$jp_071:$jsig:$ji_dec:$jisig"
    ;;
  eval)
    shift; [ $# -ge 1 ] || { echo "eval needs decode job ids" >&2; exit 2; }
    dep=$(IFS=:; echo "$*")
    submit_eval "$dep"
    ;;
  *)
    echo "usage: smoke|full|eval" >&2; exit 2 ;;
esac
