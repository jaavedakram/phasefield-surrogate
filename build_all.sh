#!/usr/bin/env bash
# Rebuild everything behind cg/cg4_u50f.pt and cg/cg4_u100f.pt from nothing: solver data, the
# five training rounds (b -> c -> d -> e -> f), and the test sets. Each generator skips runs that
# already exist and each training step skips a model that is already there, so the script can be
# rerun after an interruption. Times are for a GTX 1050 Ti (4 GB); about 30 hours in all.
# Logs go to output/build/.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD; LOG=$ROOT/output/build; mkdir -p "$LOG"
say() { echo "$(date '+%F %T')  $*" | tee -a "$LOG/progress.log"; }
run() { local name=$1 dir=$2; shift 2; say "start $name"; ( cd "$ROOT/$dir" && uv run python "$@" ) > "$LOG/$name.log" 2>&1; say "done  $name"; }
train() { local out=$1; shift; [ -f "cg/$out" ] && { say "skip  $out (exists)"; return; }; run "train_${out%.pt}" cg "$@" --out "$out"; }
links() { mkdir -p "$2"; for f in "$1"/*.npz; do ln -sf "$(realpath "$f")" "$2/$(basename "$f")"; done; }

# ---- 1. data: single- and multi-grain phase-field runs on 600 x 600, coarsened 4x (data_cg4) ----
run pf_single pf generate.py --u32 --omegas 0.35 0.375 0.4 0.425 0.45 --every 10 --out ../data_pf32
run pf_multi  pf generate_multi.py --u32 --out ../data_pf_multi32
run coarsen   cg coarsen.py
run sparse_dense cg gen_train.py --groups sparse dense   # sparse (2-6) and dense grains, Omega 0.35-0.45

# ---- 2. b: from scratch (U-Net width 32, depth 6; growth reach 3 / 5 coarse cells) ----
B="--width 32 --depth 6 --iters 16000 --unroll 6"
train cg4_u50b.pt  train.py $B --reach 3 --stride 5
train cg4_u100b.pt train.py $B --reach 5 --stride 10

# ---- 3. c: meeting grains (crowds, rows), fs loss weighted on gaps ----
run crowd_rows cg gen_train.py --groups crowd rows
C="--iters 6000 --warmup 0 --lr 2e-4 --unroll 6 --gapw 4"
train cg4_u50c.pt  train.py $C --stride 5  --init cg4_u50b.pt
train cg4_u100c.pt train.py $C --stride 10 --init cg4_u100b.pt

# ---- 4. d, e: high-Omega crowds and rows (data_cg4d), longer unrolls ----
run gen_d cg gen_train.py --groups crowdh rowsh
links data_cg4 data_cg4d
D="--data ../data_cg4d --warmup 0 --lr 2e-4 --gapw 4 --ckpt"
train cg4_u50d.pt  train.py $D --iters 6000  --stride 5  --unroll 12 --init cg4_u50c.pt
train cg4_u100d.pt train.py $D --iters 6000  --stride 10 --unroll 10 --init cg4_u100c.pt
train cg4_u50e.pt  train.py $D --iters 12000 --stride 5  --unroll 12 --init cg4_u50d.pt
train cg4_u100e.pt train.py $D --iters 12000 --stride 10 --unroll 10 --init cg4_u100d.pt

# ---- 5. f: sparse (2-6) and dense grains at Omega 0.50-0.62 added (data_cg4h) ----
run gen_f cg gen_train.py --groups sparseh denseh
links data_cg4d data_cg4h
H="--data ../data_cg4h --warmup 0 --lr 2e-4 --gapw 4 --iters 12000 --ckpt"
train cg4_u50f.pt  train.py $H --stride 5  --unroll 12 --init cg4_u50e.pt
train cg4_u100f.pt train.py $H --stride 10 --unroll 10 --init cg4_u100e.pt

# ---- 6. test sets (2400 x 2400 fine, none of them in training) ----
run test_in   cg testset.py                                              # Omega 0.35-0.45, 15 runs
run test_ood  cg testset.py --omegas 0.20 0.25 0.30 0.50 0.55 0.60 --seeds 1 --dir data_cg4_ood
run test_vlow cg testset.py --omegas 0.05 0.10 0.15 --seeds 1 --dir data_cg4_vlow
run test_long cg testset.py --omegas 0.10 0.15 --grains 64 --seeds 1 --tend 15000 --dir data_cg4_vlow_long
run test_big  cg testset.py --n 4800 --grains 256 --spacing 200 --seeds 1 --omegas 0.40 0.15 --dir data_cg4_big

# ---- 7. zoom window check (multi09 is held out of training) ----
run zoom_check cg zoom_check.py --drive mixed --fig
say "ALL DONE"
