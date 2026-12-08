#!/bin/bash
# Training B of the DUNE n-nbar TransformerCVN (technote Sec. III.B): merge the sparsified training samples into one
# shuffled file and train. This is the command sequence that produced training_B_epoch19.ckpt (2026-11-12, one RTX 3090).
#
# Code: dunereco TransformerCVN/nnbar (release >= v10_32_00d01), i.e. the network of
# KaiwenYu2001/dune-nnbar-transformercvn_v2 at 113ebdd plus training_B_code.patch (dunereco commit 23aa313).
# Environment: dunereco TransformerCVN/nnbar/setup/setup_nnbar_cvn.sh --train.
#
# Usage: NNBAR=<dunereco>/dunereco/TransformerCVN/nnbar SPARSE=<dir with the six sparse files> OUT=<dir> bash train_B.sh
# The sparse inputs are the stage-7 outputs (sparsify_streaming.py --no-pad-last, analysis precut applied) of the
# stage-6 files listed in README.md.
set -euo pipefail
: "${NNBAR:?set NNBAR}" "${SPARSE:?set SPARSE}" "${OUT:?set OUT}"
HERE=$(cd "$(dirname "$0")" && pwd)
F=$OUT/training_B_nominal.h5
mkdir -p "$OUT"

# 1) event-level shuffle of all samples into one file (the trainer splits by row: first 90% training, last 10% validation)
python "$NNBAR/sparsify/merge_shuffle.py" "$F" --drop-group genie \
  "$SPARSE/atm_train_he_2026a_part1.sparse.h5:bkg_central_part1" \
  "$SPARSE/atm_train_he_2026a_part2.sparse.h5:bkg_central_part2" \
  "$SPARSE/atm_train_he_2026a_paired_part1.sparse.h5:bkg_paired_part1" \
  "$SPARSE/atm_train_he_2026a_paired_part2.sparse.h5:bkg_paired_part2" \
  "$SPARSE/ha_lfg_train_bkgcfg.sparse.h5:sig_ha_lfg" \
  "$SPARSE/hn_esf_train_bkgcfg.sparse.h5:sig_hn_esf"

# 2) one validation per epoch: --eval = training batches per epoch - 2 (602,912 events -> 45,216)
N=$(python -c "import h5py; print(h5py.File('$F','r')['event_target'].shape[0])")
EV=$(( N * 9 / 10 / 12 - 2 ))

# 3) train: fp16, batch 12 (options) with gradient accumulation over 8 batches (train.py), 20 epochs, 3 cosine cycles
cd "$NNBAR/training"
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512 PYTHONPATH=$PWD python train.py --options_file "$HERE/options_B.json" \
  --training_file "$F" --gpus 1 -fp16 --name training_B --log_dir "$OUT" --eval "$EV"
