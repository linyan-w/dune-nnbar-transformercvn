# Training B of the DUNE n-nbar TransformerCVN

Configuration of the network used in the DUNE n-nbar technote (Sec. III.B, "training B"). The checkpoint selected
there is epoch index 19 (the end of the third cosine cycle).

| File | Content |
|---|---|
| `options_B.json` | options file of the training (differs from `option_files/example.json` of the dunereco toolkit only in `epochs` 20, `learning_rate_cycles` 3, `num_dataloader_workers` 8 and `training_file`) |
| `train_B.sh` | merge/shuffle of the training samples and the training command (fp16, 1 GPU, one validation per epoch) |
| `training_B_code.patch` | the change to the training code of KaiwenYu2001/dune-nnbar-transformercvn_v2 at 113ebdd that was used: the learning-rate schedule counts optimizer steps (gradient accumulation over 8 batches) and the top-5 checkpoints are saved every epoch |

## Code

The training ran with the network of
[KaiwenYu2001/dune-nnbar-transformercvn_v2](https://github.com/KaiwenYu2001/dune-nnbar-transformercvn_v2) at commit
113ebdd plus `training_B_code.patch`. The same code is in
[DUNE/dunereco](https://github.com/DUNE/dunereco) `dunereco/TransformerCVN/nnbar/training` since release
v10_32_00d01 (commit 23aa313), which is the reference. The code of this repository (`train.py`, `transformercvn/`)
is an older version and is not the one used for training B.

## Training sample (602,912 events after the analysis precut)

| Sample | Events | Stage-6 input on `/pnfs/dune/persistent/users/lwan/nnbar/` |
|---|---|---|
| atmospheric neutrinos, `fdhd_he_2026a` outside the evaluation files | 224,590 | `atm_train_he_2026a/h5/` (2 parts) |
| atmospheric neutrinos, `fdhd_he_2026a`, generator files paired with the ModBox variation | 182,940 | `atm_train_he_2026a_paired/h5/` (2 parts) |
| signal hA-LFG (new GENIE run 2000) | 97,409 | `nnbar_ha_lfg_train_bkgcfg/h5/` |
| signal hN-ESF (new GENIE run 2000) | 97,973 | `nnbar_hn_esf_train_bkgcfg/h5/` |

The background excludes the first 14,000 files of the reprocessing (the evaluation sample) and the 3,335 files
that share generator files with the detector-variation evaluation samples. The merged training file
(`training_B_nominal.h5`, 12.6 GB), the checkpoint, the options, the code patch and the TensorBoard log are kept in
`/pnfs/dune/persistent/users/lwan/nnbar/training_2026/` (`h5/` and `ckpt/`). Access dCache with xrootd
(`root://fndcadoor.fnal.gov:1094//pnfs/fnal.gov/usr/dune/persistent/users/lwan/nnbar/...`), not the NFS mount.

## Settings

As in `option_files/example.json` of the toolkit: DenseNet [3, 6, 12, 6, 3], growth rate 32, hidden dimension 128,
6 encoder layers, 8 heads, GELU, prong scalar features disabled; AdamW, peak learning rate 1e-4, L2 penalty
2.13e-5, gradient clip 43, focal loss (gamma 1, event/prong proportion 0.9), pixel noise 1e-3. Training B: batch 12
with gradient accumulation over 8 batches (96 events per optimizer step), fp16, one-epoch linear warm-up, 3 cosine
cycles with hard restarts over 20 epochs, 90/10 training/validation split of the shuffled file, checkpoint selection
on the validation n-nbar true-positive rate at a background false-positive rate of 0.054%. One NVIDIA RTX 3090.
