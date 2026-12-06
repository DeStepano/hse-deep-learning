# Kaggle artifacts

## Final public kernels

* `final_cpu/` — metadata and source for `lisalizka/hw1-edge-mtsc-final-cpu`
  (public, CPU). This is the canonical training run. It trains all models, saves
  EdgeMTSC-K13 checkpoints, and runs the checkpoint-verified SRP check.
* `final_smoke/` — metadata and smoke source for
  `lisalizka/hw1-edge-mtsc-final-smoke` (public, CPU).

The raw data are in `../data/`; the Kaggle dataset `lisalizka/hw1-edgemtsc-data`
is optional and may be private. The public kernel output and the repository are
the primary reproducibility path.

## Historical private kernels

`runner/` and `model_smoke/` are earlier private smoke/runner kernels kept only
for history. They are not the final links in the README. Old metadata for
`cpu-full`, `cpu-full2`, `cpu-smoke`, `final`, `full-smoke`, `corr-probe` and
`synth-probe` were removed to avoid confusion.

## Verify access

Open the two final URLs in a private browser window without Kaggle login. If a
link is not visible, make the corresponding kernel public in the Kaggle UI and
re-check; local metadata alone cannot change remote visibility.
