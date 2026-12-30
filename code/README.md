# Code map (P14 / RCCR)

Scripts are the exact files used for the paper; they expect the cached features in
`results/`-adjacent form as produced by the extraction scripts below. All paths in the
scripts are relative to the author's experiment directory; adjust as needed.

## Feature extraction
- `flickr_clip.py` — CLIP ViT-B/32 test features (1,000 images, 5,000 captions)
- `flickr_val_clip.py` — CLIP ViT-B/32 validation features (1,014 images, 5,070 captions)
- `flickr_clip_L14.py` — CLIP ViT-L/14 validation and test features
- `coco_clip.py` — MS-COCO val2014 sampling (RandomState(0) permutation) and features
- `blip_feats.py` — BLIP ITC embeddings for Flickr30K val/test

## Main evaluation
- `run_p14_p20.py` — validation/test RCCR grids, bootstrap CIs, RCCR/CSLS error statistics
- `extra_p14_p20.py` — Inverted Softmax sweep, beta grid
- `extra_appendices.py` — per-direction temperature selection, qualitative examples, beta>1 grid, timing
- `eval_L14.py` — second-encoder check (CLIP ViT-L/14)
- `coco_eval.py` — MS-COCO replication (selection, test evaluation, bootstrap, McNemar, fix/break, half-query)

## Trained-retriever check (BLIP)
- `blip_eval.py`, `blip_itm.py`, `blip_itm2.py`, `blip_itm_final.py`, `blip_stack.py` — ITM rerank and group-term stacking experiments

## Revision-5 statistics (current numbers in the paper)
- `p14_rev5_experiments.py`, `p14_rev5b_experiments.py` — rev-5 experiment driver
- `p14_rev5_ci1000.py` — 1,000-resample paired image-level bootstrap
- `p14_rev5_coco_ext_stats.py` — COCO extended-grid statistics
- `p14_rev5c_tables.py`, `p14_rev5_finalnums.py`, `p14_rev5_stats.py` — table assembly and final numbers
- `p14_rev5_halfq.py` — half-query stress test

## Figures
- `make_p14_v5_figs.py` — main-paper figures (v5/v6)
- `make_appendix_figs.py` — appendix figures

Results are in `../results/p14_*.json`.
