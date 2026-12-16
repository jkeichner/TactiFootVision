# Homography research: benchmark, hill climb and records

This branch holds the research behind the package's pitch homography: the benchmark that scored it, the hill climb that produced it, every scored record, and the comparison with published results. The conclusions are in `docs/research/homography-hill-climb.md` and ADR 0005 on `master`. This folder holds the evidence those documents cite.

The package code on this branch is `master` at `c2a9a4e`, after the line-network homography was merged (#54, #55). Only `experiments/` is added.

## Layout

- `homography_bench/`: the benchmark.
  - `METRICS.md`: the frozen protocol. It defines the metrics A1 to A9, B1, B2, C1 to C6, D1, D1b, D3, E, F1 to F3, G1, G2 and H1, their aggregation, the bootstrap and the decision rule.
  - `README.md`: how to run, score and compare a method, and how to add one.
  - `hbench/`: the harness and the methods. `methods/b0.py` is the keypoint baseline B0, `methods/joint.py` is the research estimator G, and `methods/package.py` holds the package rows P.
  - Scripts beside it: `run.py`, `score.py`, `compare.py`, `seeds.py`, `cost.py`, `tables.py`, `build_cache.py`, `decide.py`, `keyframes.py`, `check_b1.py`, `sanity.py`, `accept_cost.py`.
  - `results/<row>/<split>/metrics.{json,md}`: the scored record of each row and split, with per-clip values, aggregates and intervals. `results/<row>/cost_*.json` and `seeds.json` hold the cost and seed records.
  - `results/compare/`: the verdicts, `<cand>_vs_<base>[_heldout].{md,json}`.
  - `results/BASELINE.md` and `DECISIONS.md`: the baseline and the choices the protocol left open.
  - `results/FROZEN.json`: the frozen cut pairs and cost clips.
  - `tests/`: data-free tests of the evaluator, the comparison and the thread protocol.
- `homography_joint/`: the hill climb (approach C, the joint line fit) and the package's validation.
  - Reports: `REPORT.md` (sections 1 to 21), and the earlier rounds in `REPORT_round{1,2,3}.md`.
  - Rules, each written before the runs it governs: `FREEZE.md`, `HELDOUT.md`, `LEAKAGE_RULE.md`, `KF_RULE.md`, `GUARD_RULE.md` and `VIEW_RULE.md`.
  - `LITERATURE_COMPARE.md`: the comparison with KpSFR, Maglo et al. and PnLCalib on TS-WorldCup and WorldCup 2014.
  - `hjoint/`: the research line network, the solver and the data code.
  - Scripts: one per experiment, each with a docstring that gives its command line.
  - `results/`: the hill climb's own records, as JSON and markdown.
    - `results/ts_worldcup/`: TS-WorldCup (scores, cuts, per-row run summaries).
    - `results/literature/`: the literature comparison.
    - `results/signals/`: the commit IDs of the freeze and the held-out run.
  - `reference/`: third-party and earlier code kept for comparison (see Provenance).
  - `figures/pr/`: `FIGURES.md` (the selection rules, the picks and the numbers of the pull-request figures) and the two figures without footage, `per_clip_heldout.png` and `stability_heldout.png`. `pr_figures.py` draws them all.
  - `tests/`: data-free tests of the solver and the package adapter.

Paths inside the records are relative to the repository root, as on the original branch. `<store>`, `<storage>` and `<joint>` mean the storage folder below. `<checkout>` means the research checkout the data was read from.

## What runs against this branch's package

Checked here: every script compiles, every module imports (the literature code with `shapely`), `--help` works on the scripts with a command line, and both test suites pass (39 in `homography_bench/tests`, 31 in `homography_joint/tests`). No dataset, weights or GPU were needed for these checks. No scoring run was repeated.

```bash
uv run pytest -q experiments/homography_bench/tests experiments/homography_joint/tests
```

- **Runs as is:**
  - the harness (`run.py`, `score.py`, `compare.py`, `seeds.py`, `tables.py`);
  - the package rows P (`hbench/methods/package.py`), which call only the package API: `tv.pitch.HomographyEstimator`, `frame_homography` and `tv.pipeline.smooth_homographies`;
  - the research rows G and GK (`hbench/methods/joint.py` with `hjoint/`);
  - `ts_worldcup.py`;
  - `literature_compare.py` for P rows;
  - the analysis scripts of `homography_joint/`.

  `tv.pitch` here is identical to the research branch's last commit, `4578cd4`. At that code the four frozen rows were rerun on valid and calib-valid and equalled their records (`homography_joint/results/compare_runs_*_f6_a57c7ad.json`). Since then the pipeline has had review fixes. The adapter's tests pass on this package, but no row was rerun on this branch.
- **Needs `tactifoot-vision==0.3.0` (public commit `9c9deee`):** the keypoint baseline was removed from the package in #55, so the following need the older package:
  - the B0, B0-kp and B0-default rows (`hbench/methods/b0.py`);
  - the network cache (`build_cache.py` loads the `yolo_pose` keypoint model; every `run.py` reads this cache for the people boxes);
  - `cost.py` on B0;
  - `sanity.py`;
  - `check_b1.py --method B0`;
  - the B0 rows of `literature_compare.py`, which already take `--checkout <old checkout>` for that.

  Install 0.3.0 in a separate environment, or check out `v0.3.0` and put its `src` first on `PYTHONPATH`.
- **Retraining gives different weights.** `train_package.py` and `tv.train("lines", ...)` on this package render the training targets inside the unpadded image (`TARGET_VERSION = 2`, a fix made after the freeze). A retrain with the declared recipe (20 epochs, batch 12, lr 6e-4, seed 0, ResNet-18, stride 2, width 640) is therefore not bit-identical to the P-final weights.
- **Historical, kept as records; they do not run as is:**
  - `guard_evidence.py` imports `fit.inlier_share`, which left the package with the guard (`GUARD_RULE.md` part 3; `REPORT.md` 17.3). The guard rows (`P-final-guard`, `-strict`, `-g2`, `P-final-seed*-guard`, `-strict`) are still registered, but rerun now they give the no-guard result.
  - `reconstruct_samples.py` extracts the private freeze commit `a6a0f1d` with `git archive`. It also reads data from the original checkout path, which is part of the hashed sample list.
  - `build_dataset.py --freeze-rule` reads the label-rule tables from an earlier private research checkout. Without the flag, the script reads the frozen copies under `<joint>/data/label_rule/`, which are not published (see Data).
  - The records of the rows D, E, F, Fdev, J (except `J-oracle-lines`), L, `P-lines`, `P-lines-raw` and `P-lines-retrain` were made by the code of their own commits. Their method classes are not in this tree.
  - Commit IDs inside the records, such as `2fd6084`, `a57c7ad`, `ebd8de5` or `7fc7c9a`, belong to the private history (see Provenance). They do not resolve in this repository.
- **The GPU lock:**
  - `hjoint/gpu.py`, `gpu_job.py`, `train.py`, `train_package.py` and the `build_cache.py` docstring use `agent-state`, a local tool of the research machine for sharing its GPU. It is not part of this repository.
  - Run the wrapped command directly instead of through `gpu_job.py`.
  - `train.py` and `train_package.py` call `gpu.must_yield()` between epochs, which needs `agent-state`. Replace it with `lambda: False` to train elsewhere.

## Data and weights

Nothing derived from footage is in this branch: no frames, crops, videos, caches, per-frame arrays or weights. Each dataset below has its own licence and terms of use. Read them, and accept them where required, before you download anything. The SoccerNet data is distributed under SoccerNet's terms, and its broadcast videos need SoccerNet's NDA.

| Data | Used for | Where it comes from | Where the code looks |
|---|---|---|---|
| SoccerNet Game State Reconstruction (GSR), v1.3: train, valid, test, every frame | training (train), development (valid), the held-out run (test) | the SoccerNet downloader (`pip install SoccerNet`), the GSR task | `data/SoccerNetGS/{split}/SNGS-xxx/`; the full test split under `<store>/data/SoccerNetGS/test` |
| SoccerNet Camera Calibration 2023 (SN-Calib): train, valid, test | training (train), development (valid), the held-out run (test) | the SoccerNet downloader, the calibration task | `data/SoccerNetCalibration/{split}/` |
| SoccerNet GSR 2025 challenge split (36 unlabelled clips) | `GUARD_RULE.md` part 4 only | Hugging Face `SoccerNet/SN-GSR-2025`, `challenge.zip` | `<store>/external/gsr_challenge/challenge` |
| TS-WorldCup (Chu et al., 2022) | external check, literature comparison | `https://cgv.cs.nthu.edu.tw/KpSFR_data/TS-WorldCup.zip`, linked from `github.com/ericsujw/KpSFR` | `<store>/external/ts_worldcup/TS-WorldCup` |
| WorldCup 2014 (Homayounfar et al., CVPR 2017), test, 186 images | literature comparison | `https://nhoma.github.io/data/soccer_data.tar.gz` | `<store>/external/worldcup2014/` |
| SoccerNet `sn-calibration` evaluation code | one-off check of the B1 port (`check_b1.py --official`) | `github.com/SoccerNet/sn-calibration` | `<store>/external/sn-calibration` |

The archive hashes are recorded in:
- `homography_joint/results/ts_worldcup/data.json`;
- `homography_joint/results/literature/wc14_data.json`;
- the docstring of `gsr_challenge.py`.

The weights are not published. Their sha256 hashes and recipes are in `homography_joint/FREEZE.md`:
- the line network of P-final, trained through `tv.train` (`<joint>/package_runs/lines-r18s2w640/weights/final.pt`);
- G's weights (`<joint>/weights/r18s2w640.pt`);
- B0's keypoint model and the detector (`models/pitch_yolo11m_pose.pt` and `models/detector_yolo11l.pt`).

The storage folder:
- holds caches, runs, per-frame details, external datasets and weights;
- defaults to the research machine's `/mnt/storage/tactifoot_research/homography_bench`;
- moves to your own folder when you set both `HBENCH_STORAGE` (the benchmark) and `HJOINT_STORAGE` (the hill climb; set it to `$HBENCH_STORAGE/joint`, where the P rows look for their weights).

`data/` and `models/` are resolved from the repository root.

## Reproduce

Run these from the repository root with the data in place. The commands are those of `homography_bench/README.md`, `homography_joint/REPORT.md` section 2 and `LITERATURE_COMPARE.md` section 6, without the GPU lock.

```bash
E=experiments/homography_bench
J=experiments/homography_joint
export HBENCH_STORAGE=/path/to/storage HJOINT_STORAGE=/path/to/storage/joint

# 1. Caches of the people boxes and keypoints (GPU; needs tactifoot-vision 0.3.0 and B0's weights)
python $E/build_cache.py --split valid      # also test, calib-valid, calib-test

# 2. A row on each split, then its scores
uv run python $E/run.py --method P-final --split valid      # also calib-valid; test and calib-test only for the held-out run
uv run python $E/score.py --method P-final --split valid    # writes results/P-final/valid/metrics.{json,md}

# 3. The verdict against B0 (needs both rows scored; --held-out reads test and calib-test)
uv run python $E/compare.py B0 P-final --held-out

# 4. Cost and seeds
uv run python $J/cost_joint.py --method P-final --device gpu   # and --device cpu
uv run python $E/seeds.py --method P-final --workers 4

# 5. TS-WorldCup and the literature comparison (shapely is not a project dependency)
uv run python $J/ts_worldcup.py check
uv run python $J/ts_worldcup.py run P-final
uv run python $J/ts_worldcup.py score P-final
uv run --with shapely==2.0.7 python $J/literature_compare.py tswc
uv run --with shapely==2.0.7 python $J/literature_compare.py wc14-run P-final
uv run --with shapely==2.0.7 python $J/literature_compare.py wc14-score
uv run --with shapely==2.0.7 python $J/literature_compare.py table

# 6. The figures, from the saved runs
uv run python $J/pr_figures.py
```

`compare.py` reads per-frame details (`detail_*.npz` and `per_image.npz`) from `<store>/scores/`, which `score.py` writes. They are not published, so the comparisons cannot be recomputed from the committed `metrics.json` files alone.

Expected numbers (P-final against B0, the single held-out run; `homography_bench/results/compare/P-final_vs_B0_heldout.md`):

| Number (`final` track) | B0 | P-final |
|---|---|---|
| A2 AUC5 (GSR test) | 0.830 | 0.898 |
| A3 p90 position error, m (GSR test) | 2.921 | 1.102 |
| B1 line accuracy@5 (SN-Calib test) | 0.485 | 0.642 |
| D1b jitter p95, m (GSR test) | 0.185 | 0.039 |
| G1 cost, GPU p50, ms per frame | 84.6 | 6.16 |

The verdict is `beats_baseline = True`, and every guardrail holds. Over the 49 GSR test clips, `A1_success@0.5` is 0.696 and `A1_success@1` is 0.934 (`results/P-final/test/metrics.json`). The literature comparison is in `homography_joint/results/literature/table.md`. For example, on the TS-WorldCup test split P-final reaches IoU_part 98.6 / 98.9 % (mean / median) and IoU_whole 96.6 / 97.3 % on the `final` track.

## Provenance

- **The original history is private.**
  - The work was done on the local branch `research/homography-final`. Its 133 commits beyond `master`'s `9c9deee` are not published.
  - This branch is one snapshot of that branch's `experiments/` folder at commit `4578cd4`, with the changes listed below.
  - The commits that matter:
    - the code freeze, `2fd6084`;
    - the freeze record, `a6a0f1d`;
    - the held-out run, `54f7381`;
    - the evidence commit that the hill-climb document cites, `1492a5af7641`;
    - the literature comparison, `c2bff0c`;
    - the pull-request figures, `4578cd4`.
- **What was changed in the snapshot:**
  - removed: the footage images and `homography_bench/BRIEF.md` (see below);
  - replaced in `results/near_duplicates.json` and `results/leakage_heldout.json`: the absolute path of the research checkout, by `<checkout>/`;
  - replaced in `results/provenance_v2.json`: the absolute path of an earlier research checkout that held the label-rule tables, by `<xg-detector-checkout>/` (the tables are identified by their sha256);
  - replaced in five markdown records: the research machine's hostname, by "the GPU workstation";
  - added: `homography_joint/reference/LICENSE-KpSFR` and this README.

  Nothing else was edited. The other paths and commits inside the records are as they were written. Three absolute paths in the research machine's home folder remain, because they are part of what the code and records mean: the sample-list hashes include each image's absolute path (`results/samples_primary.json` `data_root` and `TRAINED_IN` in `reconstruct_samples.py`), and `build_dataset.py --freeze-rule` reads its source tables from one.
- **Removed and not published:**
  - every image that shows footage from the datasets above: in `figures/pr/`, `frames_heldout.jpg`, `known_limits.jpg`, `default_pipeline_demo.{jpg,webp}` and `stability_heldout.webp`; and `results/leakage_heldout.jpg`, `results/near_duplicates.jpg`, `results/ts_worldcup/conversion_check.jpg` and `results/literature/wc14_conversion_check.jpg`. The scripts that drew them are kept and redraw them from the data. The five pull-request figures in that list are published on `master` under `docs/media/homography/`, where `docs/research/homography-hill-climb.md` shows them.
  - `homography_bench/BRIEF.md`: the task brief of the agent that built the benchmark, with the research machine's operating instructions. The protocol it builds is `METRICS.md`.
- **Third-party code:**
  - `homography_joint/reference/kpsfr_metrics_3d4b796.py` is vendored from KpSFR (`github.com/ericsujw/KpSFR`, commit `3d4b7968e2ab34239bf4c175f17a29efa46a691f`, `metrics.py` and `utils.py`; Chu et al., CVPRW 2022). It is under the MIT licence, Copyright (c) 2022 Yen-Jui Chu. The licence is in `reference/LICENSE-KpSFR` and in the file's header, and the header lists the changes, none of which alter a computed value.
  - `homography_bench/hbench/lines.py` reimplements the line evaluation of SoccerNet's `sn-calibration` (`src/evaluate_camera.py`) for a homography: it follows the algorithm but does not copy the code. That repository has no licence file.
  - `reference/plainkf_676b12a.py` is this project's own code, from an earlier private research commit.
- **Licence:** everything else here is this repository's code and records, under its Apache-2.0 licence. The datasets and the published numbers quoted in `LITERATURE_COMPARE.md` belong to their authors.
