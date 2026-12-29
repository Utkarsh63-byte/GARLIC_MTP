# GARLIC (AAAI-25) reproduction: code

Code for reproducing *GARLIC: GPT-Augmented Reinforcement Learning with Intelligent Control for Vehicle
Dispatching* (AAAI 2025, [arXiv:2408.10286](https://arxiv.org/abs/2408.10286)). The paper's data is not available,
so the code builds two datasets of its own:

- **Manhattan (semi-synthetic):** the real NYC yellow-taxi trips of Tue 24 Apr 2018, 17:00–21:00, with 350
  simulated drivers, their habits and GPS paths.
- **Hangzhou (fully synthetic):** 1,000 simulated cars over 30 days.

## Folders

| Folder | Contents |
|---|---|
| `code/GARLIC/` | The authors' code (commit `4fe6c03`) with our fixes. `evaluate.py` and `utils/repro_train.py` are new. |
| `code/fixes_patches/` | Each fix as a separate patch. The commit message of each patch gives the reason. |
| `tools/gen/` | Data generator (`simulate_fleet.py`) and realism checks (`check_realism.py`) |
| `tools/` | NYC trip selection, preprocessing, leakage tests, training jobs and result collection |
| `baselines/` | Runner for TD3+BC, CQL and DT (`run_baseline.py`), and their public code in `src/` |
| `data/` | The Manhattan dataset (`manhattan/raw/manhattan.sqlite`), the real NYC trip subset, the generator settings and the realism checks. Every column is described in `data/SYNTHESIZED_COLUMNS.md`. |
| `targets/` | Realism targets and where each one comes from |
| `runs/` | Logs and validation and test scores of every run. The exact commands are in `runs/jobs_*.txt`. |
| `checks/` | Leakage test results and diagnostics |
| `results/` | All scores (`summary.json`, `all_groups.csv`) and plots |
| `env_specs/` | Exact package lists of the three Python environments |

## How to run

Run every command from this folder. The scripts use the absolute path `/Users/utkarshpandey/Desktop/garlic_RL/repro_v2`
(the variable `R` near the top of each script). Change it to the location of this folder.

1. **Environments:** `zsh tools/setup_envs.sh` creates `envs/garlic` (Python 3.9, PyTorch 2.0 CPU), `envs/gdal`
   and `envs/tools` (Python 3.11).
2. **NYC trips:** download
   [yellow_tripdata_2018-04.parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2018-04.parquet)
   into `data/raw/nyc/` and check it against `data/raw/nyc/SHA256SUMS.txt`. The zone map is included. Then run
   `envs/tools/bin/python tools/nyc_select.py`.
3. **Generate the data** (seed 2018):
   ```
   envs/tools/bin/python tools/gen/simulate_fleet.py --city manhattan --out data/manhattan/raw $(cat data/manhattan/raw/args.txt)
   envs/tools/bin/python tools/gen/simulate_fleet.py --city hangzhou --out data/hangzhou/raw $(cat data/hangzhou/final_args.txt)
   envs/tools/bin/python tools/gen/check_realism.py manhattan data/manhattan/raw
   ```
4. **Preprocess** with the authors' scripts (fixed):
   ```
   W=$PWD/work/manhattan/GARLIC
   zsh tools/run_pipeline.sh manhattan $W setup
   zsh tools/run_pipeline.sh manhattan $W day 20180424
   zsh tools/run_pipeline.sh manhattan $W combine
   envs/garlic/bin/python tools/write_split.py $W 2000
   zsh tools/run_hangzhou_pipeline.sh        # Hangzhou, all 30 days
   ```
5. **Leakage test:** `envs/garlic/bin/python tools/leakage_test.py A work/manhattan/GARLIC/data/hangzhou EPSG:32618 2000`
6. **Train and score.** Each line of `runs/jobs_*.txt` is one run, for example:
   ```
   zsh tools/garlic_job.sh manhattan garlic_main_s0 1 15 "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15" --graph-model GCN --graph_dim 128 --reward-idle-only 1 --reward-alpha 0.67 --views 2,5,10 --seed 0
   envs/garlic/bin/python baselines/run_baseline.py dt work/manhattan/GARLIC runs/manhattan/dt_s0 0 20000 10
   ```
   To run a whole list: `python3 tools/job_queue.py runs/jobs_all.txt runs/status_all.txt 3`
7. **Collect the results:** `envs/tools/bin/python tools/collect_results.py`, then `envs/tools/bin/python tools/make_plots.py`

## Results

Test part, mean ± standard deviation over 3 seeds. Lower is better. "Code formula" is the error formula in the
authors' code. "km" is the distance between the predicted and the real end point of the move.

| Method | Manhattan, code formula | Manhattan, km | Hangzhou, code formula | Hangzhou, km |
|---|---|---|---|---|
| Stay (taxi doesn't move) | 0.0420 | 0.240 | 0.2627 | 2.50 |
| Repeat last move | 0.0259 | 0.104 | 0.1095 | 2.54 |
| TD3+BC | 0.0687 ± 0.0034 | 0.409 ± 0.031 | 0.1121 ± 0.0013 | 3.57 ± 0.01 |
| CQL | 0.0410 ± 0.0003 | 0.259 ± 0.001 | 0.0688 ± 0.0003 | 3.43 ± 0.02 |
| DT | 0.0399 ± 0.0032 | 0.278 ± 0.004 | 0.0637 ± 0.0002 | 3.01 ± 0.01 |
| GARLIC | 0.1658 ± 0.0005 | 0.285 ± 0.042 | 0.1762 ± 0.0175 | 3.37 ± 0.08 |

## Not included

| Not included | How to get it |
|---|---|
| Python environments (3.3 GB) | `zsh tools/setup_envs.sh`; exact versions are in `env_specs/` |
| NYC trip file (126 MB) | Step 2 above |
| Hangzhou database (3.8 GB) and the databases of the realism rounds | Step 3 above; each round's settings are in `data/*/rounds/<round>/args.txt` |
| Processed training data (`work/`) | Step 4 above |
| Model checkpoints (`*.pt`, 4.4 GB) | Step 6 above |
| The authors' original code and sample data (`data.zip`) | <https://github.com/Applied-Machine-Learning-Lab/GARLIC>, commit `4fe6c03` |

## Credits and licences

- **GARLIC code:** © the paper's authors, from <https://github.com/Applied-Machine-Learning-Lab/GARLIC> (commit
  `4fe6c03`). Their repository has no licence file. The code is included here, with our fixes, only so the
  reproduction can be checked. All rights remain with the authors.
- **Baseline code:** [TD3_BC](https://github.com/sfujim/TD3_BC) (MIT),
  [decision-transformer](https://github.com/kzl/decision-transformer) (MIT) and
  [CORL](https://github.com/corl-team/CORL) (Apache-2.0). Their licence files are kept in `baselines/src/`.
- **NYC trip data and taxi zones:** NYC Taxi and Limousine Commission (TLC Trip Record Data).
