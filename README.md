# CS-184A-FINAL: Multimodal Transformers for Schizophrenia Classification

CS 184A (UC Irvine, Fall 2026) final project. We classify **schizophrenia vs. healthy controls** using three kinds of data from the [COBRE](https://coins.trendscenter.org/) and BrainGluSchi studies:

- **Cognitive tests:** a neuropsychological battery
- **Brain structure:** T1 MRI, summarized as region volumes and thickness
- **Brain function:** resting-state fMRI, summarized as region-to-region connectivity

The core question is **what brain scans add beyond cognitive tests**. We compare Transformer models (FT-Transformer, Brain Network Transformer and a multimodal Transformer) against logistic regression and XGBoost. Every model is evaluated with cross-validation, confidence intervals and confound checks.

The plan is in the proposal doc

## Team

| Member             | Owns                                                                                  |
| ------------------ | ------------------------------------------------------------------------------------- |
| Gilberto Fernandez | Cognitive-test pipeline, evaluation and statistics (CV, bootstrap, permutation tests) |
| Daniel Chu         | Resting-state fMRI pipeline, model training                                           |
| Alex Gonzalez      | T1 structural pipeline, model setup, early-psychosis test and interpretation          |

## Project structure

Items marked _(planned)_ don't exist yet.

```
CS-184A-FINAL/
├── README.md                 # this file
├── DATA_GUIDE.md             # what every data file is, and which ones we use
├── data_inventory.csv        # one row per data file: counts, purpose, used or not
├── requirements.txt          # Python 3.11/3.12 dependencies
├── project.ipynb             # demo notebook (runs in < 1 min)
├── .gitignore                # keeps all subject data out of Git
│
├── data/                     # ALL data; git-ignored; raw parts covered by the COINS DUA
│   ├── cobre_clinical/       #   raw clinical CSVs (COBRE)
│   ├── cobre_mri/            #   raw MRI zips (~127 GB)
│   ├── braingluschi_clinical/#   raw clinical CSVs (BrainGluSchi)
│   ├── braingluschi_mri/     #   raw MRI zips (~58 GB)
│   ├── features/             #   derived: cognition*.csv, people.csv, structure.csv, connectivity/
│   └── private/              #   derived: splits, per-person predictions, audit records
│
├── configs/
│   ├── config.yaml               # main evaluation config (imaging comparisons)
│   ├── cognition_baseline.yaml   # cognition-only run (works before MRI features exist)
│   ├── fmri_baseline.yaml        # resting-fMRI-only run (28 network-connectivity features)
│   ├── fmri_edges.yaml           # resting-fMRI-only run (all 19,900 edges; slow, uses n_jobs)
│   ├── fmri_bnt.yaml             # resting-fMRI-only comparing BNT vs Logistic Regression (all 19,900 edges)
│   ├── cognition_fmri.yaml       # cognition vs cognition + fMRI (the fMRI project question)
│   ├── cognition_ft.yaml         # FT-Transformer on cognition (CognitiveFTTransformer.py)
│   ├── structure_baseline.yaml   # T1-only run (FastSurfer volumes + thickness), LR vs XGBoost
│   ├── cognition_structure.yaml  # cognition vs cognition + T1 (the T1 project question)
│   ├── fusion_cognition_fmri.yaml # cognition vs late fusion of cognition + fMRI edges
│   ├── fusion_all.yaml           # cognition vs late fusion of cognition + T1 + fMRI
│   └── whitelisted-features.csv  # the 52 approved cognitive-test columns
│
├── src/
│   ├── check_env.py              # verifies the Python environment and GPU
│   ├── preprocessing/
│   │   ├── cognition.py          # cognitive tests -> data/features/cognition*.csv
│   │   ├── people.py             # links the 108 people who have two IDs -> people.csv
│   │   ├── structural_mri.py     # T1: dcm2niix -> FastSurfer -> data/features/structure.csv
│   │   └── functional_mri.py     # resting fMRI -> Schaefer-200 connectivity + motion QC
│   ├── evaluation/
│   │   ├── evaluation.py         # nested CV, bootstrap, permutation tests, cross-study, confounds
│   │   └── CognitiveFTTransformer.py  # FT-Transformer evaluation on cognition (cognition_ft.yaml)
│   ├── analysis/
│   │   ├── bnt_figures.py                 # Brain Network Transformer performance, cross-study transfer, and diagnostics
│   │   ├── cognitive_figures.py           # cognition model comparisons, feature importance, and subgroup performance
│   │   ├── fmri_figures.py                # resting-state fMRI model performance, connectivity, and head motion
│   │   ├── smri_figures.py                # effect of adding T1 MRI on held-out, cross-study, and early-illness performance
│   │   └── summary_comparison_figures.py  # overall model comparisons, cross-study transfer, and robustness checks
│   └── models/
│       ├── model.py              # per-type model initializers
│       ├── brain_network_transformer.py  # BNT for connectivity (registered in evaluation.py)
│       ├── late_fusion.py        # one LR per data type, averaged or stacked (late_fusion)
│       └── save_final_models.py  # full-cohort models -> data/private/models/ for the notebook
│
└── results/                  # aggregate results only (no subject IDs)
```

`src/models/model.py` contains model initializers only. Logistic regression and
XGBoost can be configured independently for cognition, structure, and
connectivity; FT-Transformers handle cognition and structure; the Brain
Network Transformer handles connectivity. `LateFusion` averages positive-class
probabilities supplied by the per-type models. Network training is not
implemented in this module yet.

## Data

- **The raw data is never committed or shared publicly.** It falls under the COINS data use agreement, so every team member needs to be on that agreement.
- **Processing happens on one machine.** The raw MRI stays on that machine, which has the GPU. Only the small feature tables in `data/features/` are shared, through a private Drive folder.
- **See [`DATA_GUIDE.md`](DATA_GUIDE.md)** for what each file contains, the label mapping, and which forms must never be used as inputs (label leakage).

## Setup

You need **Python 3.11 or 3.12**. Newer versions aren't supported by every package yet.

```bash
# Windows (if you don't have 3.12: `py install 3.12`)
py -V:3.12 -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt     # ~3 GB on Windows/Linux (PyTorch with CUDA)
python src/check_env.py             # should end with "All good."
```

- **GPU:** `requirements.txt` installs PyTorch with CUDA 13.2, which needs a recent NVIDIA driver. With an older driver, see the comment at the top of `requirements.txt`. Without a GPU, the tabular models still run fine on the CPU.
- **VS Code:** choose `.venv` as the Python interpreter (Ctrl+Shift+P → *Python: Select Interpreter*).
- **Data:** download the shared feature files into `data/features/` (see [Data](#data)).

## Pipeline

```
raw zips ──► extract (T1 + rest only) ──► preprocess ──► feature tables ──► models ──► evaluation
                                           T1: FastSurfer        cognition      Stage 1: one model per data type
                                           rest: nilearn         structure      Stage 2: late fusion (mean/stack)
                                                                 connectivity   Stage 3: multimodal Transformer
```

Run from the repo root with `.venv` active:

```bash
python -m src.preprocessing.cognition       # cognitive-test tables -> data/features/
python -m src.preprocessing.people          # one person per real person -> data/features/people.csv
python -m src.evaluation.evaluation --config configs/cognition_baseline.yaml   # -> results/cognition_baseline/

# Resting-state fMRI (about 4 h for all 241 scans on 16 threads; resumable, skips finished subjects)
python -m src.preprocessing.functional_mri --stage all --jobs 4   # -> data/features/connectivity/, motion.csv
python -m src.evaluation.evaluation --config configs/fmri_baseline.yaml        # -> results/fmri_baseline/
python -m src.evaluation.evaluation --config configs/cognition_fmri.yaml       # -> results/cognition_fmri/
python -m src.evaluation.evaluation --config configs/fmri_edges.yaml           # ~3 h -> results/fmri_edges/

# Structural MRI (T1). FastSurfer needs Linux/macOS: on Windows it runs inside WSL (Ubuntu).
python -m src.preprocessing.structural_mri --stage convert       # Windows: 253 scans -> NIfTI (~30 min)
#   in Ubuntu, from the repo folder (/mnt/c/...), ~1 min per scan on the GPU (~4 h):
#   source ~/fs-env/bin/activate && python -m src.preprocessing.structural_mri --stage extract \
#       --seg-only --device cuda --threads 8 --fastsurfer ~/FastSurfer/run_fastsurfer.sh
python -m src.preprocessing.structural_mri --stage export        # -> data/features/structure.csv
python -m src.evaluation.evaluation --config configs/structure_baseline.yaml   # -> results/structure_baseline/
python -m src.evaluation.evaluation --config configs/cognition_structure.yaml  # -> results/cognition_structure/

# Late fusion: one logistic regression per data type inside each training fold, combined
# by averaging or stacking (chosen by inner CV). ~30 min each with n_jobs: 8.
python -m src.evaluation.evaluation --config configs/fusion_cognition_fmri.yaml # -> results/fusion_cognition_fmri/
python -m src.evaluation.evaluation --config configs/fusion_all.yaml            # -> results/fusion_all/ (needs T1)
```

The T1 pipeline takes one scan per labeled person (earliest session, primary ID):
COBRE's scanner-combined image, or BrainGluSchi's five echoes combined by root-mean-square.
Header-only DICOM files are skipped, and series still missing slices are reported and
left out. No ComBat harmonization: fitted on everyone at once it would use test-set
people, and `evaluation.py` rejects harmonized inputs. FastSurfer output can be copied
from another machine into `data/structural/fastsurfer/` and exported with `--stage export`.
`--seg-only` (used here) gives volumes of 99 regions (subcortical + DKT cortical) and brain
volume, without cortical thickness; FastSurfer setup in WSL is in the script's docstring.

The fMRI pipeline runs natively on Windows (ANTsPy + nilearn, no FSL/Docker):
1. It converts each resting scan from the zips and drops the first 5 volumes.
2. It motion-corrects the series and registers it to MNI space.
3. It extracts the 200 Schaefer regions and cleans the signals (24 motion terms + white-matter/CSF signals, 0.01–0.1 Hz).
4. It outputs a 200×200 Fisher-z correlation matrix per person.

People with mean head motion (FD) above 0.5 mm are excluded by `evaluation.py`. Check per-scan QC in `data/fmri/qc_summary.csv` and `data/fmri/subjects/<ID>/qc_mni.png`.

**108 people have two Anonymized IDs**, one per study. `people.py` links them, and `evaluation.py` re-keys every feature table so each person counts once. Skipping this leaks test people into training (see `DATA_GUIDE.md`).

## Conventions

- **Work on a branch per feature** and open a pull request into `main`.
- **Never commit subject-level data.** That covers IDs, per-subject rows and scans. Only aggregate results go in `results/`.
- **Put shared logic in `src/`.** Notebooks import from it and don't define logic of their own.
- **Fix random seeds, and give every experiment its own file in `configs/`**, so results can be reproduced.
