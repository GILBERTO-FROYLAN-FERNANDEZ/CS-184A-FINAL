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
│   └── whitelisted-features.csv  # the 52 approved cognitive-test columns
│
├── src/
│   ├── check_env.py              # verifies the Python environment and GPU
│   ├── preprocessing/
│   │   ├── cognition.py          # cognitive tests -> data/features/cognition*.csv
│   │   ├── people.py             # links the 108 people who have two IDs -> people.csv
│   │   ├── structural_mri.py     # T1: dcm2niix -> FastSurfer -> regional features (untested)
│   │   └── functional_mri.py     # resting fMRI -> connectivity (planned)
│   ├── evaluation/
│   │   └── evaluation.py         # nested CV, bootstrap, permutation tests, cross-study, confounds
│   └── models/
│       └── model.py              # per-type model initializers and late fusion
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
                                           rest: nilearn         structure      Stage 2: late fusion (average)
                                           ComBat harmonize      connectivity   Stage 3: multimodal Transformer
```

Run from the repo root with `.venv` active:

```bash
python -m src.preprocessing.cognition       # cognitive-test tables -> data/features/
python -m src.preprocessing.people          # one person per real person -> data/features/people.csv
python -m src.evaluation.evaluation --config configs/cognition_baseline.yaml   # -> results/cognition_baseline/
```

**108 people have two Anonymized IDs**, one per study. `people.py` links them, and `evaluation.py` re-keys every feature table so each person counts once. Skipping this leaks test people into training (see `DATA_GUIDE.md`).

## Conventions

- **Work on a branch per feature** and open a pull request into `main`.
- **Never commit subject-level data.** That covers IDs, per-subject rows and scans. Only aggregate results go in `results/`.
- **Put shared logic in `src/`.** Notebooks import from it and don't define logic of their own.
- **Fix random seeds, and give every experiment its own file in `configs/`**, so results can be reproduced.
