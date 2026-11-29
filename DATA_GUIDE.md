# Data Guide

This is a map of the downloaded data: what each folder and file holds, and which parts the project uses.
The per-file details (row, column and subject counts) are in [`data_inventory.csv`](data_inventory.csv).

> **Do not commit or share the data folders.** They are covered by the COINS data use agreement.
> This guide and the inventory hold only counts, no subject-level data.

## 1. Overview

| Folder | What it is | Size |
|---|---|---|
| `data/cobre_clinical/` | Clinical and test CSVs for the COBRE study (prefix `1139_`) | ~1 MB |
| `data/braingluschi_clinical/` | Clinical and test CSVs for the BrainGluSchi study (prefix `2079_`) | ~0.6 MB |
| `data/cobre_mri/` | 22 zips of raw MRI (DICOM) for COBRE | ~127 GB |
| `data/braingluschi_mri/` | 12 zips of raw MRI (DICOM) for BrainGluSchi | ~58 GB |

- Both studies come from the Mind Research Network in New Mexico and were scanned on the same scanner model (Siemens 3T Trio).
- Every file links by the **`Anonymized ID`** column, e.g. `A00000243`. In the MRI zips, the same ID is the subject folder name.
- **Usable people: 257** (137 controls, 120 schizophrenia), and **222** of them have all three data types. There are 365 labeled IDs with data, but **108 people have two different IDs**, one per study (see Gotchas).

## 2. The data grouped by purpose

### A. Labels: who is a patient
The label comes from the `Subject Type` column in `*_Demographics_*.csv`.

| Subject Type | Study | Project label |
|---|---|---|
| Control | COBRE | control |
| Old Control, Young Control | BrainGluSchi | control |
| Schizophrenia | COBRE | schizophrenia |
| Chronic Sz, Early Sz | BrainGluSchi | schizophrenia |
| Bipolar, Schizoaffective | both | **dropped** (21 subjects) |

`data/cobre_clinical/enrollment_summary.csv` lists which studies each person enrolled in. It covers only the COBRE export, so the 146 BrainGluSchi-only IDs aren't in it. 104 IDs appear in both studies' clinical files under the *same* ID. Separately, 108 people appear under *two different* IDs (see Gotchas).

### B. Cognitive tests: tabular model input
| File | Subjects | Columns |
|---|---|---|
| `data/cobre_clinical/1139_Cobre_Neuropsych_V2_20261123.csv` | 189 | 111 |
| `data/braingluschi_clinical/2079_Neurospsych_20261123.csv` | 175 | 61 |

All 61 BrainGluSchi columns also appear in the COBRE file. Excluding IDs and demographics, that leaves **52 test-score columns**, listed in `configs/whitelisted-features.csv`.

### C. Demographics: confounds, not inputs
`*_Demographics_*.csv` holds age, sex (`Gender`), education, ethnicity and race. Use these to check confounds, not as model features.
- **Sex is unbalanced:** 80–90% of patients have Gender = 1, compared with about 70% of controls.
- **Age varies by group:** the mean age of each subgroup ranges from about 24 to 46.

### D. Patient-only forms: never use as inputs
Only patients filled out these forms, so whether a file exists for a person already reveals their label. Using them as inputs would leak the answer.
- `PANSS` (symptoms), `CGI` (illness severity), `Calgary` (depression), `QOL` (quality of life), `UPSA` (COBRE only)
- `Medication_Log`: may be used **only** for the confound check of medication dose vs. prediction
- `SCID_II_Summary`: the diagnostic interview, which encodes the diagnosis itself

### E. Other forms: not used
- **Medication side-effect scales:** `AIMS`, `BAS`, `SAS`
- **Medical and neurological:** `Medical_History`, `Neurological_Exam` (COBRE only)
- **Mood scales, few subjects:** `Young_Mania_Scale`, `Schizo-Bipolar_Scale`
- **Optional confounds:** `Fagerstrom` (smoking) and `Pre-Scan_Form` (caffeine, sleep and nicotine before each scan)
- **Not used:** `Debriefing_Form` (post-task questionnaire)

### F. MRI scans
Inside the zips, the files are laid out like this:
```
COBRE:        human/dicom/triotim/vcalhoun/cobre_07325/<ID>/Session_N/<scan>_NNNN/*.dcm
BrainGluSchi: human/dicom/triotim/jbustillo/braingluschi_20542/<ID>/<num>_visit1/<scan>/*.dcm
```

| Scan | Folder name | COBRE subjects | BrainGluSchi subjects | Used? |
|---|---|---|---|---|
| T1 structural | `mprage_5e` (COBRE also has `mprage_5e_RMS`) | 193 | 184 | **yes**, for brain region volumes and thickness |
| Resting fMRI | `RSTpre_V01_R01` / `rest_V01_R01` | 190 | 163 | **yes**, for connectivity between brain regions |
| Diffusion (DTI) | `dti_35dir` | 162 | present (not counted) | no (out of scope) |
| T2 | `t2_tse_tra_192` | 139 | present (not counted) | no |
| Task fMRI | GATE task | ~123 | — | no |

- Each subject has one folder per scan holding the DICOM slices.
- The resting-scan folders also contain `+CM.nii` and `+CP.nii` files (4D, 64×64×33×~150). What they are is unconfirmed, so convert from the DICOMs instead.
- No *ID* appears in both studies' MRI. However, 102 of the 108 people with two IDs have a T1 scan under each ID (see Gotchas).
- 7 of 253 COBRE sessions contain more than one `mprage_5e_RMS` folder (a repeated T1).

## 3. Gotchas
1. **Each clinical CSV has two header rows.** Row 1 has readable names and row 2 has codes such as `FIPAN_1`. `enrollment_summary.csv` has only one.
2. **Column names can repeat** (e.g. in QOL and Calgary), which breaks PowerShell `Import-Csv`. pandas handles repeats by adding `.1`.
3. **There can be several rows per person**, one per visit. Use the first visit unless there is a reason not to.
4. **COBRE files have three extra columns** (`Sub Study Label`, `Days since sub study enrollment`, `Days since first enrollment`). BrainGluSchi files have just `Days since enrollment`.
5. `data/cobre_mri/assessment_data.zip` is a copy of `data/cobre_clinical/`, so ignore it.
6. Leave the MRI zipped. Extract only the T1 and resting-scan folders you need, into a separate working folder.
7. **108 people have two Anonymized IDs, one in COBRE and one in BrainGluSchi.**
   - Their cognitive-test rows are near-identical copies: more than 60% of scores match, and usually more than 95%.
   - Label and sex always match, and ages are within 3 years. Most of them also have MRI under both IDs.
   - Treating the two IDs as different people puts copies of one person in both training and test data. In our check, that inflated cognition-only XGBoost AUC from about 0.90 to 0.975.
   - **Run `python -m src.preprocessing.people`.** It writes `data/features/people.csv`, and `evaluation.py` uses it to count each person once.
   - The 22 people with MRI but no cognitive tests can't be matched this way, so some duplicates may remain among them.
8. **Missing test scores are coded as `9999` or `8888`**, not left blank. `cognition.py` turns them into NaN and records each occurrence in `cognition_indicators.csv`.

## 4. How to load a clinical CSV
```python
import pandas as pd

def load(path):
    # Row 1 = readable header, row 2 = coded names (skip it).
    return pd.read_csv(path, header=0, skiprows=[1])

demo = load("data/cobre_clinical/1139_Demographics_20261123.csv")
cog  = load("data/cobre_clinical/1139_Cobre_Neuropsych_V2_20261123.csv")
df = cog.merge(demo[["Anonymized ID", "Subject Type", "Current Age", "Gender"]]
               .drop_duplicates("Anonymized ID"), on="Anonymized ID")
```
