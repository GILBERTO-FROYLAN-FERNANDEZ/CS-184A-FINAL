"""
Link Anonymized IDs that belong to the same person.

Why this exists
---------------
108 people were enrolled in both COBRE and BrainGluSchi under two *different*
Anonymized IDs. Their cognition rows are near-identical copies (usually >95% of
the 52 scores are exactly equal) and most also have MRI under both IDs. If the
two IDs are treated as two people, one copy can sit in a training fold and the
other in the test fold. In a check on this data that inflated cognition-only
XGBoost AUC from ~0.90 to ~0.975, and it breaks the cross-study test.

Matching rule
-------------
A COBRE cognition ID and a BrainGluSchi cognition ID are the same person when
they are each other's best match and:
- at least 50% of jointly observed approved scores are exactly equal,
- their diagnosis labels agree,
- their recorded sex agrees, and
- their ages differ by at most 5 years.
In this data the rule separates cleanly: matched pairs share >60% of scores,
everyone else shares <40%; all matches agree on label and sex, ages within 3.

Limitation: people with MRI but no cognition row cannot be linked this way.

Output (private, git-ignored)
-----------------------------
data/features/people.csv with one row per demographic ID:
    Anonymized ID, person_id, primary_id, n_ids
`primary_id` is the COBRE-side ID for linked pairs and the ID itself otherwise.
evaluation.py re-keys every feature table to primary_id, so each person
appears exactly once in cohorts, splits, bootstrap and cross-study tests.

Run from the repo root:
    python -m src.preprocessing.people
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.cognition import (
    DEFAULT_WHITELIST,
    ID_COL,
    coerce_features_numeric,
    load_approved_features,
    load_clinical_csv,
    load_raw_cognition,
    replace_missing_codes,
    retain_first_visit,
)

log = logging.getLogger(__name__)

DEMOGRAPHICS = {
    "COBRE": Path("cobre_clinical/1139_Demographics_20261123.csv"),
    "BrainGluSchi": Path("braingluschi_clinical/2079_Demographics_20261123.csv"),
}
CONTROL = {"Control", "Old Control", "Young Control"}
PATIENT = {"Schizophrenia", "Chronic Sz", "Early Sz"}

MIN_IDENTICAL = 0.5
MAX_AGE_DIFF = 5


def load_demographic_info(data_dir: Path) -> pd.DataFrame:
    """One row per ID: label (1/0/NaN for excluded types), sex, age (first row listed)."""
    frames = []
    for path in DEMOGRAPHICS.values():
        d = load_clinical_csv(data_dir / path)
        frames.append(d[[ID_COL, "Subject Type", "Gender", "Current Age"]])
    demo = pd.concat(frames, ignore_index=True).drop_duplicates(ID_COL)
    demo["label"] = np.where(
        demo["Subject Type"].isin(PATIENT), 1,
        np.where(demo["Subject Type"].isin(CONTROL), 0, np.nan),
    )
    demo["sex"] = demo["Gender"].astype(str).str.strip()
    demo["age"] = pd.to_numeric(demo["Current Age"], errors="coerce")
    return demo.set_index(ID_COL)[["label", "sex", "age"]]


def cleaned_scores(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """First visit, numeric scores, sentinel codes -> NaN (same rules as cognition.py)."""
    first = retain_first_visit(df)[[ID_COL] + features].copy()
    first["study"] = "x"  # replace_missing_codes logs counts by a study column
    first = coerce_features_numeric(first, features)
    return replace_missing_codes(first, features).drop(columns="study")


def find_pairs(
    cobre: pd.DataFrame, bgs: pd.DataFrame, features: list[str], info: pd.DataFrame
) -> list[tuple[str, str]]:
    """Return (COBRE ID, BrainGluSchi ID) pairs that are the same person."""
    A = cobre[features].to_numpy(float)
    B = bgs[features].to_numpy(float)
    both = ~np.isnan(A)[:, None, :] & ~np.isnan(B)[None, :, :]
    equal = (A[:, None, :] == B[None, :, :]) & both
    frac = equal.sum(-1) / np.maximum(both.sum(-1), 1)

    pairs = []
    best_b, best_a = frac.argmax(1), frac.argmax(0)
    for i, j in enumerate(best_b):
        if best_a[j] != i or frac[i, j] < MIN_IDENTICAL:
            continue
        a, b = cobre[ID_COL].iloc[i], bgs[ID_COL].iloc[j]
        if a not in info.index or b not in info.index:
            continue
        ia, ib = info.loc[a], info.loc[b]
        same_label = ia["label"] == ib["label"]  # NaN never equals NaN: excluded types never link
        if same_label and ia["sex"] == ib["sex"] and abs(ia["age"] - ib["age"]) <= MAX_AGE_DIFF:
            pairs.append((a, b))
    return pairs


def build_people_table(data_dir: Path, features_path: Path = DEFAULT_WHITELIST) -> pd.DataFrame:
    features = load_approved_features(features_path)
    cobre_raw, bgs_raw = load_raw_cognition(data_dir)
    cobre, bgs = cleaned_scores(cobre_raw, features), cleaned_scores(bgs_raw, features)
    info = load_demographic_info(data_dir)

    pairs = find_pairs(cobre, bgs, features, info)
    primary = {b: a for a, b in pairs}  # BrainGluSchi ID -> COBRE ID

    people = pd.DataFrame({ID_COL: sorted(info.index)})
    people["primary_id"] = people[ID_COL].map(lambda x: primary.get(x, x))
    order = {pid: i for i, pid in enumerate(sorted(people["primary_id"].unique()), start=1)}
    people["person_id"] = people["primary_id"].map(lambda p: f"P{order[p]:04d}")
    people["n_ids"] = people.groupby("primary_id")[ID_COL].transform("size")

    log.info("%d demographic IDs -> %d people; %d people have two IDs",
             len(people), people["person_id"].nunique(), len(pairs))
    return people[[ID_COL, "person_id", "primary_id", "n_ids"]]


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Link IDs that belong to the same person.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Contains cobre_clinical/ and braingluschi_clinical/.")
    parser.add_argument("--features", type=Path, default=DEFAULT_WHITELIST)
    parser.add_argument("--out", type=Path, default=Path("data/features/people.csv"))
    args = parser.parse_args(argv)

    people = build_people_table(args.data_dir, args.features)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    people.to_csv(args.out, index=False)
    log.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
