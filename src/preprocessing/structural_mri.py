"""
Preprocess structural MRI (sMRI) data from COBRE and BrainGluSchi.

Convert DICOM scans to NIfTI using dcm2niix. Use COBRE's combined T1
scans and combine BrainGluSchi's five echoes where necessary.

Extract regional brain volumes using FastSurfer. 

Cortical thickness measurements needs to be added

Apply ComBat harmonization to reduce study-related
differences while preserving age, sex, and diagnosis effects.

Return a subject-level feature table containing approximately
100 regional structural measurements.

Execute the follow commands:
    (Skip step 1 if DICOM files have already been converted to NIfTI)
1. python3 src/preprocessing/structural_mri.py --input DATA_SOURCE --output OUTPUT_LOCATION --stage convert

2. source /Applications/FastSurfer2.7.0.dev0/macos_setup_fastsurfer.sh &&
  ./.venv/bin/python src/preprocessing/structural_mri.py \
    --input "/Volumes/T7 Shield/TReNDS-scans/batch-1" \
    --output data/output \
    --fastsurfer-ouput $HOME/structural_fastsurfer \
    --stage extract \
    --fs-license license.txt \
    --fastsurfer /Applications/FastSurfer2.7.0.dev0/run_fastsurfer.sh

    Note: The FastSurfer output will be written locally so that the
            path is parsed correctly
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

SESSION = re.compile(r"Session_([0-9]+)")
SERIES = re.compile(
    r"(?:[0-9]+[ _-]+)?(mprag(?:e_5e|_te))(_RMS)?(?:[ _-]+[0-9]+)?",
    re.IGNORECASE,
)
ORIGIN = ("study", "patient_id", "session", "scan_archive", "t1_source")
SAFE_COMPONENT = re.compile(r"[A-Za-z0-9_-]+")
KEY = ["study", "patient_id"]


@dataclass(frozen=True)
class Scan:
    patient: str
    session: str
    sources: tuple[Path, ...]
    combined: bool

    @property
    def location(self) -> Path:
        return Path(self.patient) / self.session

    def provenance(self, root: Path) -> dict:
        return {
            "combined_in_scanner": self.combined,
            "source_folders": [str(path.relative_to(root)) for path in self.sources],
        }


def discover_scans(root: Path, only: list[str]) -> list[Scan]:
    """Find T1 acquisitions in all numbered archives, grouped by patient/session."""

    """Get a dict of (patientID, SessionNumber) -> sessionPath"""
    sessions = defaultdict(list)
    missing = []
    for scan_data_folder in root.iterdir():
        print(f"Starting to check {scan_data_folder}\n")
        base = scan_data_folder / "human/dicom/triotim/vcalhoun/cobre_07325"
        if not base.is_dir():
            continue
        for patient in base.iterdir():
            if only and patient.name not in only:
                continue
            for session in sorted(patient.iterdir()):
                if session.is_dir() and SESSION.fullmatch(session.name):
                    sessions[patient.name, session.name].append(session)
    # if missing:
    #     print("Archive paths missing: " + ", ".join(missing), file=sys.stderr)
    
    # Create list of file paths to mprage folders with note if it's a rms or not
    scans = []
    for (patient, session), folders in sorted(sessions.items()):
        rms, raw = [], []
        for folder in folders:
            for path in sorted(folder.rglob("*")):
                match = SERIES.fullmatch(path.name) # Check if path is to a mprage file
                if not match or not path.is_dir():
                    continue
                ancestors = path.relative_to(folder).parts[:-1]
                if any(SERIES.fullmatch(name) for name in ancestors):
                    continue
                (rms if match[2] else raw).append(path)
        if len(rms) > 1:
            print(f"{patient}/{session}: multiple RMS acquisitions: {rms}")
            rms = rms[:1]
        if not rms and not raw:
            print(f"{patient}/{session}: no matching T1 directory", file=sys.stderr)
            continue
        scans.append(Scan(patient, session, tuple(rms or raw), bool(rms)))
    unseen = set(only) - {scan.patient for scan in scans}
    if unseen:
        raise ValueError(f"No matching T1 scans for {', '.join(sorted(unseen))}")
    if not scans:
        raise ValueError(f"No matching T1 scans under {root.resolve()}")
    return scans


def run_command(command: list[str | Path]) -> None:
    """ Shell executes"""
    executable = str(command[0])
    if shutil.which(executable) is None:
        raise ValueError(f"Executable unavailable: {executable}")
    subprocess.run([str(arg) for arg in command], check=True)


def image_geometry(path: Path):
    import nibabel as nib

    image = nib.load(path)
    if len(image.shape) != 3:
        raise ValueError(f"Expected a single 3D volume in {path}, got {image.shape}")
    return image.shape, image.affine


def echo_time(path: Path) -> float:
    sidecar = path.with_name(path.name.removesuffix(".nii.gz") + ".json")
    value = json.loads(sidecar.read_text()).get("EchoTime")
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Missing or invalid EchoTime in {sidecar}")
    return float(value)


def combine_echoes(volumes: list[Path], output: Path, mri_concat: str) -> None:
    """
        Validate the five echo volumes and compute their voxelwise RMS.
        For special case of patients with out a mprage_rms
    """

    import numpy as np

    if len(volumes) != 5:
        raise ValueError(f"Expected five echo volumes, found {len(volumes)}")
    echoes = sorted((echo_time(path), path) for path in volumes)
    if any(math.isclose(a[0], b[0], rel_tol=0, abs_tol=1e-7)
           for a, b in zip(echoes, echoes[1:])):
        raise ValueError("Repeated echo times. Check for duplicate acquisitions.")
    shape, affine = image_geometry(echoes[0][1])
    for _, path in echoes[1:]:
        other_shape, other_affine = image_geometry(path)
        if other_shape != shape or not np.allclose(
            affine, other_affine, rtol=0, atol=1e-3
        ):
            raise ValueError(f"Echo grids disagree: {echoes[0][1]} and {path}")
    run_command([mri_concat, *[path for _, path in echoes], "--rms", "--o", output])
    image_geometry(output)

def convert_scan(scan: Scan, root: Path, output: Path, args) -> Path:
    """Publish a complete subject/session folder only after conversion succeeds."""
    destination = output / scan.location
    t1 = destination / "T1w.nii.gz"
    provenance = scan.provenance(root)

    # Return if destination already exists
    if destination.exists():
        marker = json.loads((destination / "source.json").read_text())
        if marker != provenance:
            raise ValueError(f"Scan sources changed for {destination}; use a fresh output")
        image_geometry(t1)
        return t1

    # Compile a session of DICOM files to a NIfTI file
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{scan.session}-", dir=destination.parent) as tmp:
        work = Path(tmp) / "session"
        volumes = []
        for index, source in enumerate(scan.sources, start=1):
            converted = work / "converted" / f"series-{index:02}"
            converted.mkdir(parents=True)
            run_command([args.dcm2niix, "-g", "i", "-q", "n", "-d", "9",
                         "-z", "y", "-b", "y", "-ba", "y", "-m", "n",
                         "-f", "%p_%s_%e", "-o", converted, source])
            volumes.extend(sorted(converted.glob("*.nii.gz")))
        if scan.combined:
            if len(volumes) != 1:
                raise ValueError(f"Expected one scanner RMS volume, found {len(volumes)}")
            image_geometry(volumes[0])
            sidecar = volumes[0].with_name(volumes[0].name.removesuffix(".nii.gz") + ".json")
            if sidecar.is_file():
                sidecar.rename(work / "T1w.json")
            volumes[0].rename(work / "T1w.nii.gz")
            shutil.rmtree(work / "converted")
        else:
            combine_echoes(volumes, work / "T1w.nii.gz", args.mri_concat)
        (work / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")
        work.rename(destination)
    return t1


def read_stats(path: Path, name: str, measures: dict[str, str], prefix: str) -> dict:
    columns = None
    values = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[:2] == ["#", "ColHeaders"]:
            columns = {column: index for index, column in enumerate(fields[2:])}
            missing = {name, *measures} - columns.keys()
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
        elif fields and not line.lstrip().startswith("#") and columns is not None:
            region = fields[columns[name]]
            for column, units in measures.items():
                feature = f"mri_{prefix}_{region}_{units}"
                value = float(fields[columns[column]])
                if feature in values or not math.isfinite(value):
                    raise ValueError(f"{path}: duplicate or nonfinite value for {feature}")
                values[feature] = value
    if not values:
        raise ValueError(f"No regional statistics in {path}")
    return values

def extract_features(stats: Path) -> dict:
    values = read_stats(stats / "aseg.stats", "StructName",
                        {"Volume_mm3": "volume_mm3"}, "aseg")
    for hemi in ("lh", "rh"):
        values.update(read_stats(stats / f"{hemi}.aparc.DKTatlas.mapped.stats",
                                 "StructName",
                                 {"GrayVol": "volume_mm3", "ThickAvg": "thickness_mm"},
                                 hemi))
    return values

def run_fastsurfer(t1: Path, scan: Scan, output: Path, args) -> dict:
    """Run segmentation and surfaces, then return a flat regional feature row."""
    destination = output / scan.location
    if destination.exists():
        return extract_features(destination / "stats")
    if not args.fs_license or not args.fs_license.is_file():
        raise ValueError("Supply an existing FreeSurfer license path with --fs-license")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{scan.session}-", dir=destination.parent) as tmp:
        subject = Path(tmp) / scan.session
        run_command([args.fastsurfer, "--t1", t1, "--sid", scan.session, "--sd", tmp,
                     "--fs_license", args.fs_license.resolve(), "--device", args.device,
                     "--threads", str(args.threads)])
        features = extract_features(subject / "stats")
        subject.rename(destination)
    return features


def write_csv(frame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".csv-", dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        frame.to_csv(staged, index=False)
        staged.replace(path)


def process_scans(args, scans: list[Scan], output: Path, fastsurfer_output: Path) -> None:
    root = args.input.resolve()
    rows, failed = [], 0
    for scan in scans:
        print(f"Processing {scan.location}", flush=True)
        try:
            t1 = convert_scan(scan, root, output / "nifti", args)

            print(f"Successfully processed  {scan.location}\n", flush=True)
            if args.stage != "convert":
                features = run_fastsurfer(t1, scan, fastsurfer_output, args)
                rows.append({
                    "study": args.study,
                    "patient_id": scan.patient,
                    "session": scan.session,
                    "scan_archive": "|".join(sorted({
                        path.relative_to(root).parts[0] for path in scan.sources
                    })),
                    "t1_source": "scanner_rms" if scan.combined else "five_echo_rms",
                    **features,
                })
        except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
            print(f"{scan.location} Error: {error}", file=sys.stderr)
            failed += 1
    if failed:
        raise ValueError(f"{failed}/{len(scans)} scans failed. Completed scan folders can be reused.")
    if rows:
        import pandas as pd

        frame = pd.DataFrame(rows)
        filename = "raw_features_subset.csv" if args.subject else "raw_features.csv"
        write_csv(frame.reindex(columns=[*ORIGIN, *sorted(set(frame) - set(ORIGIN))]),
                  output / filename)

        print("finished write out to write_csv\n\n")


def load_cohort(feature_files: list[Path], metadata_path: Path):
    import pandas as pd

    frames = []
    for path in feature_files:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not set(ORIGIN).issubset(frame) or not any(c.startswith("mri_") for c in frame):
            raise ValueError(f"{path}: expected a raw_features.csv produced by this script")
        if frame[["study", "patient_id", "session"]].eq("").any().any():
            raise ValueError(f"{path}: missing study, patient ID, or session")
        for key in KEY:
            if not frame[key].map(lambda value: bool(SAFE_COMPONENT.fullmatch(value))).all():
                raise ValueError(f"{path}: {key} must contain only letters, digits, _ or -")
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    session_number = raw.session.str.extract(r"^Session_([0-9]+)$", expand=False)
    if session_number.isna().any():
        raise ValueError("Expected session names of the form Session_<number>")
    raw["_session_number"] = session_number.map(int)
    if raw.duplicated([*KEY, "_session_number"]).any():
        raise ValueError("Duplicate patient/session in the feature inputs")
    # Ordinary ComBat assumes independent observations, so use one scan per patient/study.
    raw = raw.sort_values("_session_number").drop_duplicates(KEY).drop(columns="_session_number")
    metadata = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    required = {*KEY, "age", "sex", "diagnosis"}
    if not required.issubset(metadata):
        raise ValueError(f"Metadata is missing columns: {sorted(required - set(metadata))}")
    for key in KEY:
        metadata[key] = metadata[key].str.strip()
    if metadata[KEY].eq("").any().any() or metadata.duplicated(KEY).any():
        raise ValueError("Metadata requires a unique, nonempty study and patient_id per row")
    overlap = (set(metadata) & set(raw)) - set(KEY)
    if overlap or any(column.startswith("mri_") for column in metadata):
        raise ValueError("Metadata columns must be distinct from scan and mri_ feature columns")
    cohort = raw.merge(metadata, on=KEY, how="left", validate="one_to_one", indicator=True)
    missing = cohort["_merge"].ne("both")
    if missing.any():
        raise ValueError(f"{missing.sum()} selected patients lack matching metadata rows")
    return cohort.drop(columns="_merge")

def harmonize_features(cohort):
    import numpy as np
    import pandas as pd
    from neuroCombat import neuroCombat

    covars = cohort[["study", "age", "sex", "diagnosis"]].copy()
    counts = covars.study.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("ComBat requires at least two studies with at least two patients each")
    covars["age"] = pd.to_numeric(covars.age, errors="raise")
    for column in ("sex", "diagnosis"):
        covars[column] = covars[column].str.strip()
    if (not np.isfinite(covars.age).all()
            or covars[["sex", "diagnosis"]].eq("").any().any()):
        raise ValueError("Every selected patient needs a finite age, sex, and diagnosis")
    categorical = [c for c in ("sex", "diagnosis") if covars[c].nunique() > 1]
    continuous = ["age"] if covars.age.nunique() > 1 else []
    design = pd.concat([
        pd.get_dummies(covars.study, dtype=float),
        *[pd.get_dummies(covars[c], drop_first=True, dtype=float) for c in categorical],
        *[(covars[c] - covars[c].mean()) / covars[c].std() for c in continuous],
    ], axis=1).to_numpy()
    if design.shape[0] <= design.shape[1] or np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Study and covariates are confounded or there are too few patients")

    columns = [c for c in cohort if c.startswith("mri_")]
    numeric = cohort[columns].replace("", np.nan).apply(pd.to_numeric, errors="raise")
    complete = np.isfinite(numeric).all(axis=0)
    varies = numeric.groupby(covars.study).var().gt(0).all(axis=0)
    retained = [c for c in columns if complete[c] and varies[c]]
    dropped = [c for c in columns if c not in retained]
    if len(retained) < 2:
        raise ValueError("Fewer than two complete features vary within every study")
    adjusted = neuroCombat(
        dat=numeric[retained].to_numpy().T, covars=covars, batch_col="study",
        categorical_cols=categorical, continuous_cols=continuous,
    )["data"].T
    if not np.isfinite(adjusted).all():
        raise ValueError("ComBat returned nonfinite values; inspect batch and feature distributions")
    values = pd.DataFrame(adjusted, columns=retained, index=cohort.index)
    return pd.concat([cohort.drop(columns=columns), values], axis=1), dropped


def save_harmonized(cohort, destination: Path) -> None:
    if destination.exists():
        raise ValueError(f"{destination} already exists; choose a new --combat-output")
    frame, dropped = harmonize_features(cohort)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".combat-", dir=destination.parent) as tmp:
        work = Path(tmp) / "combat"
        write_csv(frame, work / "harmonized_features.csv")
        for (study, patient), rows in frame.groupby(KEY, sort=False):
            write_csv(rows, work / study / patient / "harmonized_features.csv")
        (work / "excluded_features.txt").write_text("".join(f"{c}\n" for c in dropped))
        work.rename(destination)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("data/cobre_mri"))
    parser.add_argument("--output", type=Path, default=Path("outputs/cobre_mri"))
    parser.add_argument("--stage", choices=("discover", "convert", "extract", "harmonize", "all"),
                        default="extract", help="extract includes NIfTI conversion (default)")
    parser.add_argument("--subject", action="append", default=[], metavar="PATIENT_ID",
                        help="limit processing to this patient; repeat for multiple patients")
    parser.add_argument("--study", default="COBRE", help="label used in raw feature rows")
    parser.add_argument("--metadata", type=Path, help="participant CSV for ComBat")
    parser.add_argument("--combat-output", type=Path, help="override the ComBat output folder")
    parser.add_argument("--additional-features", action="append", type=Path, default=[],
                        metavar="RAW_FEATURES_CSV", help="repeat for additional studies")
    parser.add_argument("--dcm2niix", default="dcm2niix")
    parser.add_argument("--mri-concat", default="mri_concat")
    parser.add_argument("--fastsurfer", default="run_fastsurfer.sh",
                        help="executable or path to run_fastsurfer.sh")
    parser.add_argument("--fastsurfer-output", type=Path, default=Path("$HOME/structural_fastsurfer"))
    parser.add_argument("--fs-license", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be great than 0")
    if args.stage in {"harmonize", "all"} and not args.metadata:
        parser.error("--metadata is required for harmonization")
    if args.stage == "all" and (args.subject or not args.additional_features):
        parser.error("--stage all requires --additional-features and a full cohort (omit --subject)")
    if not SAFE_COMPONENT.fullmatch(args.study):
        parser.error("--study must contain only letters, digits, _ or -")
    return args


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    fastsurfer_output = args.fastsurfer_output.resolve()
    if args.stage != "harmonize":
        scans = discover_scans(args.input.resolve(), args.subject)
        if args.stage == "discover":
            for scan in scans:
                print(f"{scan.location}: {'RMS' if scan.combined else 'raw echoes'}")
            print(f"Found {len(scans)} patient sessions")
            return
        process_scans(args, scans, output, fastsurfer_output)
    if args.stage in {"all", "harmonize"}:
        cohort = load_cohort([output / "raw_features_subset.csv", *args.additional_features],
                             args.metadata)
        destination = args.combat_output or (output / "combat")
        save_harmonized(cohort, destination.resolve())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        sys.exit(f"Error: {error}")
