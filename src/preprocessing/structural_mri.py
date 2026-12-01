"""
Preprocess structural MRI (T1) from COBRE and BrainGluSchi into one feature table.

Pipeline (one T1 per labeled person):
1. discover  Find T1 series in the extracted scan folders of both studies
             (data/cobre_mri/scan_data*/, data/braingluschi_mri/scan_data*/).
             COBRE:        .../vcalhoun/cobre_07325/<ID>/Session_<n>/mprage_5e[_RMS]_<series>
             BrainGluSchi: .../jbustillo/braingluschi_20542/<ID>/<number>_visit<n>/mprage_5e_<series>
             Keep controls and schizophrenia only, the earliest session, and one
             ID per person (people.csv maps the 108 people who have two IDs).
2. convert   DICOM -> NIfTI with dcm2niix. Use the scanner's RMS image when there is
             one (COBRE mprage_5e_RMS); otherwise combine the five echoes by
             voxelwise root-mean-square (numpy, so FreeSurfer is not needed).
3. extract   Run FastSurfer and read its regional statistics. Full mode (segmentation
             + surfaces, ~1 h/scan): aseg volumes, DKT cortical volume and thickness
             per hemisphere, and eTIV. --seg-only (~1 min/scan on a GPU, no
             FreeSurfer license): volumes of all 99 aseg+DKT regions + brain-mask volume.
             extract/export reuse data/structural/scan_list.csv from step 1.
4. export    Write data/features/structure.csv (Anonymized ID, study, mri_* features)
             for src/evaluation/evaluation.py, plus a QC table under data/structural/.

No harmonization (ComBat) is applied here. Fitting ComBat on all people at once, with
diagnosis as a covariate, uses test-set people and labels; evaluation.py refuses
harmonized inputs until a train-only policy exists. Study differences are handled by
the evaluation instead (stratified folds, cross-study transfer tests).

Examples:
    # list the scans that would be processed (fast, no tools needed)
    python -m src.preprocessing.structural_mri --stage discover

    # DICOM -> NIfTI only (works on Windows; dcm2niix ships with the pip package)
    python -m src.preprocessing.structural_mri --stage convert

    # Windows: run FastSurfer inside WSL (Ubuntu), GPU segmentation only. One-time setup
    # in Ubuntu: sudo apt install -y python3.12-venv python3-pip
    #   git clone --branch stable --depth 1 https://github.com/Deep-MI/FastSurfer.git ~/FastSurfer
    #   python3 -m venv ~/fs-env && ~/fs-env/bin/pip install uv && cd ~/FastSurfer &&
    #   ~/fs-env/bin/uv pip compile --python ~/fs-env/bin/python --torch-backend=cu132 \\
    #     requirements.txt | ~/fs-env/bin/uv pip sync --python ~/fs-env/bin/python \\
    #     --torch-backend=cu132 -
    # Then convert on Windows (above), and from the repo folder in Ubuntu (/mnt/c/...):
    source ~/fs-env/bin/activate && python -m src.preprocessing.structural_mri \\
        --stage extract --seg-only --device cuda --threads 8 \\
        --fastsurfer ~/FastSurfer/run_fastsurfer.sh
    # and export on Windows: python -m src.preprocessing.structural_mri --stage export

    # macOS/Linux, full mode (surfaces + thickness), then export
    source /Applications/FastSurfer2.7.0.dev0/macos_setup_fastsurfer.sh &&
    ./.venv/bin/python -m src.preprocessing.structural_mri \\
        --stage all \\
        --fs-license license.txt \\
        --fastsurfer /Applications/FastSurfer2.7.0.dev0/run_fastsurfer.sh

    # rebuild structure.csv from finished FastSurfer folders (e.g. copied from another machine)
    python -m src.preprocessing.structural_mri --stage export

Finished subjects are skipped on rerun, so an interrupted run can be resumed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

ID_COL = "Anonymized ID"
# study -> (folder under data/, project folder inside each scan_data* archive)
STUDIES = {
    "COBRE": ("cobre_mri", "cobre_07325"),
    "BrainGluSchi": ("braingluschi_mri", "braingluschi_20542"),
}
SESSION_NUMBER = re.compile(r"(?:Session_|visit)(\d+)$", re.IGNORECASE)
SERIES = re.compile(r"mprage_5e(_RMS)?_(\d+)", re.IGNORECASE)
N_ECHOES = 5
# Some downloaded DICOMs are header-only (no pixel data); dcm2niix fails on a series
# that contains them. Files smaller than this fraction of the median are skipped.
FULL_FILE_FRACTION = 0.5
# Segmentation only, without the corpus callosum, hypothalamus and cerebellum
# sub-modules (their outputs aren't used; skipping them saves ~1 min per scan).
SEG_ONLY_ARGS = ["--seg_only", "--no_cc", "--no_hypothal", "--no_cereb"]


@dataclass(frozen=True)
class Scan:
    study: str
    patient: str
    session: str
    source: Path          # one DICOM series folder
    combined: bool        # True: scanner RMS image; False: five echoes to combine

    @property
    def location(self) -> Path:
        return Path(self.study) / self.patient / self.session

    def provenance(self, root: Path) -> dict:
        return {
            "combined_in_scanner": self.combined,
            "source_folder": self.source.relative_to(root).as_posix(),
        }


class Paths:
    def __init__(self, data_dir: Path, fastsurfer_dir: Path | None = None):
        self.data = data_dir
        self.work = data_dir / "structural"
        self.nifti = self.work / "nifti"
        self.fastsurfer = fastsurfer_dir or (self.work / "fastsurfer")
        self.scan_list = self.work / "scan_list.csv"
        self.qc = self.work / "qc_summary.csv"
        self.people = data_dir / "features" / "people.csv"
        self.features = data_dir / "features" / "structure.csv"


# --------------------------------------------------------------------------
# 1. Discover
# --------------------------------------------------------------------------
def _session_order(session: str) -> int:
    match = SESSION_NUMBER.search(session)
    return int(match.group(1)) if match else 10**6   # unnumbered sessions last


def full_dicoms(folder: Path) -> list[Path]:
    """DICOM files that carry pixel data (header-only files dropped)."""
    files = [f for f in folder.iterdir() if f.is_file()]
    if not files:
        return []
    sizes = sorted(f.stat().st_size for f in files)
    median = sizes[len(sizes) // 2]
    return sorted(f for f in files if f.stat().st_size >= FULL_FILE_FRACTION * median)


def discover_scans(data_dir: Path) -> list[Scan]:
    """Every T1 session in both studies: one series per session (RMS preferred)."""
    candidates: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    for study, (folder, project) in STUDIES.items():
        archives = sorted((data_dir / folder).glob("scan_data*/"))
        zips = sorted((data_dir / folder).glob("scan_data*.zip"))
        unextracted = [z.name for z in zips if not z.with_suffix("").is_dir()]
        if unextracted:
            print(f"{study}: not extracted, skipped: {', '.join(unextracted)}", file=sys.stderr)
        for archive in archives:
            for base in archive.glob(f"human/dicom/triotim/*/{project}"):
                for series in base.glob("*/*/mprage_5e*"):
                    if series.is_dir() and SERIES.fullmatch(series.name):
                        patient, session = series.parent.parent.name, series.parent.name
                        candidates[study, patient, session].append(series)

    scans = []
    for (study, patient, session), folders in sorted(candidates.items()):
        parsed = {f: SERIES.fullmatch(f.name) for f in folders}
        rms = [f for f, m in parsed.items() if m and m[1]]
        pool = rms or folders
        # Repeated acquisitions: the most usable files, then the earliest series.
        best = min(pool, key=lambda f: (-len(full_dicoms(f)), int(parsed[f][2])))
        scans.append(Scan(study, patient, session, best, bool(rms)))
    if not scans:
        raise ValueError(f"No T1 series found under {data_dir.resolve()}")
    return scans


def select_scans(scans: list[Scan], paths: Paths) -> list[Scan]:
    """One scan per labeled person: earliest session, and the person's primary ID."""
    import pandas as pd
    from src.preprocessing.people import load_demographic_info

    if not paths.people.is_file():
        raise FileNotFoundError(f"{paths.people} not found; run `python -m src.preprocessing.people` first")
    people = pd.read_csv(paths.people, dtype=str)
    primary = dict(zip(people[ID_COL], people["primary_id"]))
    labels = load_demographic_info(paths.data)["label"]

    labeled = [s for s in scans if s.patient in labels.index and labels[s.patient] in (0, 1)]
    first: dict[str, Scan] = {}
    for scan in sorted(labeled, key=lambda s: (s.patient, _session_order(s.session), s.session)):
        first.setdefault(scan.patient, scan)
    by_person: dict[str, Scan] = {}
    # Prefer the scan stored under the primary ID; else the other ID's scan.
    for scan in sorted(first.values(), key=lambda s: primary.get(s.patient, s.patient) != s.patient):
        by_person.setdefault(primary.get(scan.patient, scan.patient), scan)
    return sorted(by_person.values(), key=lambda s: (s.study, s.patient))


def read_scan_list(paths: Paths) -> list[Scan]:
    """The scans chosen by an earlier discover/convert run (data/structural/scan_list.csv).

    extract/export reuse it instead of searching the DICOM folders again: that search
    checks every DICOM file and is very slow from WSL, where Windows drives are remote.
    """
    import pandas as pd

    frame = pd.read_csv(paths.scan_list, dtype=str)
    return [Scan(row["study"], row[ID_COL], row["session"], paths.data / row["series"],
                 row["t1_source"] == "scanner_rms") for _, row in frame.iterrows()]


def write_scan_list(scans: list[Scan], paths: Paths) -> None:
    import pandas as pd

    frame = pd.DataFrame([{
        ID_COL: s.patient, "study": s.study, "session": s.session,
        "t1_source": "scanner_rms" if s.combined else "five_echo_rms",
        "series": s.source.relative_to(paths.data).as_posix(),
    } for s in scans])
    write_csv(frame, paths.scan_list)


# --------------------------------------------------------------------------
# 2. Convert
# --------------------------------------------------------------------------
def find_dcm2niix(explicit: str | None) -> str:
    for candidate in (explicit, "dcm2niix"):
        found = shutil.which(candidate) if candidate else None
        if found:
            return found
    local = Path(sys.executable).parent / ("dcm2niix.exe" if os.name == "nt" else "dcm2niix")
    if local.is_file():
        return str(local)
    raise ValueError("dcm2niix not found (pip install dcm2niix inside the venv)")


def run_command(command: list[str | Path]) -> None:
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


def combine_echoes(volumes: list[Path], output: Path) -> None:
    """Validate the five echo volumes and write their voxelwise RMS.

    Same result as FreeSurfer's `mri_concat --rms`, which COBRE's scanner RMS
    image also matches, but without needing FreeSurfer installed.
    """
    import nibabel as nib
    import numpy as np

    if len(volumes) != N_ECHOES:
        raise ValueError(f"Expected {N_ECHOES} echo volumes, found {len(volumes)}")
    echoes = sorted((echo_time(path), path) for path in volumes)
    if any(math.isclose(a[0], b[0], rel_tol=0, abs_tol=1e-7)
           for a, b in zip(echoes, echoes[1:])):
        raise ValueError("Repeated echo times. Check for duplicate acquisitions.")
    shape, affine = image_geometry(echoes[0][1])
    for _, path in echoes[1:]:
        other_shape, other_affine = image_geometry(path)
        if other_shape != shape or not np.allclose(affine, other_affine, rtol=0, atol=1e-3):
            raise ValueError(f"Echo grids disagree: {echoes[0][1]} and {path}")
    data = [np.asarray(nib.load(path).dataobj, dtype=np.float64) for _, path in echoes]
    rms = np.sqrt(np.mean(np.square(data), axis=0)).astype(np.float32)
    nib.save(nib.Nifti1Image(rms, affine), output)
    image_geometry(output)


def convert_scan(scan: Scan, paths: Paths, dcm2niix: str) -> Path:
    """Publish a complete subject/session folder only after conversion succeeds."""
    destination = paths.nifti / scan.location
    t1 = destination / "T1w.nii.gz"
    provenance = scan.provenance(paths.data)

    if destination.exists():
        marker = json.loads((destination / "source.json").read_text())
        if marker != provenance:
            raise ValueError(f"Scan sources changed for {destination}; delete it to redo")
        image_geometry(t1)
        return t1

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{scan.session}-", dir=destination.parent) as tmp:
        work = Path(tmp) / "session"
        converted, dicom = work / "converted", Path(tmp) / "dicom"
        converted.mkdir(parents=True)
        dicom.mkdir()
        for file in full_dicoms(scan.source):
            shutil.copy2(file, dicom / file.name)
        run_command([dcm2niix, "-g", "i", "-q", "n", "-d", "9",
                     "-z", "y", "-b", "y", "-ba", "y", "-m", "n",
                     "-f", "%p_%s_%e", "-o", converted, dicom])
        volumes = sorted(converted.glob("*.nii.gz"))
        if scan.combined:
            if len(volumes) != 1:
                raise ValueError(f"Expected one scanner RMS volume, found {len(volumes)}")
            image_geometry(volumes[0])
            sidecar = volumes[0].with_name(volumes[0].name.removesuffix(".nii.gz") + ".json")
            if sidecar.is_file():
                sidecar.rename(work / "T1w.json")
            volumes[0].rename(work / "T1w.nii.gz")
        else:
            combine_echoes(volumes, work / "T1w.nii.gz")
        shutil.rmtree(converted)
        (work / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")
        work.rename(destination)
    return t1


# --------------------------------------------------------------------------
# 3. Extract (FastSurfer)
# --------------------------------------------------------------------------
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


def read_measure(path: Path, name: str) -> float | None:
    """A '# Measure <name>, ..., <value>, <units>' header value, or None if absent."""
    for line in path.read_text().splitlines():
        if line.startswith(f"# Measure {name},"):
            return float(line.split(",")[3])
    return None


def read_etiv(path: Path) -> float:
    """Estimated total intracranial volume from the aseg.stats header."""
    for line in path.read_text().splitlines():
        if line.startswith("# Measure EstimatedTotalIntraCranialVol"):
            return float(line.split(",")[3])
    raise ValueError(f"{path}: no EstimatedTotalIntraCranialVol measure")


def brain_mask_volume(subject: Path) -> float:
    """Volume of FastSurfer's brain mask (mm^3), a head-size measure for seg-only runs."""
    import nibabel as nib
    import numpy as np

    mask = nib.load(subject / "mri" / "mask.mgz")
    voxel = float(np.prod(mask.header.get_zooms()[:3]))
    return float(np.count_nonzero(np.asarray(mask.dataobj))) * voxel


def extract_features(stats: Path) -> dict:
    """Regional features from a FastSurfer subject's stats folder.

    Full runs (segmentation + surfaces): aseg volumes, eTIV, and per-hemisphere DKT
    cortical volume and thickness. Segmentation-only runs (--seg-only): volumes of
    every aseg+DKT label (subcortical and cortical regions) and brain-mask volume.
    """
    # FastSurfer's aseg+DKT.stats is a Linux symlink to aseg+DKT.VINN.stats, which
    # Windows can't open, so read the real file when it exists.
    seg_stats = next((stats / name for name in ("aseg+DKT.VINN.stats", "aseg+DKT.stats")
                      if os.path.isfile(stats / name)), None)
    if not os.path.isfile(stats / "aseg.stats") and seg_stats is not None:
        values = read_stats(seg_stats, "StructName", {"Volume_mm3": "volume_mm3"}, "asegdkt")
        values["mri_brainmask_mm3"] = read_measure(seg_stats, "Mask") or brain_mask_volume(stats.parent)
        return values
    values = read_stats(stats / "aseg.stats", "StructName",
                        {"Volume_mm3": "volume_mm3"}, "aseg")
    values["mri_eTIV_mm3"] = read_etiv(stats / "aseg.stats")
    for hemi in ("lh", "rh"):
        values.update(read_stats(stats / f"{hemi}.aparc.DKTatlas.mapped.stats",
                                 "StructName",
                                 {"GrayVol": "volume_mm3", "ThickAvg": "thickness_mm"},
                                 hemi))
    return values


def run_fastsurfer(t1: Path, scan: Scan, paths: Paths, args) -> dict:
    """Run FastSurfer (segmentation, plus surfaces unless --seg-only); return features."""
    destination = paths.fastsurfer / scan.location
    if destination.exists():
        return extract_features(destination / "stats")
    license_args = []
    if not args.seg_only:
        if not args.fs_license or not args.fs_license.is_file():
            raise ValueError("Supply an existing FreeSurfer license path with --fs-license")
        license_args = ["--fs_license", args.fs_license.resolve()]

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{scan.session}-", dir=destination.parent) as tmp:
        subject = Path(tmp) / scan.session
        run_command([args.fastsurfer, "--t1", t1.resolve(), "--sid", scan.session, "--sd", tmp,
                     *license_args, *(SEG_ONLY_ARGS if args.seg_only else []),
                     "--device", args.device, "--threads", str(args.threads)])
        features = extract_features(subject / "stats")
        subject.rename(destination)
    return features


# --------------------------------------------------------------------------
# 4. Export
# --------------------------------------------------------------------------
def write_csv(frame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".csv-", dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        frame.to_csv(staged, index=False)
        staged.replace(path)


def export_features(scans: list[Scan], paths: Paths, statuses: dict[Path, str]) -> None:
    """structure.csv for evaluation.py: Anonymized ID, study, then mri_* features only."""
    import pandas as pd

    rows, qc = [], []
    for scan in scans:
        stats = paths.fastsurfer / scan.location / "stats"
        status = statuses.get(scan.location)
        if stats.is_dir():
            try:
                rows.append({ID_COL: scan.patient, "study": scan.study, **extract_features(stats)})
                status = "ok"
            except (OSError, ValueError) as error:
                status = f"error: {error}"
        qc.append({ID_COL: scan.patient, "study": scan.study, "session": scan.session,
                   "t1_source": "scanner_rms" if scan.combined else "five_echo_rms",
                   "status": status or "not_run"})
    write_csv(pd.DataFrame(qc), paths.qc)
    if not rows:
        print("No finished FastSurfer subjects; structure.csv not written", file=sys.stderr)
        return
    frame = pd.DataFrame(rows)
    features = sorted(c for c in frame if c.startswith("mri_"))
    if any(c.startswith("mri_asegdkt_") for c in features) and any(
            c.startswith("mri_aseg_") for c in features):
        raise ValueError("Mix of --seg-only and full FastSurfer outputs; use one mode for everyone")
    incomplete = frame[features].isna().any(axis=1).sum()
    if incomplete:
        print(f"{incomplete} subjects lack some regions (left blank; imputed inside CV)",
              file=sys.stderr)
    write_csv(frame[[ID_COL, "study", *features]], paths.features)
    counts = frame["study"].value_counts().to_dict()
    print(f"Wrote {paths.features}: {len(frame)} people {counts}, {len(features)} features")


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def process_scans(scans: list[Scan], paths: Paths, args) -> dict[Path, str]:
    """Convert (and run FastSurfer unless --stage convert); keep going past failures."""
    dcm2niix = None  # looked up only if a scan still needs converting
    statuses: dict[Path, str] = {}
    for index, scan in enumerate(scans, start=1):
        print(f"[{index}/{len(scans)}] {scan.location}", flush=True)
        try:
            t1 = paths.nifti / scan.location / "T1w.nii.gz"
            if not t1.is_file():
                dcm2niix = dcm2niix or find_dcm2niix(args.dcm2niix)
            t1 = convert_scan(scan, paths, dcm2niix or "")
            statuses[scan.location] = "converted"
            if args.stage != "convert":
                run_fastsurfer(t1, scan, paths, args)
                statuses[scan.location] = "ok"
        except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
            print(f"{scan.location} Error: {error}", file=sys.stderr)
            statuses[scan.location] = f"error: {error}"
    failed = sum(s.startswith("error") for s in statuses.values())
    print(f"Finished: {len(scans) - failed} ok, {failed} failed (rerun to retry; finished "
          "subjects are skipped)")
    return statuses


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("discover", "convert", "extract", "export", "all"),
                        default="all", help="extract = convert + FastSurfer; all = extract + export")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--subject", action="append", default=[], metavar="ID",
                        help="limit processing to this Anonymized ID; repeat for several")
    parser.add_argument("--dcm2niix", help="path to dcm2niix (default: PATH or the venv's copy)")
    parser.add_argument("--fastsurfer", default="run_fastsurfer.sh",
                        help="executable or path to run_fastsurfer.sh")
    parser.add_argument("--fastsurfer-output", type=Path,
                        help="FastSurfer subjects folder (default: data/structural/fastsurfer)")
    parser.add_argument("--fs-license", type=Path, help="FreeSurfer license (not needed with --seg-only)")
    parser.add_argument("--seg-only", action="store_true",
                        help="FastSurfer segmentation only: regional volumes, no surfaces or "
                             "thickness; ~1-2 min per scan on a GPU instead of ~1 h")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be greater than 0")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    fastsurfer_dir = args.fastsurfer_output.expanduser().resolve() if args.fastsurfer_output else None
    paths = Paths(args.data_dir, fastsurfer_dir)

    if args.stage in ("extract", "export") and paths.scan_list.is_file():
        scans = read_scan_list(paths)
        print(f"Using {paths.scan_list}: {len(scans)} scans (run --stage discover to rebuild)")
    else:
        found = discover_scans(paths.data)
        scans = select_scans(found, paths)
        write_scan_list(scans, paths)
        studies = {study: sum(s.study == study for s in scans) for study in STUDIES}
        print(f"T1 sessions found: {len(found)}; one per labeled person: {len(scans)} {studies}")
    if args.stage == "discover":
        print(f"Scan list written to {paths.scan_list}")
        return

    if args.subject:
        unknown = set(args.subject) - {s.patient for s in scans}
        if unknown:
            raise ValueError(f"Not in the scan list: {', '.join(sorted(unknown))}")
        scans = [s for s in scans if s.patient in args.subject]

    statuses = {}
    if args.stage in ("convert", "extract", "all"):
        statuses = process_scans(scans, paths, args)
    if args.stage in ("export", "all") and not args.subject:
        export_features(scans, paths, statuses)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as error:
        sys.exit(f"Error: {error}")
