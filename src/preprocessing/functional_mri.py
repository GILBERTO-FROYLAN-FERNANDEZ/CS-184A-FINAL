"""
Preprocess resting-state functional MRI (fMRI) data from COBRE and
BrainGluSchi.

Perform motion correction and signal cleaning, then extract regional
time series using the 200-region Schaefer atlas.

Calculate pairwise correlations between regional time series to
generate a 200 x 200 functional connectivity matrix for each subject.

Exclude subjects with mean framewise displacement above 0.5 mm
(done by evaluation.py from motion.csv; see configs/config.yaml).

Runs natively in Python (ANTsPy + nilearn + dcm2niix); no FSL, fMRIPrep,
WSL or Docker needed. Run from the repo root:

    python -m src.preprocessing.people                       # once, before this
    python -m src.preprocessing.functional_mri --stage all --jobs 4
    python -m src.preprocessing.functional_mri --stage all --subject A00000300   # a few subjects

Stages (each is resumable: finished subjects are skipped)
---------------------------------------------------------
index         List resting scans from the zip directories (nothing extracted).
              One scan per person: first session; for people with two IDs,
              the primary ID's scan when it has one (data/features/people.csv).
convert       Extract one scan's DICOMs to a temp folder, keep the longest
              unbroken run of full volumes, convert with dcm2niix.
              A few BrainGluSchi scans have missing or header-only volumes.
preprocess    Drop the first 5 volumes; rigid motion correction (ANTs);
              Power framewise displacement; register the mean EPI to MNI152
              (ANTs SyN) and warp the series to 3 mm; extract raw Schaefer-200
              parcel time series plus mean white-matter and CSF signals.
connectivity  Clean the parcel signals (detrend, 24 motion + WM + CSF
              regressors, 0.01-0.1 Hz band-pass, z-score), Pearson
              correlation, Fisher z. Writes a 200 x 200 matrix per subject.
export        data/features/connectivity/connectivity.csv  (19,900 edges)
              data/features/connectivity/connectivity_networks.csv (28 network means)
              data/features/motion.csv  (mean_fd_mm, read by evaluation.py)
              data/fmri/qc_summary.csv  (private, per-subject QC)

Cleaning is linear, so cleaning parcel averages equals averaging cleaned
voxels; keeping raw parcel signals lets cleaning choices change without
re-running registration.

All outputs are subject-level and live under data/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

ID_COL = "Anonymized ID"
STUDY_KEYS = {"COBRE": "cobre_07325", "BrainGluSchi": "braingluschi_20542"}
MRI_DIRS = {"COBRE": "cobre_mri", "BrainGluSchi": "braingluschi_mri"}
REST_FOLDER = re.compile(r"^(RSTpre|rest)_V01_R01(_\d+)?$")

DUMMY_VOLUMES = 5         # first volumes discarded (signal not yet at steady state)
MIN_VOLUMES = 120         # minimum usable volumes after discarding (4 min at TR 2 s)
FULL_FILE_FRACTION = 0.5  # DICOMs smaller than this fraction of the median are header-only
N_ROIS = 200
HEAD_RADIUS_MM = 50.0     # Power et al. (2012) framewise displacement
BAND = (0.01, 0.1)        # Hz
TISSUE_THRESHOLD = 0.95   # ICBM152 probability for WM / CSF masks
# Motion correction: mean-squares on every voxel. ANTs' default (Mattes on a
# random 20% sample) failed outright on 1-2 frames in ~10% of scans (70-degree
# "rotations", 128 mm FD spikes); same-modality EPI frames suit mean-squares.
MOTION_KWARGS = {"aff_metric": "meansquares", "aff_random_sampling_rate": 1.0}
IMPLAUSIBLE_ROTATION_RAD = 0.2   # ~11 degrees from the mean volume: a failed frame, not motion
IMPLAUSIBLE_TRANSLATION_MM = 10.0
PREPROCESS_VERSION = 2           # bump to redo preprocessing of finished subjects


# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
class Paths:
    def __init__(self, data_dir: Path):
        self.data = data_dir
        self.fmri = data_dir / "fmri"
        self.subjects = self.fmri / "subjects"
        self.templates = self.fmri / "templates"
        self.scan_list = self.fmri / "scan_list.csv"
        self.qc_summary = self.fmri / "qc_summary.csv"
        self.people = data_dir / "features" / "people.csv"
        self.connectivity_dir = data_dir / "features" / "connectivity"
        self.motion = data_dir / "features" / "motion.csv"

    def subject(self, sid: str) -> Path:
        return self.subjects / sid


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# 1. Index
# --------------------------------------------------------------------------
def _session_order(study: str, session: str) -> tuple[int, str]:
    pattern = r"Session_(\d+)" if study == "COBRE" else r"visit(\d+)"
    match = re.search(pattern, session)
    return (int(match.group(1)) if match else 10**6, session)


def list_rest_scans(paths: Paths) -> pd.DataFrame:
    """One row per resting scan folder found in the zips, with file counts."""
    rows = []
    for study, key in STUDY_KEYS.items():
        for zpath in sorted((paths.data / MRI_DIRS[study]).glob("scan_data*.zip")):
            scans: dict[tuple, list[int]] = defaultdict(list)
            with zipfile.ZipFile(zpath) as archive:
                for info in archive.infolist():
                    parts = info.filename.split("/")
                    if key not in parts or not info.filename.endswith(".dcm"):
                        continue
                    i = parts.index(key)
                    if len(parts) > i + 4 and REST_FOLDER.match(parts[i + 3]):
                        prefix = "/".join(parts[: i + 4]) + "/"
                        scans[(parts[i + 1], parts[i + 2], parts[i + 3], prefix)].append(info.file_size)
            for (sid, session, folder, prefix), sizes in scans.items():
                median = float(np.median(sizes))
                rows.append({
                    ID_COL: sid, "study": study, "session": session, "folder": folder,
                    "zip": zpath.name, "zip_folder": prefix, "n_files": len(sizes),
                    "n_full": int(sum(s >= FULL_FILE_FRACTION * median for s in sizes)),
                })
    return pd.DataFrame(rows)


def select_scans(scans: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    """One scan per labeled person (controls and schizophrenia only)."""
    from src.preprocessing.people import load_demographic_info

    if not paths.people.is_file():
        raise FileNotFoundError(f"{paths.people} not found; run `python -m src.preprocessing.people` first")
    people = pd.read_csv(paths.people, dtype=str)
    primary = dict(zip(people[ID_COL], people["primary_id"]))
    labels = load_demographic_info(paths.data)["label"]

    df = scans[scans[ID_COL].map(labels).notna()].copy()
    df["_session"] = [_session_order(s, x) for s, x in zip(df["study"], df["session"])]
    df = df.sort_values([ID_COL, "_session", "n_full", "folder"], ascending=[True, True, False, True])
    df = df.drop_duplicates(ID_COL).drop(columns="_session")  # first session, most complete run

    df["person"] = df[ID_COL].map(lambda x: primary.get(x, x))
    df["_is_primary"] = df[ID_COL].eq(df["person"])
    df = df.sort_values(["person", "_is_primary"], ascending=[True, False]).drop_duplicates("person")
    return df.drop(columns=["_is_primary"]).sort_values(ID_COL).reset_index(drop=True)


def stage_index(paths: Paths) -> pd.DataFrame:
    scans = list_rest_scans(paths)
    selected = select_scans(scans, paths)
    paths.fmri.mkdir(parents=True, exist_ok=True)
    selected.to_csv(paths.scan_list, index=False)
    log.info("Resting scans in zips: %d (%d IDs); selected one per labeled person: %d",
             len(scans), scans[ID_COL].nunique(), len(selected))
    log.info("Selected by study: %s", selected["study"].value_counts().to_dict())
    return selected


# --------------------------------------------------------------------------
# 2. Convert (DICOM -> NIfTI)
# --------------------------------------------------------------------------
def find_dcm2niix() -> str:
    exe = shutil.which("dcm2niix")
    if exe:
        return exe
    local = Path(sys.executable).parent / ("dcm2niix.exe" if os.name == "nt" else "dcm2niix")
    if local.is_file():
        return str(local)
    raise FileNotFoundError("dcm2niix not found (pip install dcm2niix inside the venv)")


def longest_run(numbers: list[int]) -> list[int]:
    """Longest run of consecutive integers (volumes without gaps)."""
    values = sorted(set(numbers))
    best, current = [], []
    for value in values:
        current = current + [value] if current and value == current[-1] + 1 else [value]
        if len(current) > len(best):
            best = current
    return best


def convert_one(row: dict, paths: Paths) -> dict:
    import pydicom

    sid = row[ID_COL]
    out = paths.subject(sid)
    status_file = out / "convert.json"
    if status_file.is_file():
        return read_json(status_file)

    out.mkdir(parents=True, exist_ok=True)
    result = {ID_COL: sid, "study": row["study"], "stage": "convert"}
    with TemporaryDirectory(prefix=".convert-", dir=out) as tmp:
        dicom_dir = Path(tmp) / "dicom"
        dicom_dir.mkdir()
        with zipfile.ZipFile(paths.data / MRI_DIRS[row["study"]] / row["zip"]) as archive:
            infos = [i for i in archive.infolist()
                     if i.filename.startswith(row["zip_folder"]) and i.filename.endswith(".dcm")]
            median = float(np.median([i.file_size for i in infos]))
            for info in infos:
                if info.file_size >= FULL_FILE_FRACTION * median:  # skip header-only files
                    target = dicom_dir / Path(info.filename).name  # flat: dcm2niix searches 5 levels
                    with archive.open(info) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)

        files = sorted(dicom_dir.glob("*.dcm"))
        acquisition = {f: int(pydicom.dcmread(f, stop_before_pixels=True).AcquisitionNumber) for f in files}
        run = set(longest_run(list(acquisition.values())))
        for f, number in acquisition.items():
            if number not in run:
                f.unlink()
        result.update(n_dicom=len(infos), n_full=len(files), n_contiguous=len(run))

        if len(run) - DUMMY_VOLUMES < MIN_VOLUMES:
            result["status"] = "too_few_volumes"
        else:
            nifti_dir = Path(tmp) / "nifti"
            nifti_dir.mkdir()
            proc = subprocess.run(
                [find_dcm2niix(), "-z", "y", "-b", "y", "-ba", "y", "-f", "bold", "-o", nifti_dir, dicom_dir],
                capture_output=True, text=True,
            )
            outputs = sorted(nifti_dir.glob("*.nii.gz"))
            if proc.returncode != 0 or len(outputs) != 1:
                result.update(status="dcm2niix_failed", detail=(proc.stdout + proc.stderr)[-500:])
            else:
                import nibabel as nib
                shape = nib.load(outputs[0]).shape
                if len(shape) != 4 or shape[3] != len(run):
                    result.update(status="unexpected_shape", detail=str(shape))
                else:
                    shutil.move(outputs[0], out / "bold.nii.gz")
                    shutil.move(outputs[0].with_name("bold.json"), out / "bold.json")
                    result.update(status="ok", shape=list(shape))
    write_json(status_file, result)
    return result


# --------------------------------------------------------------------------
# 3. Preprocess (motion correction, MNI registration, raw parcel signals)
# --------------------------------------------------------------------------
def prepare_templates(paths: Paths) -> dict[str, Path]:
    """One-time: MNI template, 3 mm reference grid, Schaefer atlas, WM/CSF masks."""
    import nibabel as nib
    from nilearn import datasets, image

    paths.templates.mkdir(parents=True, exist_ok=True)
    files = {name: paths.templates / f"{name}.nii.gz" for name in ("mni2", "ref3", "atlas", "wm", "csf")}
    labels_file = paths.templates / "atlas_labels.json"
    if all(f.is_file() for f in files.values()) and labels_file.is_file():
        return {**files, "labels": labels_file}

    nib.save(datasets.load_mni152_template(resolution=2), files["mni2"])
    ref3 = image.resample_img(nib.load(files["mni2"]), target_affine=np.diag([3, 3, 3]),
                              interpolation="continuous", force_resample=True, copy_header=True)
    nib.save(ref3, files["ref3"])

    atlas = datasets.fetch_atlas_schaefer_2018(n_rois=N_ROIS, yeo_networks=7, resolution_mm=2)
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in atlas.labels]
    names = [n for n in names if n.lower() != "background"]
    if len(names) != N_ROIS:
        raise ValueError(f"Expected {N_ROIS} Schaefer labels, got {len(names)}")
    nib.save(nib.load(atlas.maps), files["atlas"])
    labels_file.write_text(json.dumps(names), encoding="utf-8")

    icbm = datasets.fetch_icbm152_2009()
    for tissue in ("wm", "csf"):
        prob = image.resample_to_img(icbm[tissue], ref3, interpolation="continuous",
                                     force_resample=True, copy_header=True)
        mask = image.math_img(f"img > {TISSUE_THRESHOLD}", img=prob)
        nib.save(mask, files[tissue])
    return {**files, "labels": labels_file}


def rigid_parameters(transform_files: list) -> np.ndarray:
    """(T x 6) array: rotations about x, y, z (radians) and translations (mm)."""
    import ants
    from scipy.spatial.transform import Rotation

    rows = []
    for entry in transform_files:
        path = entry[0] if isinstance(entry, (list, tuple)) else entry
        params = np.asarray(ants.read_transform(path).parameters, dtype=float)
        matrix, translation = params[:9].reshape(3, 3), params[9:12]
        rows.append(np.r_[Rotation.from_matrix(matrix).as_euler("xyz"), translation])
        try:
            os.remove(path)
        except OSError:
            pass
    return np.vstack(rows)


def framewise_displacement(motion: np.ndarray) -> np.ndarray:
    """Power et al. 2012: sum of absolute differences, rotations as arc length on a 50 mm sphere."""
    delta = np.abs(np.diff(motion, axis=0))
    fd = delta[:, 3:].sum(axis=1) + HEAD_RADIUS_MM * delta[:, :3].sum(axis=1)
    return np.r_[0.0, fd]


def preprocess_one(sid: str, paths: Paths, templates: dict, threads: int) -> dict:
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(threads)
    import ants
    import nibabel as nib
    from nilearn.maskers import NiftiLabelsMasker

    out = paths.subject(sid)
    status_file = out / "preprocess.json"
    if status_file.is_file():
        previous = read_json(status_file)
        if previous.get("version") == PREPROCESS_VERSION:
            return previous
    converted = read_json(out / "convert.json") if (out / "convert.json").is_file() else {}
    if converted.get("status") != "ok":
        return {ID_COL: sid, "stage": "preprocess", "status": "not_converted"}

    sidecar = read_json(out / "bold.json")
    tr = float(sidecar["RepetitionTime"])

    bold = nib.load(out / "bold.nii.gz")
    trimmed = nib.Nifti1Image(np.asarray(bold.dataobj, dtype=np.float32)[..., DUMMY_VOLUMES:], bold.affine, bold.header)
    with TemporaryDirectory(prefix=".preprocess-", dir=out) as tmp:
        trimmed_path = Path(tmp) / "bold_trimmed.nii.gz"
        nib.save(trimmed, trimmed_path)
        series = ants.image_read(str(trimmed_path))

        mean = ants.get_average_of_timeseries(series)
        mc = ants.motion_correction(series, fixed=mean, type_of_transform="Rigid", **MOTION_KWARGS)
        motion = rigid_parameters(mc["motion_parameters"])
        fd = framewise_displacement(motion)
        implausible = int(((np.abs(motion[:, :3]) > IMPLAUSIBLE_ROTATION_RAD).any(axis=1)
                           | (np.abs(motion[:, 3:]) > IMPLAUSIBLE_TRANSLATION_MM).any(axis=1)).sum())

        mni = ants.image_read(str(templates["mni2"]))
        ref3 = ants.image_read(str(templates["ref3"]))
        mean_mc = ants.get_average_of_timeseries(mc["motion_corrected"])
        reg = ants.registration(fixed=mni, moving=mean_mc, type_of_transform="SyN")
        warped = ants.apply_transforms(fixed=ref3, moving=mc["motion_corrected"],
                                       transformlist=reg["fwdtransforms"], imagetype=3)
        for path in reg["fwdtransforms"] + reg["invtransforms"]:
            try:
                os.remove(path)
            except OSError:
                pass

        warped_path = Path(tmp) / "bold_mni3.nii.gz"
        ants.image_write(warped, str(warped_path))
        warped_img = nib.load(warped_path)

        mean_mni = ants.get_average_of_timeseries(warped)
        similarity = float(np.corrcoef(mean_mni.numpy().ravel(), ref3.numpy().ravel())[0, 1])
        ants.image_write(mean_mni, str(out / "mean_epi_mni3.nii.gz"))

        masker = NiftiLabelsMasker(labels_img=str(templates["atlas"]), standardize=False,
                                   resampling_target="data", keep_masked_labels=True)
        raw = masker.fit_transform(warped_img)  # (T x 200), no cleaning yet
        data = np.asarray(warped_img.dataobj, dtype=np.float32)
        tissue = {}
        for name in ("wm", "csf"):
            mask = np.asarray(nib.load(templates[name]).dataobj) > 0
            tissue[name] = data[mask].mean(axis=0)

    if raw.shape != (len(fd), N_ROIS):
        raise ValueError(f"{sid}: unexpected parcel signal shape {raw.shape}")
    np.save(out / "parcel_signals.npy", raw.astype(np.float32))
    pd.DataFrame(np.c_[motion, fd, tissue["wm"], tissue["csf"]],
                 columns=["rot_x", "rot_y", "rot_z", "trans_x", "trans_y", "trans_z", "fd", "wm", "csf"]
                 ).to_csv(out / "confounds.tsv", sep="\t", index=False)

    flat = int((raw.std(axis=0) < 1e-6).sum())
    result = {
        ID_COL: sid, "study": converted["study"], "stage": "preprocess", "status": "ok",
        "version": PREPROCESS_VERSION, "n_implausible_frames": implausible, "tr": tr, "n_volumes": int(len(fd)), "mean_fd_mm": float(fd[1:].mean()),
        "max_fd_mm": float(fd.max()), "pct_fd_over_0.5": float((fd > 0.5).mean() * 100),
        "mni_similarity": similarity, "n_flat_parcels": flat,
    }
    write_json(status_file, result)
    try:
        save_snapshot(out / "mean_epi_mni3.nii.gz", out / "qc_mni.png", sid)
    except Exception as error:  # QC picture is optional
        log.warning("%s: snapshot failed: %s", sid, error)
    return result


def save_snapshot(image_path: Path, png: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from nilearn import datasets, plotting

    display = plotting.plot_anat(str(image_path), display_mode="ortho", title=title, dim=0)
    display.add_contours(datasets.load_mni152_brain_mask(resolution=2), levels=[0.5], colors="r")
    display.savefig(str(png))
    display.close()


# --------------------------------------------------------------------------
# 4. Connectivity
# --------------------------------------------------------------------------
def confound_matrix(confounds: pd.DataFrame) -> np.ndarray:
    """24 motion regressors (6 params, derivatives, squares of both) + WM + CSF."""
    motion = confounds[["rot_x", "rot_y", "rot_z", "trans_x", "trans_y", "trans_z"]].to_numpy()
    derivative = np.vstack([np.zeros((1, 6)), np.diff(motion, axis=0)])
    return np.c_[motion, derivative, motion**2, derivative**2, confounds[["wm", "csf"]].to_numpy()]


def connectivity_one(sid: str, paths: Paths) -> dict:
    from nilearn.signal import clean

    out = paths.subject(sid)
    pre = out / "preprocess.json"
    if not pre.is_file() or read_json(pre).get("status") != "ok":
        return {ID_COL: sid, "status": "not_preprocessed"}
    info = read_json(pre)
    raw = np.load(out / "parcel_signals.npy").astype(float)
    confounds = pd.read_csv(out / "confounds.tsv", sep="\t")

    flat = raw.std(axis=0) < 1e-6
    signals = clean(raw[:, ~flat], detrend=True, standardize="zscore_sample",
                    confounds=confound_matrix(confounds), low_pass=BAND[1], high_pass=BAND[0],
                    t_r=info["tr"])
    corr = np.full((N_ROIS, N_ROIS), np.nan)
    corr[np.ix_(~flat, ~flat)] = np.corrcoef(signals, rowvar=False)
    z = np.arctanh(np.clip(corr, -0.999999, 0.999999))
    np.fill_diagonal(z, 0.0)
    np.save(out / "connectivity_z.npy", z.astype(np.float32))
    return {ID_COL: sid, "status": "ok"}


# --------------------------------------------------------------------------
# 5. Export
# --------------------------------------------------------------------------
def short_names(labels_file: Path) -> list[str]:
    names = json.loads(labels_file.read_text(encoding="utf-8"))
    return [n.replace("7Networks_", "") for n in names]


def stage_export(paths: Paths, templates: dict) -> None:
    selected = pd.read_csv(paths.scan_list, dtype={ID_COL: str})
    names = short_names(templates["labels"])
    networks = [n.split("_")[1] for n in names]  # LH_Vis_1 -> Vis
    iu = np.triu_indices(N_ROIS, k=1)
    edge_names = [f"fc_{names[i]}__{names[j]}" for i, j in zip(*iu)]
    net_order = list(dict.fromkeys(networks))
    net_idx = {n: np.array([k for k, m in enumerate(networks) if m == n]) for n in net_order}

    qc_rows, edge_rows, net_rows, motion_rows = [], [], [], []
    for sid, study in zip(selected[ID_COL], selected["study"]):
        out = paths.subject(sid)
        record = {ID_COL: sid, "study": study}
        for stage in ("convert", "preprocess"):
            f = out / f"{stage}.json"
            info = read_json(f) if f.is_file() else {"status": "not_run"}
            record[f"{stage}_status"] = info.get("status")
            if stage == "preprocess":
                record.update({k: info.get(k) for k in ("tr", "n_volumes", "mean_fd_mm", "max_fd_mm",
                                                         "pct_fd_over_0.5", "mni_similarity", "n_flat_parcels",
                                                         "n_implausible_frames")})
        qc_rows.append(record)
        matrix_file = out / "connectivity_z.npy"
        if not matrix_file.is_file():
            continue
        z = np.load(matrix_file).astype(float)
        edge_rows.append([sid, study, *z[iu]])
        net_values = {}
        for a_i, a in enumerate(net_order):
            for b in net_order[a_i:]:
                block = z[np.ix_(net_idx[a], net_idx[b])]
                if a == b:
                    block = block[np.triu_indices(len(net_idx[a]), k=1)]
                net_values[f"net_{a}__{b}"] = float(np.nanmean(block))
        net_rows.append({ID_COL: sid, "study": study, **net_values})
        motion_rows.append({ID_COL: sid, "mean_fd_mm": record["mean_fd_mm"]})

    paths.connectivity_dir.mkdir(parents=True, exist_ok=True)
    qc = pd.DataFrame(qc_rows)
    qc.to_csv(paths.qc_summary, index=False)
    pd.DataFrame(edge_rows, columns=[ID_COL, "study", *edge_names]).to_csv(
        paths.connectivity_dir / "connectivity.csv", index=False, float_format="%.5f")
    pd.DataFrame(net_rows).to_csv(paths.connectivity_dir / "connectivity_networks.csv",
                                  index=False, float_format="%.5f")
    pd.DataFrame(motion_rows).to_csv(paths.motion, index=False)

    # Aggregate summary only
    log.info("Exported %d subjects with connectivity", len(edge_rows))
    log.info("Convert status: %s", qc["convert_status"].value_counts().to_dict())
    log.info("Preprocess status: %s", qc["preprocess_status"].value_counts().to_dict())
    ok = qc[qc["preprocess_status"] == "ok"]
    if len(ok):
        log.info("Mean FD (mm): median %.3f, >0.5 mm: %d of %d; MNI similarity: min %.3f, median %.3f",
                 ok["mean_fd_mm"].median(), int((ok["mean_fd_mm"] > 0.5).sum()), len(ok),
                 ok["mni_similarity"].min(), ok["mni_similarity"].median())
        failed = int((ok["n_implausible_frames"].fillna(0) > 0).sum())
        (log.warning if failed else log.info)(
            "Scans with implausible motion frames (failed registration): %d", failed)
    if net_rows:
        nets = pd.DataFrame(net_rows)
        within = np.mean([nets[f"net_{n}__{n}"].mean() for n in net_order])
        between = np.mean([nets[c].mean() for c in nets if c.startswith("net_")
                           and c.split("__")[0][4:] != c.split("__")[1]])
        log.info("Sanity: mean within-network z %.3f vs between-network z %.3f", within, between)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def run_parallel(func, items: list, jobs: int, **kwargs) -> list[dict]:
    from joblib import Parallel, delayed

    results = Parallel(n_jobs=jobs, verbose=5)(delayed(_safe)(func, item, **kwargs) for item in items)
    return results


def _safe(func, item, **kwargs) -> dict:
    try:
        return func(item, **kwargs)
    except Exception as error:  # one bad subject must not stop the batch
        sid = item[ID_COL] if isinstance(item, dict) else item
        return {ID_COL: sid, "status": f"error: {type(error).__name__}: {error}"[:300]}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="all",
                        choices=("index", "convert", "preprocess", "connectivity", "export", "all"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--subject", action="append", default=[], metavar="ID",
                        help="limit to these Anonymized IDs (repeatable)")
    parser.add_argument("--jobs", type=int, default=4, help="subjects processed in parallel")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    paths = Paths(args.data_dir)
    threads = max(1, (os.cpu_count() or 4) // max(1, args.jobs))

    if args.stage in ("index", "all") or not paths.scan_list.is_file():
        stage_index(paths)
    selected = pd.read_csv(paths.scan_list, dtype={ID_COL: str})
    if args.subject:
        unknown = set(args.subject) - set(selected[ID_COL])
        if unknown:
            raise SystemExit(f"Not in scan list: {sorted(unknown)}")
        selected = selected[selected[ID_COL].isin(args.subject)]
    rows = selected.to_dict("records")
    sids = [r[ID_COL] for r in rows]

    if args.stage in ("convert", "all"):
        results = run_parallel(convert_one, rows, args.jobs, paths=paths)
        log.info("Convert: %s", pd.Series([r.get("status") for r in results]).value_counts().to_dict())
    templates = prepare_templates(paths) if args.stage in ("preprocess", "export", "all") else None
    if args.stage in ("preprocess", "all"):
        results = run_parallel(preprocess_one, sids, args.jobs, paths=paths, templates=templates, threads=threads)
        log.info("Preprocess: %s", pd.Series([r.get("status") for r in results]).value_counts().to_dict())
        for r in results:
            if str(r.get("status", "")).startswith("error"):
                log.warning("%s", r["status"])
    if args.stage in ("connectivity", "all"):
        results = run_parallel(connectivity_one, sids, args.jobs, paths=paths)
        log.info("Connectivity: %s", pd.Series([r.get("status") for r in results]).value_counts().to_dict())
    if args.stage in ("export", "all"):
        stage_export(paths, templates or prepare_templates(paths))


if __name__ == "__main__":
    main()
