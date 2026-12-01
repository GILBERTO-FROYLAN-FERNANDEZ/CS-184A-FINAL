"""Checks for the T1 pipeline pieces that run without FastSurfer or real scans.

Run:  python -m unittest tests.test_structural_mri
"""
import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from src.preprocessing.structural_mri import combine_echoes, extract_features

ASEG = """# Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total Intracranial Volume, 1500000.000000, mm^3
# ColHeaders  Index SegId NVoxels Volume_mm3 StructName normMean
  1   4  9000  9000.0  Left-Lateral-Ventricle  30.0
  2  17  4100  4100.5  Left-Hippocampus  75.0
"""
APARC = """# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd
caudalanteriorcingulate 1500 1000 2900 2.61 0.5
insula 3000 2100 6800 2.95 0.6
"""


def _echo(path: Path, value: float, te: float) -> None:
    nib.save(nib.Nifti1Image(np.full((4, 4, 3), value, np.float32), np.eye(4)), path)
    path.with_name(path.name.removesuffix(".nii.gz") + ".json").write_text(json.dumps({"EchoTime": te}))


class StructuralMRITest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_extract_features_reads_volumes_thickness_and_etiv(self):
        (self.tmp / "aseg.stats").write_text(ASEG)
        for hemi in ("lh", "rh"):
            (self.tmp / f"{hemi}.aparc.DKTatlas.mapped.stats").write_text(APARC)
        features = extract_features(self.tmp)
        self.assertEqual(features["mri_eTIV_mm3"], 1_500_000.0)
        self.assertEqual(features["mri_aseg_Left-Hippocampus_volume_mm3"], 4100.5)
        self.assertEqual(features["mri_lh_insula_thickness_mm"], 2.95)
        self.assertEqual(features["mri_rh_caudalanteriorcingulate_volume_mm3"], 2900)
        self.assertEqual(len(features), 1 + 2 + 2 * 2 * 2)

    def test_extract_features_seg_only(self):
        stats, mri = self.tmp / "stats", self.tmp / "mri"
        stats.mkdir(); mri.mkdir()
        (stats / "aseg+DKT.stats").write_text(
            "# ColHeaders  Index SegId NVoxels Volume_mm3 StructName\n"
            "  1  17  4100  4100.5  Left-Hippocampus\n"
            "  2  1035  6800  6800.0  ctx-lh-insula\n")
        mask = np.zeros((10, 10, 10), np.uint8); mask[:5] = 1           # 500 voxels
        nib.save(nib.MGHImage(mask, np.diag([2.0, 1.0, 1.0, 1.0])), mri / "mask.mgz")
        features = extract_features(stats)
        self.assertEqual(features["mri_asegdkt_Left-Hippocampus_volume_mm3"], 4100.5)
        self.assertEqual(features["mri_asegdkt_ctx-lh-insula_volume_mm3"], 6800.0)
        self.assertEqual(features["mri_brainmask_mm3"], 1000.0)          # 500 voxels x 2 mm^3
        self.assertEqual(len(features), 3)

    def test_combine_echoes_is_root_mean_square(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        paths = [self.tmp / f"e{i}.nii.gz" for i in range(5)]
        for path, value, te in zip(paths, values, [0.00164, 0.0035, 0.00536, 0.00722, 0.00908]):
            _echo(path, value, te)
        combine_echoes(paths, self.tmp / "T1w.nii.gz")
        combined = nib.load(self.tmp / "T1w.nii.gz").get_fdata()
        self.assertTrue(np.allclose(combined, np.sqrt(np.mean(np.square(values)))))

    def test_combine_echoes_rejects_incomplete_series(self):
        paths = [self.tmp / f"e{i}.nii.gz" for i in range(4)]
        for i, path in enumerate(paths):
            _echo(path, 1.0, 0.002 * (i + 1))
        with self.assertRaisesRegex(ValueError, "Expected 5 echo volumes"):
            combine_echoes(paths, self.tmp / "T1w.nii.gz")


if __name__ == "__main__":
    unittest.main()
