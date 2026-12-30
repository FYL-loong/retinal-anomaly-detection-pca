"""Frozen tasks 1–5, fully label-free at inference."""

import sys, json
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE / "core"
sys.path[:0] = [str(CORE), str(HERE / "定位"), str(HERE / "血管")]
import run_pipeline as p
import refine_centers as loc
import vessel_ops as vessel
from retina import normalize


class Preprocessor:
    def __init__(self, threads=3):
        cv2.setNumThreads(1)
        p.torch.set_num_threads(threads)
        self.detector = p.CenterDetector(
            str(p.OD_MODEL), str(p.FCT_MODEL), str(p.ALIGNMENT_REF)
        )
        self.landmarks = p.load_dual_reference(p.ALIGNMENT_REF)["landmarks_512"]
        ref = p.ImagePreprocessor.pad_to_square(p.imread_unicode(str(p.COLOR_REF)))
        self.reference = ref[p.fov_mask(ref)]
        self.net = p.load_model(str(p.VESSEL_MODEL), "cpu").to(
            memory_format=p.torch.channels_last
        )

    def __call__(self, image):
        raw = p.fov_mask(image)
        small = p.ImagePreprocessor.pad_to_square(image)
        base = np.asarray(self.detector.detect(small))
        mirrored = np.asarray(self.detector.detect(cv2.flip(small, 1)))
        mirrored[:, 0] = 511 - mirrored[:, 0]
        config = json.loads((HERE / "定位/locked.json").read_text(encoding="utf8"))
        corrected = loc.refine(loc.build(small, [base, mirrored]), config)
        attempts = [("locked", corrected), ("base", base), ("mirrored", mirrored)]
        for method, centers in attempts:
            try:
                fov, trace = p.align_photo(centers, raw, self.landmarks)
            except (ValueError, cv2.error):
                continue
            valid = fov > 0
            if valid[90:, 8:444].sum() < 100:
                continue
            im = normalize(small, trace["matrix"], valid, self.reference)
            mask, _ = vessel.segment(self.net, im, valid)
            fixed = vessel.fill(im, mask)[0]
            return dict(
                im=im,
                v=mask,
                fixed=fixed,
                fov=valid,
                m=np.array(trace["matrix"]),
                common=p.ImagePreprocessor.pad_to_square(raw.astype("uint8")) > 0,
                centers=centers,
                method=method,
                raw_centers=base,
            )
        return None
