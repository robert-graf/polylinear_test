"""QC figure for a stitched-T2w -> CT polyrigid registration.

Uses TPTBox's spine snapshot templates. Produces two PNGs:

- ``qc_mri_ct.png``: side-by-side MR (warped) vs CT, each shown with the
  **other** image's segmentation + Corpus POI. If registration is good both
  panels show the overlay sitting on the same vertebrae.
- ``qc_overlay.png``: CT with the WARPED MR labels + Corpus-only POIs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from TPTBox import POI, Location
from TPTBox.spine.snapshot2D import Snapshot_Frame, create_snapshot

from register_t2w_to_ct import RegistrationResult, register_stitched_t2w_to_ct


def _corpus_only(poi: POI) -> POI:
    """Keep only Vertebra_Corpus (sub-region 50) entries."""
    return poi.extract_subregion(Location.Vertebra_Corpus)


def make_figure(res: RegistrationResult, out_dir: Path, title: str) -> list[Path]:
    """Write two QC snapshots. Returns their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mrict = out_dir / "qc_mri_ct.png"
    out_overlay = out_dir / "qc_overlay.png"

    ct_corpus = _corpus_only(res.ct_poi)
    mr_corpus = _corpus_only(res.warped_t2w_poi)

    # Side-by-side: MR with CT's vert seg + CT corpus POIs; CT with warped
    # MR's vert seg + warped MR corpus POIs. The two panels should show the
    # same vertebrae at the same positions if the registration is good.
    frame_mr = Snapshot_Frame(
        image=res.warped_t2w,
        segmentation=res.ct_vert,
        centroids=ct_corpus,
        mode="MRI",
        sagittal=True,
        coronal=True,
        axial=False,
        crop_msk=False,
        alpha=0.35,
        title="T2w warped + CT vert seg",
    )
    frame_ct = Snapshot_Frame(
        image=res.ct,
        segmentation=res.warped_t2w_vert,
        centroids=mr_corpus,
        mode="CT",
        sagittal=True,
        coronal=True,
        axial=False,
        crop_msk=False,
        alpha=0.35,
        title="CT + warped T2w vert seg",
    )
    create_snapshot(out_mrict, [frame_mr, frame_ct])
    print(f"[fig] wrote {out_mrict}")

    # Overlay: CT image + warped MR vert mask + warped MR Corpus POIs.
    frame_overlay = Snapshot_Frame(
        image=res.ct,
        segmentation=res.warped_t2w_vert,
        centroids=mr_corpus,
        mode="CT",
        sagittal=True,
        coronal=True,
        axial=False,
        crop_msk=False,
        alpha=0.35,
        title=title,
    )
    create_snapshot(out_overlay, [frame_overlay])
    print(f"[fig] wrote {out_overlay}")
    return [out_mrict, out_overlay]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/media/data/robert/datasets/dataset-spinegan_T2w_all")
    ap.add_argument("--subject", default="spinegan0001")
    ap.add_argument("--iso-mm", type=float, default=2.0)
    ap.add_argument("--ddevice", default="cuda")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path("output") / args.subject
    res = register_stitched_t2w_to_ct(
        args.dataset, args.subject,
        out_dir=out_dir, iso_mm=args.iso_mm, ddevice=args.ddevice, gpu=args.gpu,
    )
    rigid_res = res.reg.rigid_residual()
    print("[fig] rigid residual mm:", {k: round(v, 3) for k, v in rigid_res.items()})
    title = f"{args.subject}: stitched T2w -> CT (iso {args.iso_mm} mm, warped labels on CT)"
    make_figure(res, out_dir, title)
