"""Smoke test: add vertebrae one by one and stop when the LOCAL deformation
of the polyrigid field blows up.

Each iteration keeps the first ``k`` caudal-to-cranial shared vertebrae and
deletes the rest on both sides before re-running the polyrigid fit on a
coarse grid. The MR stitch is cached once up-front and mutated in memory, so
only the polyrigid fit (and the per-pair CT prep) run inside the loop.

The deformation signal is the local Jacobian determinant of the displacement
field: ``det ≈ 1`` means rigid-like, ``|log det|`` grows with compression /
expansion. The culprit is the vertebra whose addition drives
``max |log det|`` through a "clearly large" threshold (default: 0.5 ≙ ±65 %
volumetric change) or doubles it vs. the previous iteration.

Default target: the pair the GUI was open on
(spinegan0002 / T2w-301_ct-204).

Writes intermediate per-iteration NIfTIs under
``/tmp/claude-1000/polyrigid_smoke/<subject>__<pair>/`` so the real
``registrated/`` tree is never touched.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

from TPTBox import Vertebra_Instance, to_nii
from register_t2w_to_ct import register_stitched_t2w_to_ct, stitch_t2w_for_subject

DEFAULT_DATASET = "/media/data/robert/datasets/dataset-spinegan_T2w_all"
DEFAULT_SUBJECT = "spinegan0002"
DEFAULT_PAIR = "T2w-301_ct-204"
# Jacobian-based thresholds. ``|log det J| = 1.0`` is a 2.7x local volume
# change — a visibly broken warp. The jump rule only triggers once the
# trajectory has left the ramp-up regime (prev_metric > JUMP_RAMPUP_GUARD):
# otherwise 1 → 2 vertebrae trip it spuriously.
ABS_LOGDET_MAX = 1.0
JUMP_FACTOR = 2.0
JUMP_RAMPUP_GUARD = 0.3


def _parse_pair(pair: str) -> tuple[str, str]:
    mr, ct = pair.split("_")
    return mr.split("-", 1)[1], ct.split("-", 1)[1]


def _collect_labels(dataset: Path, subject: str, pair: str) -> tuple[list[int], list[int]]:
    """Union of vert ids across MR stations; CT ids from the picked sequ."""
    _, ct_sequ = _parse_pair(pair)
    deriv = dataset / "derivative-spineps" / subject
    mr_ids: set[int] = set()
    for p in (deriv / "T2w").rglob("*_seg-vert_msk.nii.gz"):
        v = to_nii(p, seg=True)
        mr_ids |= {int(i) for i in v.unique() if 0 < int(i) < 100}
    ct_candidates = list((deriv / "CT").rglob(f"*sequ-{ct_sequ}*_seg-vert_msk.nii.gz"))
    if not ct_candidates:
        sys.exit(f"[smoke] no CT vert mask for sequ={ct_sequ} under {deriv/'CT'}")
    v = to_nii(ct_candidates[0], seg=True)
    ct_ids = {int(i) for i in v.unique() if 0 < int(i) < 100}
    return sorted(mr_ids), sorted(ct_ids)


def _anatomical_caudal_first(labels: list[int]) -> list[int]:
    order = Vertebra_Instance.order_dict()  # small = cranial
    return sorted(labels, key=lambda v: -order.get(v, 10_000))


def _mask_vert_to(vert, keep: set[int]):
    """Return an NII with only ``keep`` labels non-zero.

    ``vert`` is accepted as either an NII or a Path — the stitch cache hit
    returns Paths while a cold stitch returns NII objects.
    """
    v = to_nii(vert, seg=True)
    arr = v.get_seg_array()
    lut_cap = int(arr.max()) + 1
    lut = np.zeros(lut_cap, dtype=arr.dtype)
    for k in keep:
        if 0 < int(k) < lut_cap:
            lut[int(k)] = int(k)
    return v.set_array(lut[arr], seg=True)


def _jacobian_stats(reg) -> dict:
    """det(J) stats for the polyrigid field, computed on the fixed grid.

    J[i, j] = ∂ f[i] / ∂ x[j] in world (mm) units.  ``det = 1`` is rigid; the
    largest ``|log det|`` is the strongest local volume change.
    """
    f = reg.get_field()  # (D, H, W, 3)
    zx, zy, zz = (float(z) for z in reg.ref.zoom)
    cols: list[np.ndarray] = []
    for d in range(3):
        gx, gy, gz = np.gradient(f[..., d], zx, zy, zz)
        cols.append(np.stack([gx, gy, gz], axis=-1))
    J = np.stack(cols, axis=-2)  # (D, H, W, 3, 3)
    det = np.linalg.det(J)
    det = np.where(np.abs(det) < 1e-6, 1e-6, det)
    ldet = np.log(np.abs(det))
    return {
        "max_abs_logdet": float(np.abs(ldet).max()),
        "p99_abs_logdet": float(np.percentile(np.abs(ldet), 99)),
        "min_det": float(det.min()),
        "max_det": float(det.max()),
    }


def _max_disp_mm(reg) -> float:
    f = reg.get_field()
    x = reg._grid_world().reshape(*reg.ref.shape, 3)
    return float(np.linalg.norm(f - x, axis=-1).max())


def _build_review(all_ct: list[int], keep: set[int]) -> dict:
    """CT-side deletes only; MR-side we handle via in-memory masking."""
    rows: list[dict] = [
        {"side": "ct", "label": int(lbl)} for lbl in all_ct if int(lbl) not in keep
    ]
    return {
        "version": 1,
        "label_delete": rows,
        "label_remap": [],
        "wrong_wks": [],
        "overrides": {"iso_mm": None, "crop_margin_vox": None, "refine_independent": None},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--subject", default=DEFAULT_SUBJECT)
    ap.add_argument("--pair", default=DEFAULT_PAIR, help="T2w-<mr_sequ>_ct-<ct_sequ>")
    ap.add_argument("--iso-mm", type=float, default=3.0)
    ap.add_argument("--ddevice", default="cuda")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="cap the number of iterations (0 = all shared vertebrae)")
    ap.add_argument("--early-stop", action="store_true",
                    help="stop at the first culprit instead of running every step")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    mr_all, ct_all = _collect_labels(dataset, args.subject, args.pair)
    shared = sorted(set(mr_all) & set(ct_all))
    if not shared:
        sys.exit(f"[smoke] no shared labels: MR={mr_all} CT={ct_all}")
    ordered = _anatomical_caudal_first(shared)
    if args.max_steps > 0:
        ordered = ordered[: args.max_steps]
    names = {int(v.value): v.name for v in Vertebra_Instance}
    print(f"[smoke] MR labels={mr_all}")
    print(f"[smoke] CT labels={ct_all}")
    print(f"[smoke] shared ({len(ordered)} steps, caudal→cranial):",
          [f"{v}={names.get(v, '?')}" for v in ordered])

    out_root = Path(args.out_root or f"/tmp/claude-1000/polyrigid_smoke/{args.subject}__{args.pair}")
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = out_root / "_mr_cache"
    cache_dir.mkdir(exist_ok=True)

    print("[smoke] pre-stitching MR once (pristine, no deletes)…")
    t0 = time.time()
    mr_img, mr_vert_pristine, mr_sub, _ = stitch_t2w_for_subject(
        args.dataset, args.subject,
        derivative_name="derivative-spineps",
        delete_mr=None, remap_mr=None,
        out_dir=cache_dir, verbose=False,
    )
    print(f"[smoke] pre-stitch done in {time.time()-t0:.1f}s")

    _, ct_sequ = _parse_pair(args.pair)
    prev_metric: float | None = None
    rows: list[dict] = []
    for k, add_label in enumerate(ordered, start=1):
        kept = set(ordered[:k])
        review = _build_review(ct_all, kept)
        iter_dir = out_root / f"k{k:02d}_add{add_label}"
        iter_dir.mkdir(exist_ok=True)
        mr_vert_masked = _mask_vert_to(mr_vert_pristine, kept)
        t0 = time.time()
        res = register_stitched_t2w_to_ct(
            args.dataset, args.subject,
            ct_sequ=ct_sequ,
            out_dir=iter_dir, iso_mm=args.iso_mm,
            ddevice=args.ddevice, gpu=args.gpu,
            review=review,
            stitched=(mr_img, mr_vert_masked, mr_sub),
            verbose=False,
        )
        reg = res.reg
        jac = _jacobian_stats(reg)
        max_d = _max_disp_mm(reg)
        per_v = reg.rigid_residual()
        max_rr = max(per_v.values()) if per_v else 0.0
        dt = time.time() - t0
        metric = jac["max_abs_logdet"]
        flag = ""
        is_abs = metric > ABS_LOGDET_MAX
        is_jump = (
            prev_metric is not None
            and prev_metric > JUMP_RAMPUP_GUARD
            and metric > prev_metric * JUMP_FACTOR
        )
        if is_abs or is_jump:
            why = "|log det| > %.2f" % ABS_LOGDET_MAX if is_abs else "%.1fx jump" % JUMP_FACTOR
            flag = f"  <-- CULPRIT ({why})"
        rows.append({
            "k": k, "added": add_label, "added_name": names.get(add_label, "?"),
            "kept": sorted(int(x) for x in kept),
            "max_abs_logdet": round(metric, 3),
            "min_det": round(jac["min_det"], 3),
            "max_det": round(jac["max_det"], 3),
            "max_disp_mm": round(max_d, 2),
            "max_rigid_residual_mm": round(max_rr, 2),
            "per_vert_residual_mm": {int(i): round(v, 2) for i, v in per_v.items()},
            "t_s": round(dt, 1),
            "culprit": bool(flag),
        })
        print(
            f"[k{k:02d}] +{add_label:>2}={names.get(add_label, '?'):<4} "
            f"|log det|_max={metric:5.3f} det∈[{jac['min_det']:5.2f},{jac['max_det']:5.2f}] "
            f"max_disp={max_d:6.1f}mm max_rig_res={max_rr:5.2f}mm t={dt:5.1f}s{flag}"
        )
        (out_root / "summary.json").write_text(json.dumps(rows, indent=2))
        prev_metric = metric
        if flag and args.early_stop:
            break

    print(f"[smoke] summary: {out_root/'summary.json'}")
    if len(rows) >= 2:
        jumps = []
        for a, b in zip(rows[:-1], rows[1:]):
            jumps.append((b["max_abs_logdet"] - a["max_abs_logdet"], b["added"], b["added_name"], b["k"]))
        jumps.sort(reverse=True)
        print("[smoke] top jumps in max |log det|:")
        for d, lbl, nm, k in jumps[:5]:
            print(f"  k{k:02d} +{lbl}={nm}: Δ={d:+.3f}")


if __name__ == "__main__":
    main()
