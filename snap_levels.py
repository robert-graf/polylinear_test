"""Per-vertebra axial QC snapshots.

For each registered pair under ``<dataset>/registrated/<subject>/[ses-X/]<pair>/``
this walks every vertebra present in both the CT and warped-MR vert masks and
renders a 2x3 figure showing:

  row 1: CT image slice   with MR vertebra mask overlaid
  row 2: MR image slice   with CT vertebra mask overlaid

at three axial z-positions through that vertebra (25%, 50%, 75% of its z-extent).
Output lands in::

  <dataset>/registrated/snap/level_<VERT_NAME>/<subject>__<pair>__<VERT_NAME>.png

The naming matches the review site's ``_LINK_SPLIT`` convention so a future
flat-symlink gallery per level would work the same way.

Independent of the sweep. Run on one subject at a time; test on ``spinegan0002``::

    python snap_levels.py --dataset /media/data/robert/datasets/dataset-spinegan_T2w_all \
                          --subject spinegan0002
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from TPTBox import Print_Logger, Vertebra_Instance, to_nii

log = Print_Logger()

# matplotlib non-interactive backend; keep each figure small.
plt.rcParams["figure.dpi"] = 110


# --- discovery -----------------------------------------------------------------

_PAIR_RE = re.compile(r"^T2w-[^_]+_ct-[^_]+$")


def _iter_pair_dirs(dataset: Path, subject: str):
    """Yield every ``.../registrated/<subject>/[ses-X/]<pair>/`` directory."""
    subj_root = dataset / "registrated" / subject
    if not subj_root.is_dir():
        return
    # Spinegan: <subject>/ses-X/<pair>/, also supports a flat <subject>/<pair>/.
    for p in sorted(subj_root.rglob("*")):
        if p.is_dir() and _PAIR_RE.match(p.name):
            yield p


def _pick(files: list[Path], must: list[str]) -> Path | None:
    """Pick the first file whose basename contains every token in ``must``."""
    for f in files:
        if all(t in f.name for t in must):
            return f
    return None


def _list_subdir_ci(pair_dir: Path, name: str) -> list[Path]:
    """List files in ``pair_dir/<name>`` case-insensitively (handles nova's lowercase ``ct/``)."""
    for child in pair_dir.iterdir() if pair_dir.is_dir() else []:
        if child.is_dir() and child.name.lower() == name.lower():
            return list(child.iterdir())
    return []


def _pair_files(pair_dir: Path) -> dict[str, Path] | None:
    """Locate CT image, CT vert, MR inphase, MR vert inside a pair folder.

    Falls back to a sibling session with the same pair name when the pair's own
    ``CT`` or ``T2w`` folder is empty — nova splits the two modalities across
    separate sessions (CT in ses-20240827/<pair>/ct/, MR in ses-20240715/<pair>/T2w/).
    """
    ct_files = _list_subdir_ci(pair_dir, "CT")
    mr_files = _list_subdir_ci(pair_dir, "T2w")
    if not ct_files or not mr_files:
        for sibling in sorted(pair_dir.parent.parent.rglob(pair_dir.name)):
            if sibling == pair_dir:
                continue
            if not ct_files:
                ct_files = _list_subdir_ci(sibling, "CT")
            if not mr_files:
                mr_files = _list_subdir_ci(sibling, "T2w")
            if ct_files and mr_files:
                break
    ct_img = _pick(ct_files, ["_ct.nii.gz"])
    ct_vert = _pick(ct_files, ["_seg-vert_msk.nii.gz"])
    mr_img = _pick(mr_files, ["part-inphase", "_dixon.nii.gz"]) \
        or _pick(mr_files, ["part-inphase", "_T2w.nii.gz"])
    mr_vert = _pick(mr_files, ["_seg-vert_msk.nii.gz"])
    if None in (ct_img, ct_vert, mr_img, mr_vert):
        return None
    return {"ct": ct_img, "ct_vert": ct_vert, "mr": mr_img, "mr_vert": mr_vert}


# --- rendering ----------------------------------------------------------------

def _window_ct(arr: np.ndarray, mode: str = "CT") -> np.ndarray:
    """TPTBox-style CT windowing (matches ``snapshot_modular`` wdw_hbone/wdw_sbone).

    - ``"CT"``  (hard-bone, default): vmin=-200, vmax=1000. Makes vertebrae crisp
      against flat soft-tissue background, kills the reconstruction noise that a
      soft-tissue window amplifies.
    - ``"CTs"`` (soft-bone): vmin=-500, vmax=1300.
    """
    if mode == "CTs":
        lo, hi = -500.0, 1300.0
    else:
        lo, hi = -200.0, 1000.0
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _window_mr(arr: np.ndarray) -> np.ndarray:
    """TPTBox-style MR windowing: vmin=0, vmax=99th percentile of non-zero voxels."""
    nz = arr[arr > 0]
    if nz.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    hi = float(np.percentile(nz, 99.0))
    if hi <= 0:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / hi, 0.0, 1.0)


def _z_slices_of_label(vert_a: np.ndarray, vert_b: np.ndarray, label: int) -> list[int] | None:
    """Pick three z-slices (axial, last-axis) spanning where either mask has ``label``."""
    zs = np.where((vert_a == label).any(axis=(0, 1)) | (vert_b == label).any(axis=(0, 1)))[0]
    if zs.size == 0:
        return None
    lo, hi = int(zs.min()), int(zs.max())
    if hi - lo < 2:
        # thin vertebra, just repeat the middle slice
        return [lo, (lo + hi) // 2, hi]
    return [
        lo + int(round(0.25 * (hi - lo))),
        lo + int(round(0.50 * (hi - lo))),
        lo + int(round(0.75 * (hi - lo))),
    ]


def _xy_bbox_of_label(
    ctv: np.ndarray, mrv: np.ndarray, label: int, zs: list[int], margin_vox: int,
) -> tuple[int, int, int, int]:
    """In-plane bbox (x0, x1, y0, y1) around the union of the vertebra's voxels across ``zs``.

    Padded by ``margin_vox`` on each side and clipped to the array's XY shape.
    Falls back to the full plane if the label is absent in both masks across ``zs``.
    """
    X, Y, _ = ctv.shape
    present = (ctv[:, :, zs] == label) | (mrv[:, :, zs] == label)
    if not present.any():
        return 0, X, 0, Y
    xs = np.where(present.any(axis=(1, 2)))[0]
    ys = np.where(present.any(axis=(0, 2)))[0]
    x0 = max(int(xs.min()) - margin_vox, 0)
    x1 = min(int(xs.max()) + margin_vox + 1, X)
    y0 = max(int(ys.min()) - margin_vox, 0)
    y1 = min(int(ys.max()) + margin_vox + 1, Y)
    return x0, x1, y0, y1


def _axial_canvas(img: np.ndarray, z: int, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Return the cropped axial slice as a 2D array ready for ``imshow``.

    Reoriented data: z = axis 2 (S-I). ``arr[x0:x1, y0:y1, z]`` has shape
    (R-L, A-P) for RAS. Transpose + flipud gives rows=anterior-at-top,
    cols=right-at-left for standard radiological axial view.
    """
    x0, x1, y0, y1 = bbox
    return np.flipud(img[x0:x1, y0:y1, z].T)


def _overlay_mask(ax, mask_slice: np.ndarray, color: tuple[float, float, float], alpha: float = 0.45) -> None:
    if not mask_slice.any():
        return
    rgba = np.zeros((*mask_slice.shape, 4), dtype=np.float32)
    rgba[..., :3] = color
    rgba[..., 3] = mask_slice.astype(np.float32) * alpha
    ax.imshow(rgba, interpolation="nearest")


def _render_level(
    ct: np.ndarray, ctv: np.ndarray, mr: np.ndarray, mrv: np.ndarray,
    label: int, name: str, zs: list[int], out_path: Path, pair_key: str,
    *, margin_vox: int = 15,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bbox = _xy_bbox_of_label(ctv, mrv, label, zs, margin_vox)
    fig, axes = plt.subplots(2, 3, figsize=(6.0, 4.4), constrained_layout=True)
    fig.suptitle(f"{pair_key} :: {name} (label {label})", fontsize=9)
    ct_w = _window_ct(ct)
    mr_w = _window_mr(mr)
    for col, z in enumerate(zs):
        ct_s = _axial_canvas(ct_w, z, bbox)
        mr_s = _axial_canvas(mr_w, z, bbox)
        mrv_s = _axial_canvas(mrv == label, z, bbox)
        ctv_s = _axial_canvas(ctv == label, z, bbox)

        a = axes[0, col]
        a.imshow(ct_s, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        _overlay_mask(a, mrv_s, color=(1.0, 0.35, 0.35))  # MR mask in red on CT
        a.set_title(f"z={z}  CT + MR seg", fontsize=7)
        a.set_axis_off()

        b = axes[1, col]
        b.imshow(mr_s, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        _overlay_mask(b, ctv_s, color=(0.35, 0.65, 1.0))  # CT mask in blue on MR
        b.set_title(f"z={z}  MR + CT seg", fontsize=7)
        b.set_axis_off()

    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# --- per-pair driver ----------------------------------------------------------

def process_pair(
    dataset: Path, pair_dir: Path, *, subject: str, levels_root: Path,
    only_labels: set[int] | None = None,
) -> int:
    files = _pair_files(pair_dir)
    if files is None:
        log.on_warning(f"[levels] {pair_dir.relative_to(dataset)}: missing CT or MR files; skipped")
        return 0
    pair = pair_dir.name
    # The review server's Pairing.key is ``<subject-without-sub->__<pair>`` (parsed
    # from the snap-side symlink), so strip the ``sub-`` prefix here so that
    # per-vertebra snap filenames match what the server looks up.
    pair_key = f"{subject.removeprefix('sub-')}__{pair}"

    ct_nii = to_nii(files["ct"], seg=False).reorient(("R", "A", "S"), verbose=False)
    ctv_nii = to_nii(files["ct_vert"], seg=True).reorient(("R", "A", "S"), verbose=False)
    mr_nii = to_nii(files["mr"], seg=False).reorient(("R", "A", "S"), verbose=False)
    mrv_nii = to_nii(files["mr_vert"], seg=True).reorient(("R", "A", "S"), verbose=False)

    ct = ct_nii.get_array().astype(np.float32)
    ctv = ctv_nii.get_seg_array().astype(np.int32)
    mr = mr_nii.get_array().astype(np.float32)
    mrv = mrv_nii.get_seg_array().astype(np.int32)

    # Keep only full-vertebra labels (1-33); drop +100 (IVD) / +200 (endplate).
    shared = sorted(
        (set(np.unique(ctv)) & set(np.unique(mrv))) - {0}
    )
    shared = [int(v) for v in shared if 0 < int(v) < 100]
    if only_labels is not None:
        shared = [v for v in shared if v in only_labels]
    if not shared:
        log.on_warning(f"[levels] {pair_key}: no shared vertebra labels; skipped")
        return 0

    # Clean up stale per-vertebra PNGs for this pair from earlier sweeps where
    # the MR covered more levels. Without this, level_L1/..._L1.png etc. linger
    # after a re-sweep that shrank the pair's MR to fewer stations.
    n_deleted = 0
    for stale in levels_root.glob(f"level_*/{pair_key}__*.png"):
        try:
            stale.unlink()
            n_deleted += 1
        except OSError:
            pass
    if n_deleted:
        log.on_log(f"[levels] {pair_key}: deleted {n_deleted} stale snap(s)")

    n_written = 0
    for label in shared:
        try:
            name = Vertebra_Instance(label).name
        except ValueError:
            name = f"label-{label}"
        zs = _z_slices_of_label(ctv, mrv, label)
        if zs is None:
            continue
        out_path = levels_root / f"level_{name}" / f"{pair_key}__{name}.png"
        _render_level(ct, ctv, mr, mrv, label, name, zs, out_path, pair_key)
        n_written += 1
    log.on_ok(f"[levels] {pair_key}: wrote {n_written} per-vertebra snap(s)")
    return n_written


def process_subject(
    dataset: Path, subject: str, *, only_labels: set[int] | None = None,
) -> int:
    levels_root = dataset / "registrated" / "snap"
    total = 0
    pair_dirs = list(_iter_pair_dirs(dataset, subject))
    if not pair_dirs:
        log.on_warning(f"[levels] no pair dirs under {dataset / 'registrated' / subject}")
        return 0
    log.on_log(f"[levels] {subject}: {len(pair_dirs)} pair(s)")
    for pd in pair_dirs:
        total += process_pair(dataset, pd, subject=subject, levels_root=levels_root, only_labels=only_labels)
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--subject", required=True)
    ap.add_argument(
        "--labels",
        default=None,
        help="Comma-separated whitelist of vertebra labels (ints) to render. Default: all shared.",
    )
    args = ap.parse_args()

    only = None
    if args.labels:
        only = {int(x) for x in args.labels.split(",") if x.strip()}
    n = process_subject(args.dataset, args.subject, only_labels=only)
    log.on_ok(f"[levels] done: {n} snapshot(s) written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
