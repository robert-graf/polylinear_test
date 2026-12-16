"""Apply the station-label shift suggested by
``check_station_label_consistency.py --suggest`` and clean every downstream
cache / pair / snap so the next sweep rebuilds from the corrected labels.

This is a generalised version of the hand-written ``apply_79_v2.py`` /
``apply_70_v2.py`` scripts: LUT remap on the per-station vert mask,
mirroring across ``(0, 100, 200)`` offsets for vertebra / IVD / endplate
coherence, then rmtree/rm of the exact set of files the sweep otherwise
short-circuits on.

Usage:
    python fix_station_label_offsets.py --subject spinegan0023 --dry-run
    python fix_station_label_offsets.py --subjects 0016,0023,0063,0100,0110

Only acts on subjects the checker's ``--suggest`` would flag at the given
``--min-shift-mm``. A ``.bak2.nii.gz`` backup is written once per station
file if one does not already exist.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

from check_station_label_consistency import (
    Suggestion,
    _subject_stations,
    _suggest_subject,
    _STATION_RE,
    _name,
)


_OFFSETS = (0, 100, 200)  # base, +IVD, +endplate


def _apply_lut_shift(path: Path, mapping: dict[int, int]) -> tuple[list[int], list[int]]:
    """Rewrite ``path`` in place after applying ``mapping`` on base label
    and on its +100 (IVD) / +200 (endplate) mirrors. Creates ``path.bak2``
    on first touch. Returns (before, after) sorted base labels for logging."""
    bak = path.with_name(path.name.replace(".nii.gz", ".bak2.nii.gz"))
    if not bak.exists():
        shutil.copy2(path, bak)
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj).astype(np.int16)
    before = sorted(int(x) for x in np.unique(arr) if x and x < 100)
    out = arr.copy()
    for off in _OFFSETS:
        lut_cap = max(int(arr.max()) + 1,
                      max(k + off for k in mapping.keys()) + 1,
                      max(v + off for v in mapping.values()) + 1)
        lut = np.arange(lut_cap, dtype=np.int32)
        for k, v in mapping.items():
            lut[k + off] = v + off
        mask = (arr >= off) & (arr < off + 100)
        out[mask] = lut[arr[mask]]
    after = sorted(int(x) for x in np.unique(out) if x and x < 100)
    nib.Nifti1Image(out, img.affine, img.header).to_filename(path)
    return before, after


def _station_path(deriv_root: Path, subject: str, station: str) -> Path | None:
    """Locate the per-station vert_msk for (subject, station).

    Spinegan: ``<deriv>/<subject>/T2w/...``.
    Nova:     ``<deriv>/<subject>/ses-*/T2w/...``.
    """
    root = deriv_root / subject
    if not root.is_dir():
        return None
    for p in root.rglob("*_seg-vert_msk.nii.gz"):
        if "/T2w/" not in str(p):
            continue
        if "sequ-stitched" in p.name or ".bak" in p.name or ".old" in p.name:
            continue
        m = _STATION_RE.search(p.name)
        if m and m.group("sequ") == station:
            return p
    return None


def _rm(p: Path, dry: bool) -> None:
    if not (p.exists() or p.is_symlink()):
        return
    if p.is_dir() and not p.is_symlink():
        print(f"  {'[dry] ' if dry else ''}rmdir {p}")
        if not dry:
            shutil.rmtree(p)
    else:
        print(f"  {'[dry] ' if dry else ''}rm {p}")
        if not dry:
            os.remove(p)


def _invalidate_caches(dataset: Path, subject: str, dry: bool) -> None:
    """Remove every downstream artifact that would make the next sweep reuse
    pre-shift state. Matches the set in ``apply_79_v2.py`` /
    ``dedupe_ct_vert.py``.

    Nova's ``snap/side`` / ``snap/level_*`` files use the subject-without-sub-
    prefix (the review server's ``Pairing.key`` style), so glob both forms.
    """
    _rm(dataset / "_polyrigid" / subject, dry)
    deriv = dataset / "derivative-spineps" / subject
    for p in sorted(deriv.rglob("T2w/*sequ-stitched-*")):
        _rm(p, dry)
    raw_root = dataset / "rawdata-stitched" / subject
    if raw_root.exists():
        for p in sorted(raw_root.rglob("*sequ-stitched-*")):
            _rm(p, dry)
    reg_root = dataset / "registrated" / subject
    if reg_root.exists():
        for pair_dir in sorted(reg_root.rglob("T2w-*_ct-*")):
            if pair_dir.is_dir():
                _rm(pair_dir, dry)
    key_short = subject.removeprefix("sub-")
    for key in {subject, key_short}:
        for f in sorted((dataset / "registrated/snap/side").glob(f"{key}__*")):
            _rm(f, dry)
        for f in sorted((dataset / "registrated/snap").glob(f"level_*/{key}__*.png")):
            _rm(f, dry)


def _print_suggestion(s: Suggestion) -> None:
    pretty = ", ".join(f"{k}->{v}" for k, v in sorted(s.mapping.items()))
    print(f"\n== {s.subject}: shift station {s.shift_station} "
          f"(trust {s.trusted_station}) ==")
    print(f"  reason: {s.reason}")
    print(f"  mapping: {{{pretty}}}")


def _resolve_subjects(dataset: Path, args) -> list[str]:
    deriv_root = dataset / args.derivative_name
    if not deriv_root.is_dir():
        print(f"missing {deriv_root}", file=sys.stderr)
        return []
    want: list[str] = []
    if args.subject:
        want.append(args.subject)
    if args.subjects:
        for s in args.subjects.split(","):
            s = s.strip()
            if not s:
                continue
            if not s.startswith("spinegan") and not s.startswith("sub-"):
                s = f"spinegan{s.zfill(4)}"
            want.append(s)
    out: list[str] = []
    for s in want:
        if (deriv_root / s).is_dir():
            out.append(s)
        else:
            print(f"[warn] {s} not found under {deriv_root}", file=sys.stderr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path,
                    default=Path("/media/data/robert/datasets/dataset-spinegan_T2w_all"))
    ap.add_argument("--derivative-name", default="derivative-spineps")
    ap.add_argument("--subject",
                    help="single subject id, e.g. spinegan0023 (or '23' / '0023')")
    ap.add_argument("--subjects",
                    help="comma-separated subject ids, e.g. 0016,0023,0063,0100,0110")
    ap.add_argument("--tol-mm", type=float, default=15.0)
    ap.add_argument("--min-shift-mm", type=float, default=25.0,
                    help="skip suggestions whose example dz is below this (default 25 mm)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the fix plan but do not touch any file")
    args = ap.parse_args()

    if not (args.subject or args.subjects):
        ap.error("pass --subject or --subjects")

    # Normalise a single --subject the same way as --subjects does.
    if args.subject and not args.subject.startswith("spinegan") and not args.subject.startswith("sub-"):
        args.subject = f"spinegan{args.subject.zfill(4)}"

    deriv_root = args.dataset / args.derivative_name
    subjects = _resolve_subjects(args.dataset, args)
    if not subjects:
        return 2

    # Suggester emits ``subject`` as the regex-captured short form
    # ("nova00074"), but on disk the folder may be ``sub-nova00074``. Carry a
    # per-suggestion mapping back to the resolved folder name.
    subj_dir_by_short: dict[str, str] = {}
    all_suggestions: list[Suggestion] = []
    for subj in subjects:
        station_files = _subject_stations(deriv_root / subj)
        if len(station_files) < 2:
            print(f"[skip] {subj}: fewer than 2 stations")
            continue
        for s in _suggest_subject(station_files, args.tol_mm):
            subj_dir_by_short[s.subject] = subj
            # Filter by magnitude: parse dz hint from reason.
            try:
                dz_abs = abs(float(s.reason.split("dz≈")[1].split()[0].replace("mm", "")))
            except Exception:
                dz_abs = float("inf")
            if dz_abs < args.min_shift_mm:
                print(f"[skip] {subj}: dz={dz_abs:.1f} mm below --min-shift-mm "
                      f"({args.min_shift_mm:.1f})")
                continue
            all_suggestions.append(s)

    if not all_suggestions:
        print("[fix] nothing to do.")
        return 0

    for s in all_suggestions:
        _print_suggestion(s)

    for s in all_suggestions:
        subj_dir = subj_dir_by_short.get(s.subject, s.subject)
        print(f"\n-- {'DRY-RUN: ' if args.dry_run else ''}applying {subj_dir} --")
        p = _station_path(deriv_root, subj_dir, s.shift_station)
        if p is None:
            print(f"  [error] no station file for {subj_dir}/{s.shift_station}")
            continue
        if args.dry_run:
            print(f"  [dry] would rewrite {p}")
        else:
            before, after = _apply_lut_shift(p, s.mapping)
            print(f"  {p.name}")
            print(f"    before={before}")
            print(f"    after ={after}")
        print(f"  -- invalidate caches for {subj_dir} --")
        _invalidate_caches(args.dataset, subj_dir, args.dry_run)

    print("\n[fix] done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
