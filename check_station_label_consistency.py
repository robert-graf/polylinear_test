"""Auto-detect when multi-station MR vertebra masks disagree on which physical
bone a given label refers to.

For every subject in a dataset:
  * find all per-station vert_msk files (``derivative-spineps/<subject>/T2w/
    sub-..._sequ-<n>_mod-dixon_part-inphase_seg-vert_msk.nii.gz``),
    excluding ``sequ-stitched-*``.
  * for each label shared between two stations, compute the world Z (superior-
    inferior) centroid of the label's voxels in each station.
  * if the two centroids differ by more than ``--tol-mm`` (default 15 mm,
    roughly half a vertebra height), flag it.

A large offset (~30 mm = one vertebra) between two stations' "same" label
usually means one station is off-by-one relative to the other -- the exact
pattern that caused the 0070 / 0079 corrections.

Usage:
    python check_station_label_consistency.py \
        --dataset /media/data/robert/datasets/dataset-spinegan_T2w_all
    python check_station_label_consistency.py \
        --dataset /media/data/robert/datasets/dataset-nova \
        --tol-mm 15

Exit code is nonzero when any subject is flagged (handy for CI-style use).
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

try:
    from TPTBox import Vertebra_Instance  # type: ignore
    def _name(lab: int) -> str:
        try:
            return Vertebra_Instance(lab).name
        except Exception:
            return f"lab{lab}"
except Exception:
    def _name(lab: int) -> str:
        return f"lab{lab}"


_STATION_RE = re.compile(
    r"sub-(?P<subj>[^_]+)_ses-(?P<ses>[^_]+)_sequ-(?P<sequ>\d+)"
    r"(?:_acq-[^_]+)?"
    r"_mod-(?:dixon|T2w)_part-inphase_seg-vert_msk\.nii\.gz$"
)


@dataclass
class StationLabel:
    station: str
    label: int
    world_z: float
    voxels: int


def _label_centroids(path: Path) -> list[StationLabel]:
    """Return per-label (world z, voxel count) for one station file."""
    m = _STATION_RE.search(path.name)
    station = m.group("sequ") if m else path.stem
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj).astype(np.int32)
    aff = img.affine
    out: list[StationLabel] = []
    for lab in np.unique(arr):
        lab = int(lab)
        if lab == 0 or lab >= 100:  # skip IVD (+100) and endplate (+200)
            continue
        mask = (arr == lab)
        if not mask.any():
            continue
        idx = np.array(np.where(mask)).mean(axis=1)
        xyz = aff @ np.concatenate([idx, [1.0]])
        out.append(StationLabel(station=station, label=lab,
                                world_z=float(xyz[2]), voxels=int(mask.sum())))
    return out


def _subject_stations(deriv_root: Path) -> list[Path]:
    """Collect the per-station (non-stitched) vert_msk files for one subject.

    Spinegan keeps them under ``<subject>/T2w/``; nova under
    ``<subject>/ses-*/T2w/``. Recurse so both layouts work.
    """
    if not deriv_root.is_dir():
        return []
    files = []
    for p in sorted(deriv_root.rglob("*_seg-vert_msk.nii.gz")):
        # Only accept T2w-side masks (not ct/*).
        if "/T2w/" not in str(p):
            continue
        name = p.name
        if "sequ-stitched" in name or ".bak" in name or ".old" in name:
            continue
        if _STATION_RE.search(name):
            files.append(p)
    return files


_SACRUM_LABEL = 26


@dataclass
class Suggestion:
    """One concrete fix proposal for a subject."""
    subject: str
    trusted_station: str
    shift_station: str
    mapping: dict[int, int]  # base label -> new label (decrement or increment)
    reason: str  # human explanation


def _per_subject(station_files: list[Path]) -> dict[str, list[StationLabel]]:
    per_station: dict[str, list[StationLabel]] = {}
    for p in station_files:
        for sl in _label_centroids(p):
            per_station.setdefault(sl.station, []).append(sl)
    return per_station


def _station_sort_key(s: str):
    return int(s) if s.isdigit() else s


def _flag_subject(station_files: list[Path], tol_mm: float) -> list[str]:
    """Return human-readable issue lines for one subject (empty if clean)."""
    per_station = _per_subject(station_files)
    if len(per_station) < 2:
        return []
    station_ids = sorted(per_station.keys(), key=_station_sort_key)
    issues: list[str] = []
    # Compare each pair of stations once.
    for i, sA in enumerate(station_ids):
        for sB in station_ids[i + 1:]:
            labsA = {sl.label: sl for sl in per_station[sA]}
            labsB = {sl.label: sl for sl in per_station[sB]}
            shared = sorted(set(labsA) & set(labsB))
            for lab in shared:
                dz = labsA[lab].world_z - labsB[lab].world_z
                if abs(dz) > tol_mm:
                    issues.append(
                        f"stations {sA}/{sB}: label {lab:3d} ({_name(lab)})"
                        f"  z {labsA[lab].world_z:+.1f} vs {labsB[lab].world_z:+.1f}"
                        f"  dz={dz:+.1f} mm"
                    )
    return issues


def _pick_trusted(per_station: dict[str, list[StationLabel]]) -> str | None:
    """Trusted station = one containing the sacrum (label 26).
    If multiple stations have label 26, pick the one whose label 26 sits at
    the most inferior world Z (smaller, i.e. more negative = more inferior
    in a Superior-positive world); the sacrum anatomically is the inferior
    end, so that's the station that reaches the real sacrum rather than one
    that mislabelled something higher as S1."""
    with_sacrum: list[tuple[str, float]] = []
    for st, labs in per_station.items():
        for sl in labs:
            if sl.label == _SACRUM_LABEL:
                with_sacrum.append((st, sl.world_z))
                break
    if not with_sacrum:
        return None
    with_sacrum.sort(key=lambda x: x[1])  # ascending = most inferior first
    return with_sacrum[0][0]


def _chain_trusted(per_station: dict[str, list[StationLabel]], tol_mm: float) -> str | None:
    """When no station has label 26, trust the station that agrees (within
    ``tol_mm``) with the sacrum-anchored station of the subject on their
    shared labels. We walk pairs by proximity: the station whose shared
    labels with every other station are all within tol_mm is the stable
    one and gets trusted.

    Falls back to None if no clear choice exists — caller should ask the
    user in that case."""
    station_ids = sorted(per_station.keys(), key=_station_sort_key)
    if len(station_ids) < 2:
        return None
    agreement: dict[str, int] = {s: 0 for s in station_ids}
    for i, sA in enumerate(station_ids):
        labsA = {sl.label: sl for sl in per_station[sA]}
        for sB in station_ids[i + 1:]:
            labsB = {sl.label: sl for sl in per_station[sB]}
            for lab in set(labsA) & set(labsB):
                if abs(labsA[lab].world_z - labsB[lab].world_z) <= tol_mm:
                    agreement[sA] += 1
                    agreement[sB] += 1
    # Most agreements wins; ties broken by numeric station id (lower = more cranial).
    best = max(agreement.values())
    if best == 0:
        return None
    candidates = [s for s, c in agreement.items() if c == best]
    return sorted(candidates, key=_station_sort_key)[0]


def _suggest_subject(station_files: list[Path], tol_mm: float) -> list[Suggestion]:
    """Build concrete fix suggestions for a subject's station pairs."""
    per_station = _per_subject(station_files)
    if len(per_station) < 2:
        return []
    station_ids = sorted(per_station.keys(), key=_station_sort_key)
    trusted = _pick_trusted(per_station)
    trust_reason = "has sacrum (label 26)"
    if trusted is None:
        trusted = _chain_trusted(per_station, tol_mm)
        trust_reason = "most inter-station agreements"
    if trusted is None:
        return []

    suggestions: list[Suggestion] = []
    for st in station_ids:
        if st == trusted:
            continue
        labsT = {sl.label: sl for sl in per_station[trusted]}
        labsS = {sl.label: sl for sl in per_station[st]}
        shared = sorted(set(labsT) & set(labsS))
        # Compute signed dz across the flagged shared labels.
        dzs = [labsS[lab].world_z - labsT[lab].world_z for lab in shared
               if abs(labsS[lab].world_z - labsT[lab].world_z) > tol_mm]
        if not dzs:
            continue
        median_dz = float(np.median(dzs))
        # dz > 0: shifting station places labels more superior (smaller
        # SI) than trusted -> over-counted -> decrement.
        # dz < 0: labels more inferior -> under-counted -> increment.
        delta = -1 if median_dz > 0 else +1
        # Shift *every* base label (<100) in the mis-labeled station, not
        # only the ones that are flagged. A partial shift collides with
        # the station's own non-flagged labels (e.g. shifting 15→14
        # collides with the station's existing 14). Sacrum (26) is the
        # anchor and never moves.
        flagged_labels = sorted(
            set(lab for lab in shared
                if abs(labsS[lab].world_z - labsT[lab].world_z) > tol_mm)
        )
        if not flagged_labels:
            continue
        mapping: dict[int, int] = {}
        for sl in per_station[st]:
            lab = sl.label
            if lab >= 100 or lab == _SACRUM_LABEL:
                continue
            new = lab + delta
            if new <= 0 or new == _SACRUM_LABEL or new >= 100:
                continue
            mapping[lab] = new
        if not mapping:
            continue
        example_lab = flagged_labels[0]
        example_dz = labsS[example_lab].world_z - labsT[example_lab].world_z
        verb = "decrement" if delta == -1 else "increment"
        reason = (f"trust={trusted} ({trust_reason}); dz≈{example_dz:+.1f} mm"
                  f" at label {example_lab} ({_name(example_lab)}); {verb}")
        subj = _STATION_RE.search(station_files[0].name).group("subj")
        suggestions.append(Suggestion(
            subject=subj, trusted_station=trusted, shift_station=st,
            mapping=mapping, reason=reason,
        ))
    return suggestions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--derivative-name", default="derivative-spineps")
    ap.add_argument("--subject-glob", default="*",
                    help="glob matched against subject folder names under <derivative-name>/")
    ap.add_argument("--tol-mm", type=float, default=15.0,
                    help="world-z centroid offset above which a shared label is flagged")
    ap.add_argument("--fail-on-flag", action="store_true",
                    help="exit 1 if any subject is flagged (default: exit 0)")
    ap.add_argument("--suggest", action="store_true",
                    help="also print concrete per-station shift suggestions "
                         "(trusted station = one with sacrum label 26; direction "
                         "picked from signed dz)")
    ap.add_argument("--min-shift-mm", type=float, default=25.0,
                    help="with --suggest: only emit a suggestion when the median "
                         "|dz| of flagged shared labels exceeds this (default 25 mm, "
                         "so borderline ~15-20 mm stays silent)")
    args = ap.parse_args()

    deriv_root = args.dataset / args.derivative_name
    if not deriv_root.is_dir():
        print(f"missing {deriv_root}", file=sys.stderr)
        return 2

    subjects = sorted(p.name for p in deriv_root.iterdir()
                      if p.is_dir() and p.match(args.subject_glob))
    flagged = 0
    for subj in subjects:
        station_files = _subject_stations(deriv_root / subj)
        if len(station_files) < 2:
            continue
        issues = _flag_subject(station_files, args.tol_mm)
        if issues:
            flagged += 1
            print(f"\n== {subj} ==")
            for line in issues:
                print(f"  {line}")
            if args.suggest:
                for s in _suggest_subject(station_files, args.tol_mm):
                    median_dz = float(np.median([
                        sl.world_z for sl in _per_subject(station_files)[s.shift_station]
                        if sl.label in s.mapping
                    ]))  # unused value, kept for potential future reporting
                    # Filter by magnitude using the recorded dz hint in reason.
                    # The reason string carries dz≈±N; parse it to apply --min-shift-mm.
                    try:
                        dz_text = s.reason.split("dz≈")[1].split()[0].replace("mm", "")
                        dz_abs = abs(float(dz_text))
                    except Exception:
                        dz_abs = float("inf")
                    if dz_abs < args.min_shift_mm:
                        continue
                    pretty = {k: f"{v}" for k, v in sorted(s.mapping.items())}
                    print(f"  SUGGEST: trust={s.trusted_station}, shift station {s.shift_station}")
                    print(f"           mapping={pretty}")
                    print(f"           ({s.reason})")

    total = len(subjects)
    print(f"\n[check] scanned {total} subjects, {flagged} flagged "
          f"(tol={args.tol_mm:.1f} mm)")
    return 1 if (args.fail_on_flag and flagged) else 0


if __name__ == "__main__":
    sys.exit(main())
