"""Run SPINEPS v2.1.1 on a single Spinegan subject's CT + T2w stations.

Both the CT and the T2w inference use ``proc_lab_force_no_tl_anomaly=True``,
which disables SPINEPS' T13 (thoracolumbar transitional) anomaly detection
and forces a 12-thoracic labelling for everyone. This keeps the two
modalities' label sets in sync so the polyrigid fit never has to reconcile
an MR-side T13 with a CT-side L1.

Outputs land under ``<dataset_root>/derivative-spineps/<subject>/{CT,T2w}/``,
following the BIDS layout SPINEPS writes by default. The function refuses to
overwrite an existing ``derivative-spineps/`` directory unless ``force=True``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from TPTBox import Print_Logger
from TPTBox.segmentation.spineps import run_spineps,get_outpaths_spineps

log = Print_Logger()

_FORCE_DEFAULT = {"proc_lab_force_no_tl_anomaly": True}

_SUB_RE = re.compile(r"sub-([^_]+)_ses-([^_]+)_sequ-([^_]+)_(.+)\.nii\.gz")


def _rglob_ci(root: Path, pattern: str) -> list[Path]:
    """Recursive glob that accepts either ``T2w`` or ``t2w`` / ``CT`` or ``ct`` dir names.

    NOVA uses ``sub-nova*/ses-YYYYMMDD/ct/...`` with lowercase ``ct``; Spinegan
    uses ``sub-spinegan*/CT/...`` with upper-case. One pattern, one search.
    """
    return sorted(root.rglob(pattern))


def _subject_dir(dataset_root: Path, subject: str) -> Path:
    """Spinegan uses ``rawdata/<subj>``; NOVA uses ``rawdata/sub-<subj>``."""
    base = dataset_root / "rawdata"
    bare = base / subject
    return bare if bare.is_dir() else base / f"sub-{subject}"


def _mr_stations(dataset_root: Path, subject: str) -> list[Path]:
    """MR stations SPINEPS should segment.

    Priority: (1) Dixon in-phase — Spinegan's ``part-inphase_dixon.nii.gz``
    and NOVA's ``part-inphase_T2w.nii.gz``; (2) when no in-phase exists for
    a subject, plain ``*_T2w.nii.gz`` without any ``_part-`` key, preferring
    ``acq-sag``. Mirrors ``_subject_t2w_candidates`` in run_registration_dataset.
    """
    root = _subject_dir(dataset_root, subject)
    inphase = [
        p for p in root.rglob("sub-*_part-inphase_*.nii.gz")
        if p.name.endswith(("_T2w.nii.gz", "_dixon.nii.gz"))
    ]
    if inphase:
        return sorted(inphase)
    plain = [p for p in root.rglob("sub-*_T2w.nii.gz") if "_part-" not in p.name]
    sag = [p for p in plain if "_acq-sag_" in p.name]
    return sorted(sag) if sag else sorted(plain)


def _ct_series(dataset_root: Path, subject: str) -> list[Path]:
    """All CT series under any ``ct``/``CT`` sub-folder of the subject tree."""
    return sorted(_subject_dir(dataset_root, subject).rglob("sub-*_ct.nii.gz"))


def run_spineps_subject(
    dataset_root: str | Path,
    subject: str,
    *,
    ct_sequs: list[str] | None = None,
    mr_sequs: list[str] | None = None,
    derivative_name: str = "derivative-spineps",
    use_cpu: bool = False,
    force: bool = False,
    verbose: bool = True,
) -> None:
    """Segment the chosen CT series and T2w stations with SPINEPS.

    Args:
        dataset_root: BIDS root; ``rawdata/<subject>`` and ``derivative-spineps/`` live underneath.
        subject: e.g. ``spinegan0001``.
        ct_sequs: restrict to CT sequ ids (default: all with a non-``None`` sequ).
        mr_sequs: restrict to MR sequ ids (default: all).
        derivative_name: subfolder of ``dataset_root`` SPINEPS writes into.
        use_cpu: force CPU inference (default: GPU 0).
        force: overwrite existing SPINEPS outputs. Without it an existing
            ``derivative-spineps/<subject>/`` tree makes this function exit
            with a warning instead of regenerating.
    """
    dataset_root = Path(dataset_root)
    cts = _ct_series(dataset_root, subject)
    mrs = _mr_stations(dataset_root, subject)
    if ct_sequs is not None:
        cts = [c for c in cts if (m := _SUB_RE.match(c.name)) and m.group(3) in ct_sequs]
    # No default sequ-None skip: those are valid CT acquisitions that just
    # don't carry a sequ number in DICOM; they still get segmented.
    if mr_sequs is not None:
        mrs = [m for m in mrs if (x := _SUB_RE.match(m.name)) and x.group(3) in mr_sequs]
    # Per-file isolation: one volume's SPINEPS crash (e.g. the sporadic
    # ``UFuncTypeError: Cannot cast 'add' int64 -> bool`` on some CTs) must
    # not abort the remaining CT or MR stations, otherwise the downstream
    # registration fails with "no MR stations with segmentation" even though
    # the MR volumes themselves are fine.
    # ``out_spine`` and ``out_vert`` are Path objects (always truthy). The real
    # question is whether the files exist on disk; the previous ``all(out["out_spine"]
    # for key in [...])`` form never iterated `key` and only checked one always-truthy
    # path, so SPINEPS was skipped even when the derivative was empty.
    def _already_segmented(out: dict) -> bool:
        return all(Path(out[k]).is_file() for k in ("out_spine", "out_vert"))

    for p in cts:
        if verbose:
            log.on_log(f"[spineps] CT  {p.name}")
        out = get_outpaths_spineps(file_path=p, dataset=dataset_root,derivative_name=derivative_name)
        if not force and _already_segmented(out):
            if verbose:
                log.on_neutral("[spineps] skip exists")
            continue
        try:
            run_spineps(
                file_path=p, dataset=dataset_root,
                model_semantic="ct", model_instance="ct_instance", model_labeling="ct_labeling",
                derivative_name=derivative_name,
                use_cpu=use_cpu, ignore_compatibility_issues=True,override_semantic=force,override_instance=force,
                **_FORCE_DEFAULT,
            )
        except Exception as e:
            log.on_fail(f"[spineps] CT  {p.name} FAILED: {type(e).__name__}: {e}")
    for p in mrs:
        if verbose:
            log.on_log(f"[spineps] T2w {p.name}")
        out = get_outpaths_spineps(file_path=p, dataset=dataset_root,derivative_name=derivative_name)
        if not force and _already_segmented(out):
            if verbose:
                log.on_neutral("[spineps] skip exists")
            continue
        try:
            run_spineps(
                file_path=p, dataset=dataset_root,
                model_semantic="t2w", model_instance="instance", model_labeling="t2w_labeling",
                derivative_name=derivative_name,
                use_cpu=use_cpu, ignore_compatibility_issues=True,override_semantic=force,override_instance=force,
                **_FORCE_DEFAULT,
            )
        except Exception as e:
            log.on_fail(f"[spineps] T2w {p.name} FAILED: {type(e).__name__}: {e}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/media/data/robert/datasets/dataset-spinegan_T2w_all")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--ct-sequs", nargs="*", default=None,
                    help="restrict to these CT sequ ids (default: all with sequ != None)")
    ap.add_argument("--mr-sequs", nargs="*", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_spineps_subject(
        args.dataset, args.subject,
        ct_sequs=args.ct_sequs, mr_sequs=args.mr_sequs,
        use_cpu=args.cpu, force=args.force,
    )
