"""Run the polyrigid T2w -> CT registration on every subject of the Spinegan dataset.

For every (subject, CT series) pairing the stitched T2w is warped onto that
CT's cropped vertebra bounding box at an isotropic spacing, and the following
BIDS-named artefacts are written under ``<dataset_root>/registrated/`` via
``BIDS_FILE.get_changed_path`` (space tag = ``space-ct-<ct_sequ>`` so a pair
shares the same key):

    registrated/<subject>/CT/
        sub-...sequ-<ct>_space-ct-<ct>_ct.nii.gz            # CT on reg grid
        sub-...sequ-<ct>_space-ct-<ct>_seg-vert_msk.nii.gz  # CT vert mask on reg grid
        sub-...sequ-<ct>_space-ct-<ct>_snp.png              # QC snapshot (MR + CT, both overlays)
    registrated/<subject>/T2w/
        sub-...sequ-<mr>_space-ct-<ct>_dixon.nii.gz         # warped MR
        sub-...sequ-<mr>_space-ct-<ct>_seg-vert_msk.nii.gz  # warped MR vert mask

A subject with multiple CTs that cover different FOVs gets one output set
per CT so downstream code can pick whichever CT a region of interest sits in.

The ``--test`` flag prints the names it would write for the first subject
without running Polyrigid, so you can sign off on the naming before the full
sweep runs. ``--limit N`` caps the number of subjects for a dry run with real
registration.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import gc
import io
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
import time
from TPTBox import Print_Logger

_MEM_PEAK = {"rss_mb": 0.0, "cuda_reserved_mb": 0.0}
_DEBUG_RERAISE = False  # set from main() when --debug is passed; broad except blocks re-raise when True
log = Print_Logger()


def _sample_mem() -> tuple[float, float]:
    """Return (rss_MiB, avail_MiB) from /proc. ``-1`` on parse failure."""
    try:
        with open("/proc/self/status") as f:
            rss_kb = next(int(l.split()[1]) for l in f if l.startswith("VmRSS:"))
        rss_mb = rss_kb / 1024
    except Exception:
        rss_mb = -1.0
    try:
        with open("/proc/meminfo") as f:
            avail_kb = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable:"))
        avail_mb = avail_kb / 1024
    except Exception:
        avail_mb = -1.0
    return rss_mb, avail_mb


def _mem_report(tag: str) -> None:
    """Print a one-line memory snapshot so the sweep log shows where RAM goes.

    Fields: process RSS (MiB) + peak-since-start, system MemAvailable (GiB),
    and — when torch has a live CUDA context — allocator stats (allocated /
    reserved, MiB) + reserved-peak. Guarded so a missing /proc entry or
    un-imported torch can't crash the sweep.
    """
    rss_mb, avail_mb = _sample_mem()
    if rss_mb > _MEM_PEAK["rss_mb"]:
        _MEM_PEAK["rss_mb"] = rss_mb
    avail_gb = avail_mb / 1024 if avail_mb >= 0 else -1.0
    cuda_s = ""
    try:
        import torch
        if torch.cuda.is_available():
            a = torch.cuda.memory_allocated() / 1024**2
            r = torch.cuda.memory_reserved() / 1024**2
            if r > _MEM_PEAK["cuda_reserved_mb"]: 
                _MEM_PEAK["cuda_reserved_mb"] = r
            cuda_s = f" cuda={a:.0f}/{r:.0f}MiB (peak={_MEM_PEAK['cuda_reserved_mb']:.0f})"
    except Exception:
        pass
    print(
        f"[mem {tag}] rss={rss_mb:.0f}MiB (peak={_MEM_PEAK['rss_mb']:.0f}) "
        f"avail={avail_gb:.1f}GiB{cuda_s}",
        flush=True,
    )


_MEM_WATCH_STATE: dict = {"running": False}


def _mem_watchdog_loop() -> None:
    """Sample /proc at 1 Hz; print ``[mem spike]`` when RSS jumps or avail drops.

    Thresholds are set to catch the kind of burst that tripped systemd-oomd:
    a sub-second allocation can easily move RSS by multiple GiB on SPINEPS'
    merged-vertebra postprocess. A rolling 10 s window keeps us from missing
    fast spikes that recover before the next ``_mem_report`` hook point.
    """
    import time
    RSS_JUMP_MB = 4000.0      # +4 GiB in a window = worth logging
    AVAIL_DROP_MB = 8000.0    # system -8 GiB in a window = watch out
    WINDOW_S = 10.0
    MIN_INTER_LOG_S = 5.0     # throttle so one sustained spike doesn't spam
    hist: list[tuple[float, float, float]] = []
    last_log = 0.0
    while _MEM_WATCH_STATE.get("running"):
        try:
            rss_mb, avail_mb = _sample_mem()
            now = time.monotonic()
            hist.append((now, rss_mb, avail_mb))
            cutoff = now - WINDOW_S
            while hist and hist[0][0] < cutoff:
                hist.pop(0)
            if rss_mb > _MEM_PEAK["rss_mb"]:
                _MEM_PEAK["rss_mb"] = rss_mb
            if len(hist) >= 2 and (now - last_log) > MIN_INTER_LOG_S:
                old = hist[0]
                drss = rss_mb - old[1]
                davail = old[2] - avail_mb
                if drss >= RSS_JUMP_MB or davail >= AVAIL_DROP_MB:
                    print(
                        f"[mem spike] dt={now - old[0]:.1f}s "
                        f"rss +{drss:.0f}MiB (now {rss_mb:.0f}MiB peak={_MEM_PEAK['rss_mb']:.0f}) "
                        f"avail -{davail:.0f}MiB (now {avail_mb/1024:.1f}GiB)",
                        flush=True,
                    )
                    last_log = now
        except Exception:
            pass
        time.sleep(1.0)


def _start_mem_watchdog() -> None:
    """Idempotent: start the 1 Hz memory-pressure thread once per process."""
    import threading
    if _MEM_WATCH_STATE.get("running"):
        return
    _MEM_WATCH_STATE["running"] = True
    t = threading.Thread(target=_mem_watchdog_loop, daemon=True, name="mem-watchdog")
    t.start()


def _release_between_subjects() -> None:
    """gc + CUDA cache release so RSS between subjects reflects actual retention.

    Without this, PyTorch's caching allocator holds freed CUDA blocks and
    Python holds cyclic refs across SPINEPS runs — the log's ``rss`` and
    ``cuda`` fields would misread normal caching as a leak.
    """
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

from TPTBox import BIDS_FILE, BIDS_Global_info, Location, POI, Print_Logger, to_nii
from TPTBox.spine.snapshot2D.snapshot_templates import ct_mri_snapshot
from TPTBox.stitching import stitching

from register_t2w_to_ct import (
    apply_ct_fov_mask,
    register_stitched_t2w_to_ct,
    save_stitched_part_image,
    stitch_t2w_for_subject,
)
from run_spineps_on_subject import run_spineps_subject
from snap_levels import process_pair as snap_levels_pair

_SUB_RE = re.compile(r"sub-([^_]+)_ses-([^_]+)_sequ-([^_]+)_(.+)\.nii\.gz")


def _bidsfile(path: Path, dataset: Path) -> BIDS_FILE:
    return BIDS_FILE(path, dataset, verbose=False)


def _subject_folder_name(dataset: Path, subject: str) -> str:
    """Folder name used under rawdata / derivatives for this subject.

    BIDS iterators return the id without the ``sub-`` prefix, but datasets
    disagree on the folder convention: Spinegan uses the bare id
    (``rawdata/spinegan0001``), NOVA uses the full BIDS name
    (``rawdata/sub-nova00002``). Pick whichever rawdata folder actually
    exists; derivatives mirror rawdata.
    """
    bare = dataset / "rawdata" / subject
    return subject if bare.is_dir() else f"sub-{subject}"


def _subject_dir(dataset: Path, subject: str, base: str = "rawdata") -> Path:
    return dataset / base / _subject_folder_name(dataset, subject)


def _space_tag_for(ct_raw: Path, dataset: Path, prefix: str = "ct") -> str:
    """``space-<prefix>-<ct_sequ>`` so a warped MR carries the id of its reference CT."""
    bf = _bidsfile(ct_raw, dataset)
    sequ = bf.info.get("sequ", "unknown")
    return f"{prefix}-{sequ}"


def _sequ_of(p: Path) -> str:
    m = re.search(r"_sequ-([^_]+)_", p.name)
    return m.group(1) if m else "unknown"


def _pair_folder(ct_raw: Path, t2w_raw: Path) -> str:
    """Pair sub-folder name, matching the old ``registration_iso_1_0`` scheme
    but with ``T2w-`` instead of ``mr-``: e.g. ``T2w-302_ct-202``.
    """
    return f"T2w-{_sequ_of(t2w_raw)}_ct-{_sequ_of(ct_raw)}"


def _ses_of(p: Path) -> str | None:
    """Session id from a BIDS filename (``_ses-YYYYMMDD_``) or ``None`` if absent."""
    m = re.search(r"_ses-([^_]+)_", p.name)
    return m.group(1) if m else None


def _paths_for(
    dataset: Path,
    ct_raw: Path,
    t2w_raw: Path,
    *,
    space_prefix: str = "ct",
) -> dict[str, Path]:
    """All output paths for one (CT, T2w) pairing under ``registrated/<subject>/<pair>/``."""
    space_tag = _space_tag_for(ct_raw, dataset, prefix=space_prefix)
    pair = _pair_folder(ct_raw, t2w_raw)
    ct_bf = _bidsfile(ct_raw, dataset)
    mr_bf = _bidsfile(t2w_raw, dataset)

    # Get the vanilla ``registrated/<subject>/<modality>/<file>`` paths and
    # splice the session (when the source filename carries one) and pair key in
    # between subject and modality so we match the old
    # ``registration_iso_1_0/<subject>/<pair>/`` convention and preserve the
    # NOVA-style ``ses-YYYYMMDD/`` level whenever it's present.
    ses = _ses_of(ct_raw) or _ses_of(t2w_raw)

    def _with_pair(p: Path) -> Path:
        """Splice the pair folder into a BIDS-produced path.

        BIDS writes either ``.../<registrated>/<subj>/<mod>/<file>`` (Spinegan,
        flat) or ``.../<registrated>/<subj>/ses-<x>/<mod>/<file>`` (NOVA,
        session-nested). We insert the pair folder right after the ses level
        in both cases, and add our own ``ses-<x>`` level for the flat layout.
        """
        parts = list(p.parts)
        root = parts.index("registrated")
        subj = root + 1
        nxt = subj + 1
        if nxt < len(parts) and parts[nxt].startswith("ses-"):
            insert_at = nxt + 1
            new = parts[:insert_at] + [pair] + parts[insert_at:]
        else:
            extra = ([f"ses-{ses}"] if ses else []) + [pair]
            new = parts[: subj + 1] + extra + parts[subj + 1 :]
        return Path(*new)

    ct_img = _with_pair(ct_bf.get_changed_path(file_type="nii.gz", parent="registrated",
                                               info={"space": space_tag}, non_strict_mode=True))
    ct_vert = _with_pair(ct_bf.get_changed_path(file_type="nii.gz", parent="registrated",
                                                info={"space": space_tag, "seg": "vert"},
                                                bids_format="msk", non_strict_mode=True))
    ct_sub = _with_pair(ct_bf.get_changed_path(file_type="nii.gz", parent="registrated",
                                               info={"space": space_tag, "seg": "subreg"},
                                               bids_format="msk", non_strict_mode=True))
    t2w_img = _with_pair(mr_bf.get_changed_path(file_type="nii.gz", parent="registrated",
                                                info={"space": space_tag}, non_strict_mode=True))
    t2w_vert = _with_pair(mr_bf.get_changed_path(file_type="nii.gz", parent="registrated",
                                                 info={"space": space_tag, "seg": "vert"},
                                                 bids_format="msk", non_strict_mode=True))
    t2w_sub = _with_pair(mr_bf.get_changed_path(file_type="nii.gz", parent="registrated",
                                                info={"space": space_tag, "seg": "subreg"},
                                                bids_format="msk", non_strict_mode=True))
    snp = _with_pair(ct_bf.get_changed_path(file_type="png", parent="registrated",
                                            info={"space": space_tag}, bids_format="snp",
                                            non_strict_mode=True))
    return {"ct": ct_img, "ct_vert": ct_vert, "ct_subreg": ct_sub,
            "t2w": t2w_img, "t2w_vert": t2w_vert, "t2w_subreg": t2w_sub, "snp": snp}


def _vert_mask_path(dataset: Path, subject: str, derivative_name: str, ct: Path) -> Path | None:
    """Locate the SPINEPS vert mask that matches ``ct``.

    SPINEPS writes under ``derivative-spineps/<subject>/<ses>?/<ct_dir>/`` with
    the same ``sub-...sequ-...`` key plus a ``_mod-ct_seg-vert_msk.nii.gz``
    suffix. We rely on the unique ``sub-...sequ-<id>`` prefix to find it even
    when the extra keys (``acq``, ``ce``) differ.
    """
    m = _SUB_RE.match(ct.name)
    if m is None:
        return None
    sub, ses, sequ, _ = m.groups()
    prefix = f"sub-{sub}_ses-{ses}_sequ-{sequ}_"
    # NOVA inserts ``acq-sag_`` between sequ and mod-ct; Spinegan does not.
    # ``*`` matches zero or more chars so both layouts are picked up.
    for p in _subject_dir(dataset, subject, base=derivative_name).rglob(f"{prefix}*mod-ct_seg-vert_msk.nii.gz"):
        return p
    return None


def _subject_ct_candidates(dataset: Path, subject: str, derivative_name: str) -> list[tuple[Path, str]]:
    """CT paths that have a SPINEPS vert mask, as (path, sequ_id).

    Works for Spinegan's ``rawdata/<subj>/CT/*_ct.nii.gz`` and for NOVA's
    ``rawdata/<subj>/ses-*/ct/*_acq-*_ct.nii.gz``.
    """
    out: list[tuple[Path, str]] = []
    for ct in sorted(_subject_dir(dataset, subject).rglob("sub-*_ct.nii.gz")):
        m = _SUB_RE.match(ct.name)
        if m is None:
            continue
        _, _, sequ, _ = m.groups()
        if _vert_mask_path(dataset, subject, derivative_name, ct) is not None:
            out.append((ct, sequ))
    return out


def _subject_t2w_candidates(dataset: Path, subject: str) -> list[Path]:
    """MR stations usable as the registration source.

    Priority: (1) Dixon in-phase (``part-inphase``) — Spinegan's
    ``part-inphase_dixon.nii.gz`` and NOVA's ``part-inphase_T2w.nii.gz``;
    (2) when no in-phase exists for a subject, fall back to plain
    ``*_T2w.nii.gz`` (no ``_part-`` key), preferring ``acq-sag`` when
    both sagittal and non-sagittal acquisitions are present.
    """
    root = _subject_dir(dataset, subject)
    inphase = [
        p for p in root.rglob("sub-*_part-inphase_*.nii.gz")
        if p.name.endswith(("_T2w.nii.gz", "_dixon.nii.gz"))
    ]
    if inphase:
        return sorted(inphase)
    plain = [p for p in root.rglob("sub-*_T2w.nii.gz") if "_part-" not in p.name]
    sag = [p for p in plain if "_acq-sag_" in p.name]
    return sorted(sag) if sag else sorted(plain)


def _dixon_siblings(inphase_path: Path) -> list[Path]:
    """Every ``part-<p>`` NIfTI that shares this in-phase file's sequ id.

    ``_subject_t2w_candidates`` only returns the in-phase; this picks up water,
    fat, out-phase, etc. so we can warp them with the same Polyrigid field.
    """
    name = inphase_path.name.replace("_part-inphase_", "_part-*_")
    return sorted(inphase_path.parent.glob(name))


def _collect_dixon_parts(stations: list[Path]) -> dict[str, list[Path]]:
    """Group the station list by Dixon ``part``; preserves sorted order within a part."""
    out: dict[str, list[Path]] = {}
    for st in stations:
        for sib in _dixon_siblings(st):
            m = re.search(r"_part-([^_]+)_", sib.name)
            if m is None:
                continue
            out.setdefault(m.group(1), []).append(sib)
    for v in out.values():
        v.sort()
    return out


def _sample_pair(
    dataset: Path, subject: str, derivative_name: str
) -> tuple[Path, Path] | None:
    cts = _subject_ct_candidates(dataset, subject, derivative_name)
    mrs = _subject_t2w_candidates(dataset, subject)
    if not cts or not mrs:
        return None
    return cts[0][0], mrs[0]


def preview_naming(
    dataset: Path, subjects: list[str], derivative_name: str, space_prefix: str = "ct"
) -> None:
    print("# Naming preview (no registration run)")
    for subject in subjects:
        pair = _sample_pair(dataset, subject, derivative_name)
        if pair is None:
            print(f"  {subject}: no CT/T2w pair found")
            continue
        ct_raw, t2w_raw = pair
        paths = _paths_for(dataset, ct_raw, t2w_raw, space_prefix=space_prefix)
        print(f"  [{subject}]")
        print(f"    CT  src : {ct_raw.relative_to(dataset)}")
        print(f"    MR  src : {t2w_raw.relative_to(dataset)}")
        for k in ("ct", "ct_vert", "t2w", "t2w_vert", "snp"):
            print(f"    {k:>8} : {paths[k].relative_to(dataset)}")


def _load_review(dataset: Path, subject: str, pair_folder: str) -> dict | None:
    """Return the review JSON for ``<subject>__<pair_folder>`` if present.

    The review tool writes to ``<dataset>/registrated/review/<key>.json``; a
    missing file, a parse error, or an empty payload all return ``None`` so
    the pipeline falls back to its defaults.
    """
    path = dataset / "registrated" / "review" / f"{subject}__{pair_folder}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data or None


def _clear_recompute(dataset: Path, subject: str, pair_folder: str) -> None:
    """Flip ``recompute: false`` in the review JSON once the sweep has consumed it.

    The user flags a pairing for re-registration via the review GUI; without
    this clear the flag survives, so the sweep keeps re-running the pair on
    every subsequent run and the GUI keeps showing a stale ``recompute`` chip
    even after the work was done.
    """
    path = dataset / "registrated" / "review" / f"{subject}__{pair_folder}.json"
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if not data.get("recompute"):
        return
    data["recompute"] = False
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def _link_snapshot(dataset: Path, snp_path: Path) -> None:
    """Mirror a pairing's QC snapshot into ``registrated/snap/side/`` as a symlink.

    All snapshots across subjects and pairings land in one flat directory so
    you can flip through them without walking the per-subject tree. The link
    name is prefixed with ``<subject>__<pair>__`` because the raw snap basename
    only encodes the CT side, so a single CT paired against multiple T2w
    sessions produces identical filenames across pair folders. Relative,
    idempotent, silently skipped if ``snp_path`` is missing.
    """
    if not snp_path.is_file():
        return
    link_dir = dataset / "registrated" / "snap" / "side"
    link_dir.mkdir(parents=True, exist_ok=True)
    # snp lives at registrated/<subject>/[ses-X/]<pair>/CT/<file>.
    parts = snp_path.parts
    try:
        root = parts.index("registrated")
    except ValueError:
        name = snp_path.name
    else:
        subject = parts[root + 1]
        # Canonical form: bare subject (matches the pipeline iterator and the
        # review JSON key). NOVA's folder is ``sub-nova00002``; strip that so
        # the symlink / review key match the id used elsewhere.
        if subject.startswith("sub-"):
            subject = subject[len("sub-"):]
        pair_idx = root + 2
        if pair_idx < len(parts) and parts[pair_idx].startswith("ses-"):
            pair_idx += 1
        pair = parts[pair_idx] if pair_idx < len(parts) else ""
        name = f"{subject}__{pair}__{snp_path.name}" if pair else f"{subject}__{snp_path.name}"
    link = link_dir / name
    target = Path(os.path.relpath(snp_path, link_dir))
    with contextlib.suppress(FileNotFoundError):
        link.unlink()
    link.symlink_to(target)


def _write_snapshot(res, snp_path: Path) -> bool:
    """QC: side-by-side MR+CT overlays via TPTBox's ct_mri_snapshot.

    Renders from the in-memory ``RegistrationResult`` so no scratch disk
    I/O is needed. POIs are filtered to Vertebra_Corpus (CMS of the
    corpus) only — the full 9-subregion POI set is too dense to read in
    the thumbnail. Returns ``True`` when the snap was written, ``False``
    when it was skipped (empty POI). Callers must never let a bad snap
    abort a pair whose registered volumes are already on disk.
    """
    # Empty POI → no vertebrae with corpus centroids survived the warp.
    # Happens on pairs where no mask overlap produced centroids (e.g. the
    # warped MR has no voxels in the ref grid). ``ct_mri_snapshot`` and
    # the downstream ``POI.load`` path both crash on an empty POI, so
    # skip the snap for this pair.
    def _nonempty(poi) -> bool:
        try:
            return any(True for _ in poi.keys())
        except Exception:
            return False
    if not _nonempty(res.ct_poi) or not _nonempty(res.warped_t2w_poi):
        log.on_warning(f"[snapshot] empty POI; snap skipped: {snp_path.name}")
        return False
    ct_poi = res.ct_poi.extract_subregion(Location.Vertebra_Corpus)
    mr_poi = res.warped_t2w_poi.extract_subregion(Location.Vertebra_Corpus)
    ct_mri_snapshot(
        mrt_ref=res.warped_t2w, ct_ref=res.ct,
        vert_msk_mrt=res.ct_vert,      # cross-overlay: MR image + CT's vert seg
        subreg_ctd_mrt=ct_poi,
        vert_msk_ct=res.warped_t2w_vert,  # cross-overlay: CT image + warped MR vert seg
        subreg_ctd_ct=mr_poi,
        out_path=snp_path,
    )
    return True


def _part_path(dataset: Path, part_src: Path, ct_raw: Path, *, space_prefix: str = "ct") -> Path:
    """Output path for a non-in-phase Dixon part; same space tag + pair + ses folder."""
    space_tag = _space_tag_for(ct_raw, dataset, prefix=space_prefix)
    pair = _pair_folder(ct_raw, part_src)
    ses = _ses_of(ct_raw) or _ses_of(part_src)
    bf = _bidsfile(part_src, dataset)
    p = bf.get_changed_path(
        file_type="nii.gz", parent="registrated",
        info={"space": space_tag}, non_strict_mode=True,
    )
    parts = list(p.parts)
    root = parts.index("registrated")
    subj = root + 1
    nxt = subj + 1
    if nxt < len(parts) and parts[nxt].startswith("ses-"):
        insert_at = nxt + 1
        new = parts[:insert_at] + [pair] + parts[insert_at:]
    else:
        extra = ([f"ses-{ses}"] if ses else []) + [pair]
        new = parts[: subj + 1] + extra + parts[subj + 1 :]
    return Path(*new)


def register_subject_one_ct(
    dataset: Path,
    subject: str,
    ct_raw: Path,
    ct_sequ: str,
    t2w_raw_for_naming: Path,
    *,
    iso_mm: float | None = 0.8,
    ddevice: str = "cuda",
    gpu: int | None = 0,
    derivative_name: str = "derivative-spineps",
    space_prefix: str = "ct",
    skip_if_exists: bool = True,
    stitched_cache: tuple | None = None,
    restrict_mr_to: Path | None = None,
    verbose: bool = True,
) -> dict[str, Path] | None:
    """Run Polyrigid for one (subject, CT) pairing and write the registered files."""
    paths = _paths_for(dataset, ct_raw, t2w_raw_for_naming, space_prefix=space_prefix)
    pair_folder = _pair_folder(ct_raw, t2w_raw_for_naming)
    review = _load_review(dataset, subject, pair_folder)
    if review and review.get("do_not_register"):
        if verbose:
            log.on_neutral(f"[{subject} / ct-{ct_sequ}] review do_not_register=True -> skip")
        return None
    force_recompute = bool(review and review.get("recompute"))
    if skip_if_exists and not force_recompute \
            and all(paths[k].is_file() for k in ("ct", "t2w", "snp")):
        _link_snapshot(dataset, paths["snp"])
        # Backfill per-vertebra level snaps when the pair is skipped but no
        # ``snap/level_*/<pair>.png`` exists yet (e.g. user wiped ``snap/``).
        level_root = dataset / "registrated" / "snap"
        has_any_level = any(level_root.glob(f"level_*/{subject}__{_pair_folder(ct_raw, t2w_raw_for_naming)}__*.png"))
        if not has_any_level:
            try:
                snap_levels_pair(
                    dataset, paths["snp"].parent.parent,
                    subject=subject, levels_root=level_root,
                )
            except Exception as e:
                if _DEBUG_RERAISE:
                    raise
                log.on_warning(f"[{subject} / ct-{ct_sequ}] level snaps backfill failed: {e}")
        if verbose:
            log.on_neutral(f"[{subject} / ct-{ct_sequ}] already done -> {paths['ct'].parent}")
        return paths
    if force_recompute and verbose:
        log.on_log(f"[{subject} / ct-{ct_sequ}] review recompute=True -> bypass skip_if_exists")
    # NOTE: pair output dirs (``<pair>/CT``, ``<pair>/T2w``) are created AFTER a
    # successful registration, not before. Creating them up-front left empty
    # ``<pair>/CT`` and ``<pair>/T2w`` folders around on every pair that then
    # failed registration (SPINEPS crashes, no-shared-vertebra, etc.) — see the
    # 124 empty leaves found in Nov 2026.

    scratch = dataset / "_polyrigid" / subject / f"ct-{ct_sequ}"
    scratch.mkdir(parents=True, exist_ok=True)
    t_pair = time.perf_counter()
    try:
        res = register_stitched_t2w_to_ct(
            dataset, subject,
            ct_sequ=ct_sequ,
            out_dir=scratch,
            iso_mm=iso_mm, ddevice=ddevice, gpu=gpu,
            derivative_name=derivative_name,
            review=review,
            stitched=stitched_cache,
            restrict_mr_to=restrict_mr_to,
            verbose=verbose,
        )
    except Exception as e:
        log.on_fail(f"[{subject} / ct-{ct_sequ}] FAILED after {time.perf_counter()-t_pair:.1f}s: {e}")
        # "No shared vertebra" is a legitimate data situation (CT and MR cover
        # disjoint spine regions, e.g. cervical CT vs lumbar MR), not a code
        # bug — do not abort the sweep even in --debug mode.
        if _DEBUG_RERAISE and "No shared vertebra" not in str(e):
            raise
        return None

    # Registration succeeded — now create the pair output dirs so we don't
    # leave empty ``<pair>/CT`` and ``<pair>/T2w`` on failures.
    for p in {v.parent for v in paths.values()}:
        p.mkdir(parents=True, exist_ok=True)

    res.ct.save(paths["ct"], verbose=False)
    res.ct_vert.save(paths["ct_vert"], verbose=False)
    res.ct_subreg.save(paths["ct_subreg"], verbose=False)
    res.warped_t2w.save(paths["t2w"], verbose=False)
    res.warped_t2w_vert.save(paths["t2w_vert"], verbose=False)
    res.warped_t2w_subreg.save(paths["t2w_subreg"], verbose=False)
    # Snap is a QC artifact — never let a snap failure roll back a pair
    # whose registered NIfTIs are already on disk. Even with ``--debug``
    # the snap step is non-fatal: the registration succeeded, and
    # downstream steps (level snaps, review UI) already tolerate a
    # missing snap.
    try:
        wrote_snap = _write_snapshot(res, paths["snp"])
        if wrote_snap:
            _link_snapshot(dataset, paths["snp"])
    except Exception as e:
        log.on_warning(f"[{subject} / ct-{ct_sequ}] snap write failed, pair still registered: {e}")
        if _DEBUG_RERAISE:
            import traceback as _tb
            _tb.print_exc()

    # Every other Dixon part (water, fat, out-phase, ...) shares the acquisition
    # geometry of the in-phase stack, so it rides the exact same Polyrigid
    # field. We stitch each part's stations with TPTBox and warp with
    # ``reg.transform_nii``; the only thing that differs between contrasts is
    # the pixel content.
    # In ``restrict_mr_to`` (do_not_stitch_mr) mode the in-phase warp was fit
    # against a single MR station; applying that warp to a 3-station stitched
    # fat/water would resample the mosaic — producing a "stitched-looking"
    # part output that doesn't match the single-station in-phase. Restrict
    # the Dixon-part sources to this one station's siblings so each part
    # mirrors the in-phase coverage.
    if restrict_mr_to is not None:
        parts = _collect_dixon_parts([Path(restrict_mr_to)])
    else:
        parts = _collect_dixon_parts([Path(st) for st in _subject_t2w_candidates(dataset, subject)])
    extra_written: list[Path] = []
    for part_name, part_files in parts.items():
        if part_name == "inphase":
            continue  # already saved
        out_path = _part_path(dataset, part_files[0], ct_raw, space_prefix=space_prefix)
        if skip_if_exists and out_path.is_file():
            continue
        try:
            if len(part_files) == 1:
                stitched = to_nii(part_files[0], seg=False)
            else:
                stitched, _ = stitching(
                    part_files, scratch / f"t2w_{part_name}_stitched.nii.gz",
                    is_seg=False, min_value=0.0, bias_field=False,
                    verbose=False, dtype="auto",
                )
            # Mirror the inphase stitched save: drop each part's stitched
            # (pre-warp) image into rawdata-stitched/ so the inputs that fed
            # the registration are inspectable alongside the in-phase.
            try:
                save_stitched_part_image(dataset, part_files, stitched, verbose=False)
            except Exception as e:  # noqa: BLE001
                if _DEBUG_RERAISE:
                    raise
                if verbose:
                    log.on_warning(f"[{subject} / ct-{ct_sequ}] part-{part_name} save_stitched skipped ({e})")
            warped = res.reg.transform_nii(stitched)
            # Mirror the in-phase warp: trim to CT acquisition FOV so the
            # extra Dixon parts match the in-phase extent exactly.
            warped = apply_ct_fov_mask(warped, res.ct_fov_on_ref, fill=0)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            warped.save(out_path, verbose=False)
            extra_written.append(out_path)
        except Exception as e:
            log.on_fail(f"[{subject} / ct-{ct_sequ}] part-{part_name} FAILED: {e}")
            if _DEBUG_RERAISE:
                raise
    dt = time.perf_counter() - t_pair
    log.on_ok(
        f"[{subject} / ct-{ct_sequ}] wrote {paths['ct'].parent} "
        f"(+{len(extra_written)} extra Dixon part(s)) in {dt:.1f}s"
    )
    # Per-vertebra axial QC snaps into registrated/snap/level_<NAME>/. Non-fatal:
    # failure here must not roll back a successful registration.
    try:
        snap_levels_pair(
            dataset, paths["snp"].parent.parent,
            subject=subject, levels_root=dataset / "registrated" / "snap",
        )
    except Exception as e:
        if _DEBUG_RERAISE:
            raise
        log.on_warning(f"[{subject} / ct-{ct_sequ}] level snaps failed: {e}")
    # The pairing has been re-registered; drop the ``recompute`` flag so the
    # review GUI stops nagging and the next sweep won't redo it.
    _clear_recompute(dataset, subject, pair_folder)
    # Scratch cleanup: everything in ``_polyrigid/<subject>/ct-<N>/`` is
    # intermediate state that has already been consumed — the warped
    # NIfTIs + POIs went to ``registrated/<pair>/`` via the res.*.save()
    # calls in the caller, the stitched Dixon parts were warped and their
    # outputs saved, and the stitched/pristine T2w files were either
    # returned in memory or saved to ``rawdata-stitched/`` /
    # ``derivative-spineps/``. Nothing left is cache the next iteration
    # could reuse, so drop the whole dir.
    try:
        shutil.rmtree(scratch, ignore_errors=True)
    except OSError:
        pass
    return paths


def register_subject(
    dataset: Path,
    subject: str,
    *,
    iso_mm: float | None = 0.8,
    ddevice: str = "cuda",
    gpu: int | None = 0,
    derivative_name: str = "derivative-spineps",
    space_prefix: str = "ct",
    skip_if_exists: bool = True,
    auto_spineps: bool = True,
    verbose: bool = True,
) -> list[dict[str, Path]]:
    """Iterate every CT that has a SPINEPS mask and register the MR onto it.

    If ``auto_spineps`` is True and the subject has rawdata CTs / T2w stations
    but no SPINEPS outputs, run SPINEPS first (every sequ, including
    ``sequ-None``) so the subject becomes registrable in one pass. Existing
    outputs are kept - run_spineps' own caching only redoes missing files.
    """
    if auto_spineps:
        # Spinegan uses ``rawdata/<sub>/CT/``, NOVA uses ``rawdata/<sub>/ses-*/ct/``;
        # rglob covers both without caring about the parent dir case or depth.
        raw_cts = list(_subject_dir(dataset, subject).rglob("sub-*_ct.nii.gz"))
        raw_mrs = _subject_t2w_candidates(dataset, subject)
        have_any_raw = bool(raw_cts) and bool(raw_mrs)
        if have_any_raw:
            if verbose:
                log.on_neutral(f"[{subject}] ensuring SPINEPS segmentations ({derivative_name})")
            try:
                run_spineps_subject(
                    dataset, subject,
                    derivative_name=derivative_name,
                    use_cpu=(ddevice == "cpu")
                )
            except BaseException as e:  # SystemExit too
                if _DEBUG_RERAISE:
                    raise
                import traceback as _tb
                if verbose:
                    log.on_fail(f"[{subject}] SPINEPS FAILED: {type(e).__name__}: {e}")
                    _tb.print_exc()
            _mem_report(f"{subject} post-spineps")
    cts = _subject_ct_candidates(dataset, subject, derivative_name)
    mrs = _subject_t2w_candidates(dataset, subject)
    if not cts or not mrs:
        if verbose:
            log.on_neutral(f"[{subject}] skip (no CT with seg or no T2w station)")
        return []
    # Collect subject-level MR-side delete/remap from any pair review. The
    # review GUI treats MR remaps as subject-wide (the server applies them to
    # every MR station of the subject); the first non-empty list wins if
    # multiple pairs disagree. The review server no longer applies the remap
    # to SPINEPS masks on disk — it deletes the pair outputs so this pipeline
    # pass re-registers, applying the remap in memory during the stitch.
    subject_delete_mr: list[int] = []
    subject_remap_mr: dict[int, int] = {}
    # ``do_not_stitch_mr`` is a subject-wide switch: if ANY pair review for
    # this subject carries it, we skip the subject-level stitch and produce
    # one pair per (CT, MR station) combination instead.
    subject_no_stitch = False
    rv_dir = dataset / "registrated" / "review"
    if rv_dir.is_dir():
        for rv_path in sorted(rv_dir.glob(f"{subject}__*.json")):
            try:
                rv = json.loads(rv_path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not subject_delete_mr:
                subject_delete_mr = [
                    int(e["label"]) for e in rv.get("label_delete", [])
                    if e.get("side") == "mr" and "label" in e
                ]
            if not subject_remap_mr:
                subject_remap_mr = {
                    int(e["from"]): int(e["to"]) for e in rv.get("label_remap", [])
                    if e.get("side") == "mr" and "from" in e and "to" in e
                }
            if rv.get("do_not_stitch_mr"):
                subject_no_stitch = True
    # For each CT, pick the MR whose session date is closest. NOVA often has
    # the CT weeks after the MR (physically a different episode); Spinegan
    # instead images both within a few days of each other and encodes the
    # dates in the filename rather than a ``ses-*`` directory. A hard
    # same-session rule would skip every Spinegan subject whose CT and MR
    # are 1-3 days apart, so we match the nearest MR within a 60-day window.
    def _ses_date(p: Path) -> datetime | None:
        s = _ses_of(p)
        if s is None:
            return None
        try:
            return datetime.strptime(s, "%Y%m%d")
        except ValueError:
            return None

    mr_dates = [(mr, _ses_date(mr)) for mr in mrs]
    _SES_DAYS_MAX = 60

    # Build the pair list up-front so we can decide whether the subject-level
    # stitch is needed at all. Lazy stitch: if every pair's outputs already
    # exist (skip_if_exists=True, no review.recompute), the stitched volumes
    # are never used — don't build them.
    pairs: list[tuple[Path, str, Path]] = []
    if subject_no_stitch:
        for ct_raw, ct_sequ in cts:
            ct_date = _ses_date(ct_raw)
            for mr_raw in mrs:
                if ct_date is not None:
                    mr_d = _ses_date(mr_raw)
                    if mr_d is not None and abs((mr_d - ct_date).days) > _SES_DAYS_MAX:
                        if verbose:
                            gap = abs((mr_d - ct_date).days)
                            log.on_neutral(
                                f"[{subject} / ct-{ct_sequ} / mr {mr_raw.name}] "
                                f"skip (session gap {gap}d > {_SES_DAYS_MAX}d)"
                            )
                        continue
                pairs.append((ct_raw, ct_sequ, mr_raw))
    else:
        for ct_raw, ct_sequ in cts:
            ct_date = _ses_date(ct_raw)
            if ct_date is None or not any(d is not None for _, d in mr_dates):
                best_mr = mrs[0]
            else:
                best_mr = min(
                    (mr for mr, d in mr_dates if d is not None),
                    key=lambda mr: abs((_ses_date(mr) - ct_date).days),  # type: ignore[operator]
                )
                gap = abs((_ses_date(best_mr) - ct_date).days)  # type: ignore[operator]
                if gap > _SES_DAYS_MAX:
                    if verbose:
                        log.on_neutral(f"[{subject} / ct-{ct_sequ}] skip (nearest MR {gap}d away, > {_SES_DAYS_MAX}d)")
                    continue
            pairs.append((ct_raw, ct_sequ, best_mr))

    def _pair_needs_work(ct_raw: Path, mr_raw: Path) -> bool:
        paths = _paths_for(dataset, ct_raw, mr_raw, space_prefix=space_prefix)
        pair_folder = _pair_folder(ct_raw, mr_raw)
        review = _load_review(dataset, subject, pair_folder)
        if review and review.get("do_not_register"):
            return False
        if review and review.get("recompute"):
            return True
        if not skip_if_exists:
            return True
        return not all(paths[k].is_file() for k in ("ct", "t2w", "snp"))

    any_work = any(_pair_needs_work(c, m) for c, _, m in pairs)

    if subject_no_stitch:
        if verbose:
            log.on_log(
                f"[polyrigid] {subject}: do_not_stitch_mr=True -> one pair per "
                f"(CT, MR station), subject-level stitch skipped"
            )
        stitched_cache: tuple | None = None
    elif not any_work:
        if verbose:
            log.on_neutral(
                f"[polyrigid] {subject}: all {len(pairs)} pair output(s) already present; "
                f"skipping subject-level stitch"
            )
        stitched_cache = None
    else:
        try:
            t2w_img, t2w_vert, t2w_sub, _ = stitch_t2w_for_subject(
                dataset, subject,
                derivative_name=derivative_name,
                delete_mr=subject_delete_mr or None,
                remap_mr=subject_remap_mr or None,
                verbose=verbose,
            )
            stitched_cache = (t2w_img, t2w_vert, t2w_sub)
        except FileNotFoundError:
            # Shouldn't happen (we just verified mrs/cts above) but keep the path
            # safe for races where derivatives disappear mid-run.
            if verbose:
                log.on_warning(f"[{subject}] stitch skipped (no MR stations); falling back to per-pair stitch")
            stitched_cache = None

    _mem_report(f"{subject} post-stitch")
    written: list[dict[str, Path]] = []
    # Pair loop: in normal mode every pair rides the shared ``stitched_cache``
    # (one stitch per subject); in ``do_not_stitch_mr`` mode each pair uses
    # its single MR station via ``restrict_mr_to`` and ``stitched_cache=None``.
    for ct_raw, ct_sequ, mr_raw in pairs:
        got = register_subject_one_ct(
            dataset, subject, ct_raw, ct_sequ, mr_raw,
            iso_mm=iso_mm, ddevice=ddevice, gpu=gpu,
            derivative_name=derivative_name,
            space_prefix=space_prefix,
            skip_if_exists=skip_if_exists,
            stitched_cache=None if subject_no_stitch else stitched_cache,
            restrict_mr_to=mr_raw if subject_no_stitch else None,
            verbose=verbose,
        )
        if got is not None:
            written.append(got)
        _mem_report(f"{subject} post-pair ct-{ct_sequ}")
    # Note: the subject-level scratch ``_polyrigid/<subject>/`` is left in
    # place. The ``t2w_*_stitched*.nii.gz`` files are a cross-sweep cache
    # that ``stitch_t2w_station_set`` short-circuits on when every target
    # file exists — wiping them would force a re-stitch on the next sweep
    # even if every pair output is still valid. Per-CT children
    # (``ct-<N>/``) are still removed at the end of
    # ``register_subject_one_ct`` because that scratch isn't reused.
    return written


def iter_dataset_subjects(dataset: Path, subject_glob: str = "spinegan*") -> list[str]:
    """List subject ids via TPTBox' BIDS iterator; ``subject_glob`` filters the result."""
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
        bgi = BIDS_Global_info([str(dataset)], parents=["rawdata"], verbose=False)
        subjects = [sid for sid, _ in bgi.iter_subjects(sort=True)]
    return [sid for sid in subjects if fnmatch.fnmatch(sid, subject_glob)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/media/data/robert/datasets/dataset-spinegan_T2w_all")
    ap.add_argument("--derivative-name", default="derivative-spineps")
    ap.add_argument("--test", action="store_true",
                    help="Only print the names that would be written for spinegan0001.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--iso-mm", type=float, default=0.8)
    ap.add_argument("--ddevice", default="cuda")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--space-prefix", default="ct",
                    help="BIDS 'space-' key stem; the CT sequ is appended so the full tag "
                         "becomes space-<prefix>-<ct_sequ>.")
    ap.add_argument("--no-skip-existing", action="store_true")
    ap.add_argument("--subject-glob", default="spinegan*",
                    help="fnmatch pattern for subject ids (default: Spinegan; use '*' on NOVA).")
    ap.add_argument("--no-auto-spineps", action="store_true",
                    help="Do NOT run SPINEPS on-the-fly for subjects whose derivative-spineps "
                         "is missing. Default: run SPINEPS (every sequ, incl. sequ-None) first.")
    ap.add_argument("--debug", action="store_true",
                    help="Propagate caught errors from the sweep's broad except blocks instead of "
                         "logging them and continuing.")
    args = ap.parse_args()

    global _DEBUG_RERAISE
    _DEBUG_RERAISE = bool(args.debug)

    dataset = Path(args.dataset)

    if args.test:
        preview_naming(dataset, ["spinegan0001"], args.derivative_name,
                       space_prefix=args.space_prefix)
        return

    subjects = iter_dataset_subjects(dataset, subject_glob=args.subject_glob)
    if args.limit is not None:
        subjects = subjects[: args.limit]
    _start_mem_watchdog()
    log.on_log(f"Registering {len(subjects)} subject(s) under {dataset}/registrated/")
    ok_subjects = 0
    ok_pairings = 0
    t_sweep = time.perf_counter()
    for i, sid in enumerate(subjects, 1):
        log.on_bold(f"[{i}/{len(subjects)}] {sid}")
        t_subj = time.perf_counter()
        _mem_report(f"{sid} start")
        written = register_subject(
            dataset, sid,
            iso_mm=args.iso_mm, ddevice=args.ddevice, gpu=args.gpu,
            derivative_name=args.derivative_name,
            space_prefix=args.space_prefix,
            skip_if_exists=not args.no_skip_existing,
            auto_spineps=not args.no_auto_spineps,
        )
        dt_subj = time.perf_counter() - t_subj
        if written:
            ok_subjects += 1
            ok_pairings += len(written)
            log.on_ok(f"[{i}/{len(subjects)}] {sid} done in {dt_subj:.1f}s ({len(written)} pair(s))")
        else:
            log.on_neutral(f"[{i}/{len(subjects)}] {sid} no pairs written ({dt_subj:.1f}s)")
        _release_between_subjects()
        _mem_report(f"{sid} end")
        #if args.debug and "spinegan0042"==sid:
        #    break
    log.on_ok(
        f"Done: {ok_subjects}/{len(subjects)} subjects, {ok_pairings} CT pairings written "
        f"in {time.perf_counter()-t_sweep:.1f}s."
    )


if __name__ == "__main__":
    sys.exit(main())
