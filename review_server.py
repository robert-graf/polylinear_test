"""Registration review server.

A Flask app that lists every registered pairing across one or more BIDS
datasets, serves its QC snapshot, and lets the user record decisions
(recompute, wrong vertebrae, forced label remaps, forced label deletes,
and per-pairing registration overrides) into a JSON file alongside the
snapshot tree. The companion pipeline hooks in
:mod:`register_t2w_to_ct` / :mod:`run_registration_dataset` read these
JSONs on the next sweep.

Review JSONs land at
``<dataset>/registrated/review/<subject>__<pair>.json`` — outside the
three files guarded by ``skip_if_exists`` in
``register_subject_one_ct``, so the sweep ignores the review tree unless
a hook explicitly reads it.

Bind defaults to ``127.0.0.1``: open in a Mac browser via
``ssh -L 8787:localhost:8787 <host>``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
from flask import Flask, abort, jsonify, redirect, render_template, request, send_file, url_for

from TPTBox import Location, Vertebra_Instance, calc_poi_from_subreg_vert, to_nii
from TPTBox.spine.snapshot2D.snapshot_templates import mri_snapshot

# RIGID_SUBREGS is defined in register_t2w_to_ct — avoid importing the whole
# module (heavy, torch-dependent) and inline the same 9-POI list here.
RIGID_SUBREGS = (
    Location.Vertebra_Corpus,
    Location.Vertebra_Corpus_border,
    Location.Vertebral_Body_Endplate_Superior,
    Location.Vertebral_Body_Endplate_Inferior,
    Location.Spinosus_Process,
    Location.Costal_Process_Left,
    Location.Costal_Process_Right,
    Location.Superior_Articular_Left,
    Location.Superior_Articular_Right,
)


# --------------------------------------------------------------------------- data model
@dataclass(frozen=True)
class Pairing:
    """A single registered (CT, T2w) pairing identified by its snap symlink."""
    dataset_slug: str
    dataset_root: Path
    subject: str
    session: str | None
    pair: str
    snap_path: Path       # real file (resolved from the symlink)
    link_name: str        # the basename in registrated/snap/side

    @property
    def key(self) -> str:
        """``<subject>__<pair>`` — same prefix the snap symlink uses."""
        return f"{self.subject}__{self.pair}"

    @property
    def review_path(self) -> Path:
        return self.dataset_root / "registrated" / "review" / f"{self.key}.json"


def _dataset_slug(root: Path) -> str:
    """``dataset-spinegan_T2w_all`` -> ``spinegan``; ``dataset-nova`` -> ``nova``."""
    name = root.name
    if name.startswith("dataset-"):
        name = name[len("dataset-"):]
    return name.split("_", 1)[0]


# Snap symlink filename convention (set by run_registration_dataset._link_snapshot):
# "<subject>__<pair>__<snap-basename>_snp.png"
_LINK_SPLIT = re.compile(r"^(?P<subject>[^_].*?)__(?P<pair>T2w-[^_]+_ct-[^_]+)__(?P<rest>.+_snp\.png)$")


def _parse_link_name(name: str) -> tuple[str, str] | None:
    m = _LINK_SPLIT.match(name)
    if m is None:
        return None
    subject = m.group("subject")
    # Canonicalise: strip the NOVA ``sub-`` folder prefix so the pair key
    # matches the pipeline's bare subject id (and old pre-fix symlinks
    # dedupe against new bare-form symlinks on the same pairing).
    if subject.startswith("sub-"):
        subject = subject[len("sub-"):]
    return subject, m.group("pair")


def _natural_key(s: str) -> list:
    """Split ``s`` into alternating text/int chunks so ``ct-7`` sorts before ``ct-14``.

    Plain lexical sort gives ``ct-14 < ct-7`` because ``'1' < '7'``. We split on
    digit runs, convert the digit runs to ``int``, and let Python compare
    tuples element-wise, which gives ``[... 'ct-', 7] < [... 'ct-', 14]``.
    """
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]


_PAIR_SPLIT = re.compile(r"^T2w-(?P<t2w>[^_]+)_ct-(?P<ct>[^_]+)$")


def _parse_pair_sequs(pair: str) -> tuple[str, str] | None:
    """``T2w-301_ct-204`` -> (``"301"``, ``"204"``). The T2w side is the lead station."""
    m = _PAIR_SPLIT.match(pair)
    if m is None:
        return None
    return m.group("t2w"), m.group("ct")


def _derivative_subject_dir(root: Path, subject: str) -> Path | None:
    """Return the ``derivative-spineps`` subject directory, trying bare + ``sub-`` prefix."""
    base = root / "derivative-spineps"
    for cand in (base / subject, base / f"sub-{subject}"):
        if cand.is_dir():
            return cand
    return None


def _find_spineps_snap(p: "Pairing", side: str) -> Path | None:
    """Locate the SPINEPS QC snapshot for either the stitched T2w or the CT of a pairing.

    ``side``: ``"mr"`` → stitched-T2w snap (``T2w/`` + ``sequ-stitched-<lead>…``),
    ``"ct"`` → CT snap (``CT|ct/`` + ``sequ-<ct_sequ>…_mod-ct…``).
    """
    sequs = _parse_pair_sequs(p.pair)
    if sequs is None:
        return None
    t2w_lead, ct_sequ = sequs
    sub_dir = _derivative_subject_dir(p.dataset_root, p.subject)
    if sub_dir is None:
        return None
    def _first(pat: str) -> Path | None:
        for hit in sorted(sub_dir.glob(pat)):
            if hit.is_file() and ".old." not in hit.name:
                return hit
        return None

    if side == "mr":
        # Prefer the stitched snap written by ``save_stitched_outputs``.
        # ``_stitched_sequ_tag`` sorts the station sequs by (len, lex), so
        # for Spinegan 0004's stations [6, 14] the file is tagged
        # ``stitched-6-14`` even though the pair's lead is 14. Match the
        # lead anywhere in the dash-separated station list, not only as
        # the first token. Fall back to the per-station SPINEPS snap for
        # pairings registered before the stitched save was added.
        stitched_rx = re.compile(
            rf"_sequ-stitched-(?:[^_-]+-)*{re.escape(t2w_lead)}(?:-[^_-]+)*_"
        )
        for hit in sorted(sub_dir.glob("**/T2w/*_sequ-stitched-*_seg-spine_snp.png")):
            if hit.is_file() and ".old." not in hit.name and stitched_rx.search(hit.name):
                return hit
        return _first(f"**/T2w/*_sequ-{t2w_lead}_*_seg-spine_snp.png")
    if side == "ct":
        # ``*mod-ct*`` (no leading underscore) tolerates both
        # ``sequ-204_mod-ct…`` (spinegan, no acq token) and
        # ``sequ-203_acq-sag_mod-ct…`` (NOVA, with acq).
        for mod_dir in ("CT", "ct"):
            hit = _first(f"**/{mod_dir}/*_sequ-{ct_sequ}_*mod-ct*_seg-spine_snp.png")
            if hit is not None:
                return hit
        # Fallback: some SPINEPS CT snaps land at the subject root instead of a
        # ``CT/`` modality subfolder (e.g. spinegan0055/sequ-2014). Mirror the
        # MR-side fallback so they still render.
        return _first(f"*_sequ-{ct_sequ}_*mod-ct*_seg-spine_snp.png")
    return None


def _session_from_real_path(real: Path, dataset_root: Path) -> str | None:
    """Pull the ``ses-X`` from the resolved snap path, if nested that way."""
    try:
        rel = real.relative_to(dataset_root)
    except ValueError:
        return None
    for part in rel.parts:
        if part.startswith("ses-"):
            return part[len("ses-"):]
    return None


def discover_pairings(dataset_roots: Iterable[Path]) -> list[Pairing]:
    """Walk every ``registrated/snap/side/*.png`` symlink and build Pairings."""
    out: list[Pairing] = []
    for root in dataset_roots:
        side = root / "registrated" / "snap" / "side"
        if not side.is_dir():
            continue
        slug = _dataset_slug(root)
        for link in sorted(side.iterdir()):
            if not link.is_symlink() or link.suffix.lower() != ".png":
                continue
            parsed = _parse_link_name(link.name)
            if parsed is None:
                continue
            subject, pair = parsed
            real = link.resolve()
            if not real.is_file():
                continue
            out.append(Pairing(
                dataset_slug=slug,
                dataset_root=root,
                subject=subject,
                session=_session_from_real_path(real, root),
                pair=pair,
                snap_path=real,
                link_name=link.name,
            ))
    return out


# --------------------------------------------------------------------------- review JSON
_REVIEW_VERSION = 1
_OVERRIDE_KEYS = ("iso_mm", "crop_margin_vox", "refine_independent", "crop_ct_to_vert", "trim_mr_s1", "weight_sacrum_top")
_REFINE_CHOICES = (None, True, False, "non_horn")
_SIDE_CHOICES = ("mr", "ct")


def _empty_review(p: Pairing) -> dict:
    return {
        "version": _REVIEW_VERSION,
        "dataset": p.dataset_slug,
        "subject": p.subject,
        "session": p.session,
        "pair": p.pair,
        "checked": False,
        "recompute": False,
        "do_not_register": False,
        "do_not_stitch_mr": False,
        "mutating_updated_at": None,  # bumped only when label_remap / label_delete / wrong_wks / do_not_stitch_mr change
        "wrong_wks": [],
        "label_remap": [],
        "label_delete": [],
        "overrides": {k: None for k in _OVERRIDE_KEYS},
        "notes": "",
        "updated_at": None,
    }


def load_review(p: Pairing) -> dict:
    """Return the on-disk review for ``p``, or the empty template."""
    if not p.review_path.is_file():
        return _empty_review(p)
    try:
        data = json.loads(p.review_path.read_text())
    except (OSError, json.JSONDecodeError):
        return _empty_review(p)
    merged = _empty_review(p)
    merged.update({k: v for k, v in data.items() if k in merged})
    merged["overrides"] = {**merged["overrides"], **(data.get("overrides") or {})}
    return merged


def _coerce_wk_list(value) -> list[int]:
    if not isinstance(value, list):
        return []
    valid = {int(v.value) for v in Vertebra_Instance}
    out: list[int] = []
    for x in value:
        try:
            i = int(x)
        except (TypeError, ValueError):
            continue
        if i in valid and i not in out:
            out.append(i)
    return out


def _coerce_remap(value) -> list[dict]:
    if not isinstance(value, list):
        return []
    valid = {int(v.value) for v in Vertebra_Instance}
    out: list[dict] = []
    for row in value:
        if not isinstance(row, dict):
            continue
        side = row.get("side")
        try:
            frm = int(row.get("from"))
            to = int(row.get("to"))
        except (TypeError, ValueError):
            continue
        if side not in _SIDE_CHOICES or frm not in valid or to not in valid:
            continue
        out.append({"side": side, "from": frm, "to": to})
    return out


def _normalize_remap_list(value) -> list[tuple[str, int, int]]:
    """Order-independent key for comparing two remap lists across saves."""
    if not isinstance(value, list):
        return []
    key: list[tuple[str, int, int]] = []
    for row in value:
        if not isinstance(row, dict):
            continue
        try:
            key.append((str(row.get("side")), int(row.get("from")), int(row.get("to"))))
        except (TypeError, ValueError):
            continue
    key.sort()
    return key


def _normalize_wk_list(value) -> tuple[int, ...]:
    """Order-independent key for comparing two wrong_wks lists across saves."""
    if not isinstance(value, list):
        return ()
    out: list[int] = []
    for x in value:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return tuple(sorted(set(out)))


def _normalize_delete_list(value) -> list[tuple[str, int]]:
    """Order-independent key for comparing two delete lists across saves."""
    if not isinstance(value, list):
        return []
    key: list[tuple[str, int]] = []
    for row in value:
        if not isinstance(row, dict):
            continue
        try:
            key.append((str(row.get("side")), int(row.get("label"))))
        except (TypeError, ValueError):
            continue
    key.sort()
    return key


def _coerce_delete(value) -> list[dict]:
    if not isinstance(value, list):
        return []
    valid = {int(v.value) for v in Vertebra_Instance}
    out: list[dict] = []
    for row in value:
        if not isinstance(row, dict):
            continue
        side = row.get("side")
        try:
            lbl = int(row.get("label"))
        except (TypeError, ValueError):
            continue
        if side not in _SIDE_CHOICES or lbl not in valid:
            continue
        out.append({"side": side, "label": lbl})
    return out


def _coerce_overrides(value) -> dict:
    if not isinstance(value, dict):
        value = {}
    out = {k: None for k in _OVERRIDE_KEYS}
    try:
        iso = value.get("iso_mm")
        out["iso_mm"] = float(iso) if iso not in (None, "", "null") else None
    except (TypeError, ValueError):
        pass
    try:
        crop = value.get("crop_margin_vox")
        out["crop_margin_vox"] = int(crop) if crop not in (None, "", "null") else None
    except (TypeError, ValueError):
        pass
    refine = value.get("refine_independent")
    if refine in ("null", "", None):
        out["refine_independent"] = None
    elif refine in ("true", True):
        out["refine_independent"] = True
    elif refine in ("false", False):
        out["refine_independent"] = False
    elif refine == "non_horn":
        out["refine_independent"] = "non_horn"
    crop_ct = value.get("crop_ct_to_vert")
    if crop_ct in (None, "", "null"):
        out["crop_ct_to_vert"] = None
    else:
        out["crop_ct_to_vert"] = bool(crop_ct)
    trim_s1 = value.get("trim_mr_s1")
    if trim_s1 in (None, "", "null"):
        out["trim_mr_s1"] = None
    else:
        out["trim_mr_s1"] = bool(trim_s1)
    w_sac = value.get("weight_sacrum_top")
    if w_sac in (None, "", "null"):
        out["weight_sacrum_top"] = None
    else:
        out["weight_sacrum_top"] = bool(w_sac)
    return out


_VERT_RX = re.compile(
    r"^(?P<stem>.+?)_mod-(?P<mod>[^_]+)(?P<rest>(?:_part-[^_]+)?)_seg-vert_msk\.nii\.gz$"
)


def _vert_to_img_name(vert_name: str) -> str | None:
    """Translate ``…_mod-<MOD>[_part-<PART>]_seg-vert_msk.nii.gz`` to the raw image name."""
    m = _VERT_RX.match(vert_name)
    if m is None:
        return None
    stem = m.group("stem")
    mod = m.group("mod")
    part_tag = m.group("rest")  # "" or "_part-<PART>"
    return f"{stem}{part_tag}_{mod}.nii.gz"


def _find_img_for_seg(vert_path: Path, dataset_root: Path) -> Path | None:
    """Image that produced ``vert_path``. Looks in ``rawdata-stitched/`` then ``rawdata/``."""
    img_name = _vert_to_img_name(vert_path.name)
    if img_name is None:
        return None
    try:
        rel = vert_path.relative_to(dataset_root / "derivative-spineps").parent
    except ValueError:
        return None
    for root_name in ("rawdata-stitched", "rawdata"):
        cand = dataset_root / root_name / rel / img_name
        if cand.is_file():
            return cand
    return None


def _build_remap_lut(remap: list[dict], max_in: int) -> np.ndarray:
    """LUT that maps vertebra body + ``+100`` IVD + ``+200`` endplate in one pass."""
    highest_target = 0
    for e in remap:
        highest_target = max(highest_target, int(e["from"]) + 200, int(e["to"]) + 200)
    cap = max(max_in, highest_target) + 1
    lut = np.arange(cap, dtype=np.int32)
    for e in remap:
        f = int(e["from"])
        t = int(e["to"])
        for off in (0, 100, 200):
            if f + off < cap:
                lut[f + off] = t + off
    return lut


def _preserve_as_old(path: Path) -> Path:
    """Return the ``.old.`` sibling, creating it from ``path`` on first touch.

    Mirrors ``register_t2w_to_ct._preserve_old`` semantics: first-write-wins so
    the pristine SPINEPS output is never clobbered by successive remaps.
    """
    stem, _, ext = path.name.partition(".")
    old_path = path.with_name(f"{stem}.old.{ext}" if ext else f"{stem}.old")
    if not old_path.exists():
        path.replace(old_path)
    return old_path


def _apply_remap_to_file(vert_path: Path, remap: list[dict]) -> bool:
    """Apply (or clear) the remap on a vert mask. Always sources from ``.old.`` sibling."""
    old_path = _preserve_as_old(vert_path)
    source = to_nii(old_path, seg=True)
    if not remap:
        # No remap → restore pristine.
        source.save(vert_path, verbose=False)
        return True
    arr = source.get_seg_array().astype(np.int32)
    lut = _build_remap_lut(remap, int(arr.max()))
    out = source.set_array(lut[arr], seg=True)
    out.save(vert_path, verbose=False)
    return True


def _regenerate_spineps_snap(vert_path: Path, dataset_root: Path) -> bool:
    """Recompute the SPINEPS-style ``_seg-spine_snp.png`` for a vert mask on disk.

    Also rewrites the ``_seg-spine_ctd.json`` so the POI matches the new labeling.
    """
    name = vert_path.name
    spine_path = vert_path.with_name(name.replace("_seg-vert_msk.", "_seg-spine_msk."))
    snp_path = vert_path.with_name(name.replace("_seg-vert_msk.nii.gz", "_seg-spine_snp.png"))
    poi_path = vert_path.with_name(name.replace("_seg-vert_msk.nii.gz", "_seg-spine_ctd.json"))
    if not spine_path.is_file():
        return False
    img_path = _find_img_for_seg(vert_path, dataset_root)
    if img_path is None:
        return False
    vert = to_nii(vert_path, seg=True)
    spine = to_nii(spine_path, seg=True)
    poi = calc_poi_from_subreg_vert(vert, spine, subreg_id=list(RIGID_SUBREGS))
    poi.save(poi_path, verbose=False)
    corpus_poi = poi.extract_subregion(Location.Vertebra_Corpus)
    mode = "CT" if "mod-ct" in name else "MRI"
    mri_snapshot(img_path, vert, corpus_poi, subreg_msk=spine, out_path=snp_path, mode=mode)
    return True


def _gather_mr_vert_masks(p: Pairing) -> list[Path]:
    """Every MR vert mask under this subject - per-station and stitched variants.

    The remap applies at the subject level: all stations and the stitched
    derivative must be kept in sync so the next sweep's re-stitch still reflects
    the correction (sweep stitches from per-station), and the GUI's "Stitched
    T2w (SPINEPS)" preview shows the same labeling.
    """
    sub_dir = _derivative_subject_dir(p.dataset_root, p.subject)
    if sub_dir is None:
        return []
    return [
        f for f in sub_dir.rglob("T2w/*_seg-vert_msk.nii.gz")
        if f.is_file() and ".old." not in f.name
    ]


def _gather_ct_vert_masks(p: Pairing) -> list[Path]:
    """CT vert mask for this pair's CT sequ only (CT remap is per-pair)."""
    sub_dir = _derivative_subject_dir(p.dataset_root, p.subject)
    if sub_dir is None:
        return []
    sequs = _parse_pair_sequs(p.pair)
    if sequs is None:
        return []
    _, ct_sequ = sequs
    out: list[Path] = []
    for mod_dir in ("CT", "ct"):
        for f in sub_dir.rglob(f"{mod_dir}/*_sequ-{ct_sequ}_*mod-ct*_seg-vert_msk.nii.gz"):
            if f.is_file() and ".old." not in f.name:
                out.append(f)
    return out


def _restore_pristine_vert_masks(p: Pairing, log: list[str]) -> int:
    """Restore any ``.old.`` SPINEPS vert mask backups left by previous in-place
    remap applies, so the pipeline reads pristine SPINEPS output and applies the
    current review's remap in memory itself. Cheap: file renames only.
    """
    restored = 0
    for vp in _gather_mr_vert_masks(p) + _gather_ct_vert_masks(p):
        stem, _, ext = vp.name.partition(".")
        old = vp.with_name(f"{stem}.old.{ext}" if ext else f"{stem}.old")
        if old.exists():
            try:
                old.replace(vp)
                restored += 1
            except OSError as e:
                log.append(f"restore failed on {vp.name}: {e}")
    if restored:
        log.append(f"restored {restored} pristine SPINEPS vert mask(s)")
    return restored


def _delete_pair_outputs(p: Pairing, log: list[str]) -> int:
    """Delete this pair's registered output files so the next sweep recomputes.

    Target: the pair folder under ``registrated/<subject>/[ses-X/]<pair>/`` plus
    EVERY flat snap symlink under ``registrated/snap/side/`` and every per-level
    PNG under ``registrated/snap/level_*/`` that belongs to this pair. The sweep's
    ``skip_if_exists`` gate tests for the warped CT/T2w/snap under that pair folder
    (the pipeline currently writes them into a ``CT/`` / ``T2w/`` subfolder; older
    runs wrote them at the pair root -- both layouts get wiped here so the ``skip``
    gate reliably fails).

    Historical note: this used to resolve ``pair_dir`` as ``p.snap_path.parent.parent``
    which only worked when the snap was nested inside a modality subfolder. On
    sessioned layouts with a flat snap (``.../<pair>/snp.png``) that walked up to the
    session folder, the guard rejected it, and the delete silently no-op'd. Pair_dir
    is now found by walking parents until the name matches ``p.pair`` (robust to
    both layouts) with a dataset-root fallback.
    """
    expected_root = (p.dataset_root / "registrated").resolve()

    pair_dir: Path | None = None
    for cand in (p.snap_path, *p.snap_path.parents):
        if cand.name == p.pair and cand.is_dir():
            pair_dir = cand
            break
    if pair_dir is None:
        # Fallback: build it from the known subject / session / pair triple.
        session_part = (f"ses-{p.session}",) if p.session else ()
        candidate = p.dataset_root.joinpath("registrated", p.subject, *session_part, p.pair)
        if candidate.is_dir():
            pair_dir = candidate
    if pair_dir is None:
        log.append(
            f"delete-skipped: no pair_dir for {p.key!r} — snap={p.snap_path} "
            f"subject={p.subject} session={p.session}"
        )
        return 0

    try:
        resolved = pair_dir.resolve()
    except OSError as e:
        log.append(f"delete-skipped: resolve failed: {e}")
        return 0
    if expected_root not in resolved.parents:
        log.append(f"delete-skipped: {resolved} not under {expected_root}")
        return 0

    removed = 0
    for f in sorted(pair_dir.rglob("*"), reverse=True):
        try:
            if f.is_symlink() or f.is_file():
                f.unlink()
                removed += 1
            elif f.is_dir():
                f.rmdir()
        except OSError as e:
            log.append(f"delete failed on {f.name}: {e}")

    # Flat-side symlinks: unlink EVERY file in snap/side/ whose basename starts
    # with ``<subject>__<pair>__``. ``p.link_name`` is only the one symlink
    # that was discovered when the pairings cache was built; old runs or
    # orphan links (e.g. produced by a code layout change) can leave siblings
    # pointing at stale targets which otherwise survive forever.
    snap_dir = p.dataset_root / "registrated" / "snap"
    side_dir = snap_dir / "side"
    prefix = f"{p.key}__"
    if side_dir.is_dir():
        for link in side_dir.iterdir():
            if not link.name.startswith(prefix):
                continue
            try:
                link.unlink()
                removed += 1
            except OSError as e:
                log.append(f"delete failed on {link.name}: {e}")

    # Per-vertebra snaps under snap/level_*/<key>__<LEVEL>.png — likewise cleaned
    # so the next sweep writes a fresh set rather than mixing stale levels with
    # newly-registered ones.
    if snap_dir.is_dir():
        for level_png in snap_dir.glob(f"level_*/{p.key}__*.png"):
            try:
                level_png.unlink()
                removed += 1
            except OSError as e:
                log.append(f"delete failed on {level_png.name}: {e}")

    rel = pair_dir.relative_to(p.dataset_root)
    log.append(f"deleted {removed} file(s) under {rel} — sweep will recompute")
    return removed


def save_review(p: Pairing, data: dict) -> dict:
    """Validate ``data`` into the on-disk schema and write it atomically."""
    clean = _empty_review(p)
    clean["checked"] = bool(data.get("checked"))
    clean["recompute"] = bool(data.get("recompute"))
    clean["do_not_register"] = bool(data.get("do_not_register"))
    clean["do_not_stitch_mr"] = bool(data.get("do_not_stitch_mr"))
    clean["wrong_wks"] = _coerce_wk_list(data.get("wrong_wks"))
    clean["label_remap"] = _coerce_remap(data.get("label_remap"))
    clean["label_delete"] = _coerce_delete(data.get("label_delete"))
    clean["overrides"] = _coerce_overrides(data.get("overrides"))
    notes = data.get("notes") or ""
    clean["notes"] = str(notes).strip()
    clean["updated_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    # When label_remap or label_delete change, don't rewrite SPINEPS masks here
    # — that took 20–30 s/save. Instead, trigger a recompute: restore any
    # pristine ``.old.`` baselines left by the old in-place code path, then
    # delete the registered pair outputs. The sweep's ``skip_if_exists`` gate
    # fails, the pair re-registers, and the pipeline reads this JSON to apply
    # label_remap/label_delete in memory during subject-level stitching.
    remap_log: list[str] = []
    prev: dict = {}
    if p.review_path.is_file():
        try:
            prev = json.loads(p.review_path.read_text()) or {}
        except (OSError, json.JSONDecodeError):
            prev = {}
    mutating_changed = (
        _normalize_remap_list(prev.get("label_remap")) != _normalize_remap_list(clean["label_remap"])
        or _normalize_delete_list(prev.get("label_delete")) != _normalize_delete_list(clean["label_delete"])
        or _normalize_wk_list(prev.get("wrong_wks")) != _normalize_wk_list(clean["wrong_wks"])
        or bool(prev.get("do_not_stitch_mr")) != bool(clean["do_not_stitch_mr"])
    )
    if mutating_changed:
        clean["mutating_updated_at"] = clean["updated_at"]
        try:
            _restore_pristine_vert_masks(p, remap_log)
            _delete_pair_outputs(p, remap_log)
        except Exception as e:
            remap_log.append(f"recompute-trigger FAILED: {e}")
            traceback.print_exc()
    else:
        # Carry over so pure checkbox/notes saves don't re-trigger the pending chip.
        clean["mutating_updated_at"] = prev.get("mutating_updated_at")
        remap_log.append("skipped: remap/delete unchanged")

    p.review_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.review_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean, indent=2))
    tmp.replace(p.review_path)

    clean["_remap_log"] = remap_log
    return clean


def _remap_pending(p: Pairing, review: dict) -> bool:
    """True when the pair's registered output is older than the last *mutating*
    save (label_remap / label_delete / wrong_wks), so the sweep hasn't yet
    realised the current review state. Uses ``mutating_updated_at`` — which is
    only bumped on mutating changes — so pure checkbox or notes saves don't
    flip the chip back to pending.
    """
    if not (review.get("label_remap") or review.get("label_delete") or review.get("wrong_wks")):
        return False
    stamp = review.get("mutating_updated_at")
    if not stamp:
        # No mutating timestamp recorded (e.g. JSON predates this field): if
        # the registered output exists, trust it; otherwise mark pending.
        return not p.snap_path.exists()
    try:
        review_mtime = _dt.datetime.fromisoformat(stamp).timestamp()
    except (TypeError, ValueError):
        return False
    try:
        snap_mtime = p.snap_path.stat().st_mtime
    except OSError:
        return True
    return snap_mtime < review_mtime


def _status_chips(review: dict, remap_pending: bool = False) -> list[str]:
    chips: list[str] = []
    if review.get("do_not_register"):
        chips.append("do-not-register")
    if review.get("checked"):
        chips.append("checked")
    if review.get("recompute"):
        chips.append("recompute")
    if review.get("label_remap"):
        chips.append("remap-pending" if remap_pending else "remap-applied")
    if review.get("label_delete"):
        chips.append("delete")
    if any(v is not None for v in review.get("overrides", {}).values()):
        chips.append("overrides")
    if (review.get("notes") or "").strip():
        chips.append("notes")
    if review.get("wrong_wks"):
        chips.append("wrong-wks")
    if not chips:
        chips.append("pending")
    return chips


# --------------------------------------------------------------------------- Flask app
def create_app(dataset_roots: list[Path]) -> Flask:
    app = Flask(__name__)
    pairings_cache: dict[str, Pairing] = {}

    def _refresh_cache() -> None:
        pairings_cache.clear()
        for p in discover_pairings(dataset_roots):
            pairings_cache[f"{p.dataset_slug}/{p.key}"] = p

    def _get(dataset_slug: str, pair_key: str) -> Pairing:
        token = f"{dataset_slug}/{pair_key}"
        if token not in pairings_cache:
            _refresh_cache()
        p = pairings_cache.get(token)
        if p is None:
            abort(404)
        return p

    _refresh_cache()

    @app.route("/healthz")
    def healthz():
        return "ok"

    @app.route("/")
    def index():
        slugs = sorted({p.dataset_slug for p in pairings_cache.values()})
        resp = app.make_response(render_template("index.html", slugs=slugs))
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/api/pairings.json")
    def api_pairings():
        _refresh_cache()
        rows = []
        for p in pairings_cache.values():
            review = load_review(p)
            rows.append({
                "dataset": p.dataset_slug,
                "key": p.key,
                "subject": p.subject,
                "pair": p.pair,
                "session": p.session,
                "chips": _status_chips(review, _remap_pending(p, review)),
                "snap_url": url_for("snap", dataset_slug=p.dataset_slug, pair_key=p.key),
                "detail_url": url_for("pair_detail", dataset_slug=p.dataset_slug, pair_key=p.key),
            })
        rows.sort(key=lambda r: (r["dataset"], _natural_key(r["subject"]), _natural_key(r["pair"])))
        resp = jsonify(rows)
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.route("/snap/<dataset_slug>/<pair_key>.png")
    def snap(dataset_slug: str, pair_key: str):
        p = _get(dataset_slug, pair_key)
        return send_file(p.snap_path, mimetype="image/png")

    @app.route("/spineps/<dataset_slug>/<pair_key>/<side>.png")
    def spineps_snap(dataset_slug: str, pair_key: str, side: str):
        if side not in ("mr", "ct"):
            abort(404)
        p = _get(dataset_slug, pair_key)
        hit = _find_spineps_snap(p, side)
        if hit is None:
            abort(404)
        return send_file(hit, mimetype="image/png")

    # Per-vertebra axial QC snaps produced by snap_levels.py. Lives in
    # ``<dataset>/registrated/snap/level_<NAME>/<subject>__<pair>__<NAME>.png``.
    _LEVEL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

    def _level_file(p: "Pairing", level: str) -> Path | None:
        if not _LEVEL_NAME_RE.match(level):
            return None
        snap_root = p.dataset_root / "registrated" / "snap" / f"level_{level}"
        hit = snap_root / f"{p.key}__{level}.png"
        return hit if hit.is_file() else None

    def _levels_for_pair(p: "Pairing") -> list[str]:
        snap_root = p.dataset_root / "registrated" / "snap"
        if not snap_root.is_dir():
            return []
        order = Vertebra_Instance.order_dict()
        found: list[str] = []
        for d in snap_root.glob("level_*"):
            if not d.is_dir():
                continue
            name = d.name[len("level_"):]
            if (d / f"{p.key}__{name}.png").is_file():
                found.append(name)
        # Sort cranial -> caudal when the name maps to a Vertebra_Instance; unknown names sort last alphabetically.
        name_to_id = {v.name: int(v.value) for v in Vertebra_Instance}
        found.sort(key=lambda n: (order.get(name_to_id.get(n, -1), 10_000), n))
        return found

    @app.route("/levels/<dataset_slug>/<pair_key>")
    def levels_page(dataset_slug: str, pair_key: str):
        p = _get(dataset_slug, pair_key)
        levels = _levels_for_pair(p)
        return render_template("levels.html", pairing=p, levels=levels)

    @app.route("/levels/<dataset_slug>/<pair_key>/<level>.png")
    def levels_img(dataset_slug: str, pair_key: str, level: str):
        p = _get(dataset_slug, pair_key)
        hit = _level_file(p, level)
        if hit is None:
            abort(404)
        return send_file(hit, mimetype="image/png")

    def _vert_options() -> list[dict]:
        order = Vertebra_Instance.order_dict()
        items = [(int(v.value), v.name) for v in Vertebra_Instance]
        items.sort(key=lambda kv: order.get(kv[0], 10_000))
        return [{"id": i, "name": n} for i, n in items]

    @app.route("/pair/<dataset_slug>/<pair_key>/delete-outputs", methods=["POST"])
    def pair_delete_outputs(dataset_slug: str, pair_key: str):
        """Force-delete this pair's registered outputs so the next sweep rebuilds.

        Same effect as a mutating-field change on save, but reachable via a
        single button for cosmetic or no-op re-saves (e.g. to reuse a
        just-updated subject-level setting like ``do_not_stitch_mr``).
        """
        p = _get(dataset_slug, pair_key)
        log: list[str] = []
        try:
            _restore_pristine_vert_masks(p, log)
            _delete_pair_outputs(p, log)
        except Exception as e:
            log.append(f"delete FAILED: {e}")
        # Bump mutating_updated_at so the status chip ("Pending — …") reflects
        # the manual delete alongside what mutating saves already do.
        review = load_review(p)
        review["mutating_updated_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        p.review_path.parent.mkdir(parents=True, exist_ok=True)
        p.review_path.write_text(json.dumps(review, indent=2))
        return jsonify({
            "ok": True,
            "log": log,
            "chips": _status_chips(review, _remap_pending(p, review)),
            "remap_pending": _remap_pending(p, review),
        })

    @app.route("/pair/<dataset_slug>/<pair_key>", methods=["GET", "POST"])
    def pair_detail(dataset_slug: str, pair_key: str):
        p = _get(dataset_slug, pair_key)
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            saved = save_review(p, data)
            return jsonify({"ok": True, "review": saved,
                            "chips": _status_chips(saved, _remap_pending(p, saved)),
                            "remap_pending": _remap_pending(p, saved)})
        review = load_review(p)
        # pre-compute prev/next in the full sorted list so detail navigation
        # is consistent regardless of what the client filtered on
        order = sorted(pairings_cache.values(), key=lambda q: (q.dataset_slug, _natural_key(q.subject), _natural_key(q.pair)))
        idx = next((i for i, q in enumerate(order) if q.dataset_slug == p.dataset_slug and q.key == p.key), 0)
        prev_p = order[idx - 1] if idx > 0 else None
        next_p = order[idx + 1] if idx < len(order) - 1 else None
        # First downstream pair the user has not yet marked ``checked`` or
        # ``do_not_register``. Wraps around to the head of the list so a
        # reviewer late in the sorted order still lands on an unreviewed
        # pair (unless everything is already checked/do-not-register, in
        # which case the link is hidden).
        next_unchecked_p = None
        n = len(order)
        for off in range(1, n):
            cand = order[(idx + off) % n]
            rv = load_review(cand)
            if not rv.get("checked") and not rv.get("do_not_register"):
                next_unchecked_p = cand
                break
        has_mr_snap = _find_spineps_snap(p, "mr") is not None
        has_ct_snap = _find_spineps_snap(p, "ct") is not None
        return render_template(
            "pair.html",
            pairing=p,
            review=review,
            vert_options=_vert_options(),
            override_keys=_OVERRIDE_KEYS,
            refine_choices=["null", "true", "false", "non_horn"],
            side_choices=list(_SIDE_CHOICES),
            prev_p=prev_p,
            next_p=next_p,
            next_unchecked_p=next_unchecked_p,
            chips=_status_chips(review, _remap_pending(p, review)),
            remap_pending=_remap_pending(p, review),
            has_mr_snap=has_mr_snap,
            has_ct_snap=has_ct_snap,
        )

    @app.route("/export/recompute.txt")
    def export_recompute():
        _refresh_cache()
        lines: list[str] = []
        for p in sorted(pairings_cache.values(), key=lambda q: (q.dataset_slug, _natural_key(q.subject), _natural_key(q.pair))):
            r = load_review(p)
            if r.get("recompute"):
                lines.append(f"{p.dataset_slug}\t{p.key}")
        body = "\n".join(lines) + ("\n" if lines else "")
        return body, 200, {"Content-Type": "text/plain; charset=utf-8"}

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", action="append", required=True,
                    help="BIDS dataset root (repeatable).")
    ap.add_argument("--host", default="127.0.0.1",
                    help="Bind address (default 127.0.0.1 — SSH-forward only).")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    roots = [Path(d).resolve() for d in args.dataset]
    for r in roots:
        if not (r / "registrated" / "snap" / "side").is_dir():
            print(f"[warn] no registrated/snap/side under {r}")
    app = create_app(roots)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
