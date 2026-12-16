"""Register stitched T2w (Dixon in-phase) onto a CT using TPTBox Polyrigid.

Only POIs inside the rigid vertebra sub-regions (Vertebra_Corpus,
Spinosus_Process, Arcus_Vertebrae) drive the fit. Landmarks outside the bone
are disabled (the paper's eq. 23 ``B`` term is ``0``).

Public entry points:
    stitch_t2w_station_set(stations, out_dir) -> (image, vert, subreg)
    register_t2w_to_ct(ct, ct_vert, ct_subreg, t2w, t2w_vert, t2w_subreg)
    register_stitched_t2w_to_ct(dataset_root, subject) -> RegistrationResult
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from TPTBox import NII, POI, Location, Print_Logger, Vertebra_Instance, calc_poi_from_subreg_vert, to_nii

log = Print_Logger()
from TPTBox.registration._deepali.polyrigid_reg import Polyrigid_Registration
from TPTBox.spine.snapshot2D.snapshot_templates import mri_snapshot
from TPTBox.spine.spinestats.poi_fun.endplates import endplate_to_super_infer_endplate
from TPTBox.stitching import stitching

# Subregion ids that spineps uses for a vertebra body (collectively = "full corpus")
_CORPUS_BORDER = Location.Vertebra_Corpus_border.value          # 49
_ENDPLATE_SUP = Location.Vertebral_Body_Endplate_Superior.value  # 52
_ENDPLATE_INF = Location.Vertebral_Body_Endplate_Inferior.value  # 53
_ENDPLATE_GENERIC = Location.Endplate.value                      # 62
_CORPUS = Location.Vertebra_Corpus.value                         # 50
_DISC = Location.Vertebra_Disc.value                             # 100
# Sacrum-specific sub-regions in SPINEPS' CT output. MR has only a single
# "sacrum" label (26) so these are CT-only and need their own remap.
_SACRUM_ALA_L = 70   # Location.Sacrum_Sacral_Ala_Left
_SACRUM_ALA_R = 71   # Location.Sacrum_Sacral_Ala_Right
_SACRUM_POST = 72    # Location.Sacrum_Posterior_Sacral_Elements ("backplate")
_SACRUM_BODY = 73    # Location.Sacrum_Body
_SACRUM_ENDPL = 74   # Location.Sacrum_Endplate
_SACRUM_VID = 26     # Vertebra_Instance.S1 — the only MR sacrum label
_SACRUM_LABEL_MR = 26  # MR puts the whole sacrum under subreg id 26


RIGID_SUBREGS: tuple[Location, ...] = (
    Location.Vertebra_Corpus,               # 50 - body centroid
    Location.Spinosus_Process,              # 42 - posterior spinous tip
    Location.Arcus_Vertebrae,               # 41 - posterior arch
    Location.Costal_Process_Left,           # 43 - transverse process left
    Location.Costal_Process_Right,          # 44 - transverse process right
    Location.Superior_Articular_Left,       # 45 - sup facet left
    Location.Superior_Articular_Right,      # 46 - sup facet right
    Location.Inferior_Articular_Left,       # 47 - inf facet left
    Location.Inferior_Articular_Right,      # 48 - inf facet right
)
_SUB_RE = re.compile(r"sub-([^_]+)_ses-([^_]+)_sequ-([^_]+)_(.+)\.nii\.gz")


def _ensure_3d_ct(ct_path: Path, out_dir: Path) -> Path:
    """Return a 3D CT path. NOVA occasionally ships a 4D raw CT such as
    ``(X, Y, 1, Z)`` — the SPINEPS masks for that same series land as 3D
    ``(X, Y, Z)``, so the extra singleton axis is spurious. TPTBox's NII
    wrapper lifts the 4D shape into a 5x5 affine which then explodes
    ``_resample_from_to`` with ``shapes (4,4) and (5,5) not aligned``.
    Squeeze any singleton axes beyond the first 3; if that still leaves
    >3 dims, pick ``[..., 0]`` on the extra axis as a last resort.
    Idempotent on already-3D inputs.
    """
    import nibabel as nib

    img = nib.load(str(ct_path))
    if img.ndim <= 3:
        return ct_path
    data = np.asanyarray(img.dataobj)
    # Drop singleton axes anywhere (e.g. shape (X, Y, 1, Z) -> (X, Y, Z)).
    # Only after exhausting those do we take ``[..., 0]`` on a non-singleton
    # trailing axis — reaching that branch means the volume really is 4D
    # content (time/channel) and we keep the first frame.
    while data.ndim > 3 and 1 in data.shape:
        axis = data.shape.index(1)
        data = np.squeeze(data, axis=axis)
    while data.ndim > 3:
        data = data[..., 0]
    new_img = nib.Nifti1Image(data, img.affine, img.header)
    new_img.header.set_data_shape(data.shape)
    new_img.set_data_dtype(img.get_data_dtype())
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ct_path.name.replace('.nii.gz', '')}_sq3d.nii.gz"
    if not out_path.is_file():
        nib.save(new_img, str(out_path))
    return out_path


@dataclass
class MRStation:
    inphase: Path
    vert_msk: Path
    subreg_msk: Path


def keep_largest_component_per_label(seg: NII) -> NII:
    """Keep only the largest 3-D connected component of each non-zero label.

    The ramp-blended stitching of two overlapping MR vertebra masks leaves
    small disconnected flecks in the overlap zone; this cleans them up.
    """
    return seg.filter_connected_components(labels=None, max_count_component=1, keep_label=True)


def prepare_spineps_for_registration(
    vert: NII,
    spine: NII,
    *,
    delete_labels: Sequence[int] | None = None,
) -> tuple[NII, NII]:
    """Turn a SPINEPS vert + spine pair into a CT-definition rigid mask pair.

    SPINEPS encodes the MR vertebra body as three sub-region labels (49
    ``Corpus_border``, 52 ``Endplate_Superior``, 53 ``Endplate_Inferior``)
    and marks the endplate voxels in the vertebra mask with ``base_id +
    200``; IVD voxels use ``base_id + 100``. CT-SPINEPS has neither marker
    (bodies are plain base ids). To keep the MR and CT vertebra bodies the
    same anatomical object for the registration we drop both markers here
    so the body is just the ``Corpus_border`` voxels — matching CT. We also
    merge 49 / 52 / 53 into 50 (Corpus) in the spine mask and extend that
    to the sacrum, where CT splits 70/71/72/73/74 and MR has one blanket
    26: the whole sacrum becomes Corpus in both modalities so their
    centroids line up.
    """
    vert = vert.copy()
    spine = spine.copy()

    if delete_labels:
        # Also clear +100 (IVD) and +200 (endplate) voxels of the deleted
        # labels — otherwise the +200 fold used to re-materialise the base
        # label; now it just saves us a step.
        v_arr0 = vert.get_seg_array()
        for lbl in delete_labels:
            lbl = int(lbl)
            for off in (0, 100, 200):
                v_arr0 = np.where(v_arr0 == lbl + off, 0, v_arr0)
        vert = vert.set_array(v_arr0, seg=True)

    s_arr = spine.get_seg_array()
    if (s_arr == _ENDPLATE_GENERIC).any():
        vert, spine = endplate_to_super_infer_endplate(vert, spine)
        s_arr = spine.get_seg_array()

    v_arr = vert.get_seg_array()
    v_arr = v_arr.copy()
    v_arr[(v_arr >= 100) & (v_arr < 300)] = 0
    vert = vert.set_array(v_arr, seg=True)

    # Spine: build a merged Corpus label.
    # For regular vertebrae: Corpus_border + Endplate_Sup + Endplate_Inf -> Corpus.
    # For the sacrum, CT and MR definitions differ at the sub-region level:
    #  - CT has Sacrum_Body / Ala_L / Ala_R / Posterior / Endplate (73/70/71/72/74);
    #  - MR only has one blanket subreg label (26) for the whole sacrum.
    # If we restrict the CT sacrum Corpus to just the body (73), the CT body
    # centroid sits anteriorly while the MR whole-sacrum centroid sits further
    # back - the 1-POI translation init then shifts the MR sacrum anteriorly
    # on the warp, and the overlay misses the CT sacrum in qc_mri_ct. To get a
    # same-anatomy comparison we merge the WHOLE CT sacrum (70/71/72/73/74)
    # into Corpus so both modalities contribute a full-sacrum centroid.
    v_arr_now = vert.get_seg_array()
    sacrum_mr = (v_arr_now == _SACRUM_VID) & (s_arr == _SACRUM_LABEL_MR)
    s_arr = s_arr.copy()
    merged = np.isin(s_arr, [_CORPUS_BORDER, _ENDPLATE_SUP, _ENDPLATE_INF])
    s_arr[merged] = _CORPUS
    sacrum_ct_body = (v_arr_now == _SACRUM_VID) & np.isin(
        s_arr, [_SACRUM_BODY, _SACRUM_ALA_L, _SACRUM_ALA_R, _SACRUM_POST, _SACRUM_ENDPL]
    )
    s_arr[sacrum_ct_body] = _CORPUS
    s_arr[sacrum_mr] = _CORPUS
    spine = spine.set_array(s_arr, seg=True)
    return vert, spine


def align_vertebra_labels(
    mr_vert: NII,
    ct_vert: NII,
    verbose: bool = True,
    *,
    force_remap: dict[int, int] | None = None,
) -> tuple[NII, dict[int, int]]:
    """Remap CT vertebra labels so the k-th vertebra above the sacrum in CT
    carries the same label as the k-th vertebra above the sacrum in MR.

    Catches the T13 / T11-shift class of SPINEPS mismatches. MR is treated as
    the source of truth because it sees more of the spine (so it has more
    anatomical context - ribs, cervical landmarks, lordosis) to resolve a
    transitional vertebra like T13.

    The walk starts at the sacrum (``Vertebra_Instance.S1 == 26``). If the
    sacrum is not shared, no remap is applied. Only the vertebra body labels
    (0 < label < 100) are remapped - IVDs and `+200` endplate markers are
    not supposed to appear in the CT vert mask at this point.

    Returns the remapped CT vert and a ``{old: new}`` dict (empty when no
    remap was needed).
    """
    from TPTBox import Vertebra_Instance
    order = Vertebra_Instance.order_dict()  # vertebra_id -> anatomical rank (small = cranial)
    def _anatomical_sort(ids):
        return sorted(ids, key=lambda v: order.get(v, 10_000))

    # Only known Vertebra_Instance IDs count; a stray SPINEPS label (e.g. 80
    # from a mis-segmented fleck) would otherwise pad ct_ids and shift the
    # sacrum-walk by one — observed on spinegan0088/0111 as every CT label
    # getting relabeled one step inferior (S1 -> L5, L5 -> L4, …).
    valid_vert_ids = set(order.keys())
    mr_ids = sorted({int(i) for i in mr_vert.unique() if 0 < int(i) < 100 and int(i) in valid_vert_ids})
    ct_ids = sorted({int(i) for i in ct_vert.unique() if 0 < int(i) < 100 and int(i) in valid_vert_ids})
    sacrum = int(Vertebra_Instance.S1.value)  # 26

    remap: dict[int, int] = {}
    # Auto sacrum-walk: only safe when both modalities see the same number of
    # presacral vertebrae and both include the sacrum. Otherwise skip it and
    # rely entirely on ``force_remap`` from a human review.
    if sacrum in mr_ids and sacrum in ct_ids and len(mr_ids) == len(ct_ids):
        mr_up = list(reversed(_anatomical_sort(mr_ids)))
        ct_up = list(reversed(_anatomical_sort(ct_ids)))
        for k in range(len(mr_up)):
            if mr_up[k] != ct_up[k]:
                remap[ct_up[k]] = mr_up[k]

    if force_remap:
        # Human review wins on conflict, so merge force_remap last.
        remap.update({int(k): int(v) for k, v in force_remap.items()})

    if not remap:
        return ct_vert, {}

    arr = ct_vert.get_seg_array().astype(np.int32)
    lut_cap = max(int(arr.max()), *remap.keys(), *remap.values()) + 1
    lut = np.arange(lut_cap, dtype=np.int32)
    for old, new in remap.items():
        lut[old] = new
    arr = lut[arr]
    if verbose:
        name = {int(v.value): v.name for v in Vertebra_Instance}
        pretty = {f"{o}={name.get(o, '?')}": f"{n}={name.get(n, '?')}" for o, n in remap.items()}
        log.on_log(f"[polyrigid] label remap on CT: {pretty}")
    return ct_vert.set_array(arr, seg=True), remap


def diagnose_label_mismatch(mr_vert: NII, ct_vert: NII) -> dict[str, list[int]]:
    """Compare MR vs CT vertebra label sets; report MR-only / CT-only / shared.

    SPINEPS labels anatomically (T11 == 18, T12 == 19, T13 == 28, L1 == 20,
    …) so a correct subject gives a clean intersection and the registration
    picks the shared set automatically. A T13 or L6 subject whose MR counts
    differently from CT shows up here as ``only-MR`` / ``only-CT`` labels
    that are *neighbouring* in anatomical order - a flag that you may need
    to remap one modality before registering.
    """
    from TPTBox import Vertebra_Instance
    mrs = {int(i) for i in mr_vert.unique() if 0 < int(i) < 100}
    cts = {int(i) for i in ct_vert.unique() if 0 < int(i) < 100}
    name = {int(v.value): v.name for v in Vertebra_Instance}
    order = Vertebra_Instance.order_dict()
    def srt(xs): return sorted(xs, key=lambda i: order.get(i, 10_000))
    return {
        "shared":  [f"{i}={name.get(i, '?')}" for i in srt(mrs & cts)],
        "mr_only": [f"{i}={name.get(i, '?')}" for i in srt(mrs - cts)],
        "ct_only": [f"{i}={name.get(i, '?')}" for i in srt(cts - mrs)],
    }


def keep_largest_component_per_vert_subreg(subreg_seg: NII, vert_seg: NII) -> NII:
    """Clean a subreg mask label-by-label, but gated by the vertebra id.

    Subreg ids (41 Arcus, 42 Spinosus, 50 Corpus, ...) repeat across every
    vertebra, so a plain ``keep_largest_component_per_label`` would erase all
    but one vertebra's instance of that subreg. We encode each (vert, subreg)
    pair as a unique combined label (``vert * 256 + subreg``) so TPTBox's
    native component filter can pick the largest piece per pair in one pass.
    """
    sub_arr = subreg_seg.get_seg_array().astype(np.int32)
    vert_arr = vert_seg.get_seg_array().astype(np.int32)
    combined = (vert_arr.astype(np.int64) * 256 + sub_arr.astype(np.int64)).astype(np.int32)
    combined[(vert_arr == 0) | (sub_arr == 0)] = 0
    tmp = subreg_seg.set_array(combined, seg=True)
    filtered = tmp.filter_connected_components(labels=None, max_count_component=1, keep_label=True).get_seg_array()
    out = (filtered % 256).astype(np.int32)
    out[filtered == 0] = 0
    return subreg_seg.set_array(out, seg=True).set_dtype("smallest_uint")


@dataclass
class RegistrationResult:
    reg: Polyrigid_Registration
    t2w_stitched: NII
    t2w_vert_stitched: NII
    t2w_subreg_stitched: NII
    ct: NII
    ct_vert: NII
    ct_subreg: NII
    warped_t2w: NII
    warped_t2w_vert: NII
    warped_t2w_subreg: NII
    ct_poi: POI
    warped_t2w_poi: POI
    ct_fov_on_ref: NII  # binary mask on the reg grid: 1 inside CT acquisition, 0 outside


def _ct_fov_mask_on_ref(ct_nii: NII, ref: NII) -> NII:
    """Binary mask of the CT's original acquisition FOV on the output ``ref`` grid.

    The MR usually extends further head/foot than the CT scan range. Without a
    FOV mask the warped MR fills the output grid everywhere the ref grid falls
    inside the stitched MR, including the slabs where CT was never acquired.
    Building a ones-mask on the CT grid and resampling it onto ``ref`` (constant
    fill = 0) gives the exact set of voxels where the CT has acquired data.
    """
    ones = ct_nii.set_array(np.ones(ct_nii.shape, dtype=np.uint8), seg=True)
    return ones.resample_from_to(ref, mode="constant", verbose=False)


def apply_ct_fov_mask(nii: NII, fov_on_ref: NII, fill: float | int = 0) -> NII:
    """Zero (or ``fill``) every voxel of ``nii`` that lies outside the CT FOV.

    ``nii`` must already sit on the same grid as ``fov_on_ref`` (both on the
    reg output grid). Used on the warped MR image, warped MR seg masks, and
    every warped Dixon part so they all stop at the CT's acquisition edge.
    """
    fov = fov_on_ref.get_seg_array() > 0
    arr = nii.get_array()
    if arr.shape != fov.shape:
        raise ValueError(f"FOV mask shape {fov.shape} != nii shape {arr.shape}")
    arr = np.where(fov, arr, fill)
    return nii.set_array(arr)


# --------------------------------------------------------------------------- review hooks
def _review_deletes(review: dict | None) -> tuple[list[int], list[int]]:
    """Split a review's ``label_delete`` rows by side -> (delete_mr, delete_ct)."""
    if not review:
        return [], []
    mr: list[int] = []
    ct: list[int] = []
    for row in review.get("label_delete") or []:
        try:
            lbl = int(row.get("label"))
        except (TypeError, ValueError, AttributeError):
            continue
        side = row.get("side") if isinstance(row, dict) else None
        (mr if side == "mr" else ct if side == "ct" else []).append(lbl)
    return mr, ct


def _review_remaps(review: dict | None) -> tuple[dict[int, int], dict[int, int]]:
    """Split a review's ``label_remap`` rows by side -> (remap_mr, remap_ct).

    Returns empty dicts when the review carries ``remap_applied_to_disk: True``
    - the review server has already rewritten the SPINEPS vert masks on disk,
    so re-applying the LUT here would double-apply and corrupt chain-style
    remaps (e.g. ``19->20`` + ``20->21`` becoming a transitive ``19->21``).
    """
    if not review:
        return {}, {}
    if review.get("remap_applied_to_disk"):
        return {}, {}
    mr: dict[int, int] = {}
    ct: dict[int, int] = {}
    for row in review.get("label_remap") or []:
        if not isinstance(row, dict):
            continue
        try:
            frm = int(row.get("from"))
            to = int(row.get("to"))
        except (TypeError, ValueError):
            continue
        (mr if row.get("side") == "mr" else ct).setdefault(frm, to)
    return mr, ct


def _review_overrides(
    review: dict | None,
) -> tuple[float | None, int | None, object | None, bool | None, bool | None, bool | None, str | None, bool | None]:
    """Pull optional review overrides.

    Order: ``iso_mm`` / ``crop_margin_vox`` / ``refine_independent`` / ``crop_ct_to_vert`` /
    ``trim_mr_s1`` / ``weight_sacrum_top`` / ``blend_mode`` (``"linear"`` or ``"log_euclidean"``) /
    ``filter_one_cc`` (reduce each vertebra to its largest connected component on the way into
    the Adam mask-overlap refinement only).
    """
    if not review:
        return None, None, None, None, None, None, None, None
    ov = review.get("overrides") or {}
    return (
        ov.get("iso_mm"),
        ov.get("crop_margin_vox"),
        ov.get("refine_independent"),
        ov.get("crop_ct_to_vert"),
        ov.get("trim_mr_s1"),
        ov.get("weight_sacrum_top"),
        ov.get("blend_mode"),
        ov.get("filter_one_cc"),
    )


_TRIM_MR_S1_MM = 15.0  # fixed keep_mm for the sacrum superior cap (both sides)
_TRIM_SACRUM_USE_DYNAMIC = False  # True = 50% of smaller sacrum height; False = use _TRIM_MR_S1_MM


def _sacrum_main_cluster_extent(vert: NII) -> tuple[int, int, int, int, float] | None:
    """Return (axis_I, sign, run_start, run_end_excl, step_mm) for label 26's
    largest contiguous slice-cluster along the inferior/superior axis.

    ``sign == 1`` means larger index on axis_I = more inferior (orient 'I');
    ``sign == -1`` means larger index = more superior (orient 'S').
    Returns None when the mask has no label 26 at all.

    Picking the LARGEST connected run is robust against stray SPINEPS voxels
    that sometimes appear far from the real sacrum (e.g. a thin cap at the
    top of the MR FOV from mislabeling); without this, the raw min/max
    would anchor the trim to the stray and strip the real sacrum.
    """
    arr = vert.get_seg_array()
    base = arr % 100
    mask26 = (base == 26)
    if not mask26.any():
        return None
    ori = tuple(vert.orientation)
    axis_I = next(i for i, c in enumerate(ori) if c in ("I", "S"))
    sign = 1 if ori[axis_I] == "I" else -1
    step_mm = float(vert.zoom[axis_I])
    per_slice = mask26.sum(axis=tuple(a for a in range(mask26.ndim) if a != axis_I))
    runs: list[tuple[int, int, int]] = []  # (start, end_exclusive, mass)
    i0 = None
    cum = 0
    for i, v in enumerate(per_slice > 0):
        if v:
            if i0 is None:
                i0 = i
                cum = 0
            cum += int(per_slice[i])
        elif i0 is not None:
            runs.append((i0, i, cum))
            i0 = None
    if i0 is not None:
        runs.append((i0, len(per_slice), cum))
    if not runs:
        return None
    runs.sort(key=lambda r: r[2], reverse=True)
    run_start, run_end_excl, _ = runs[0]
    return axis_I, sign, run_start, run_end_excl, step_mm


def sacrum_height_mm(vert: NII) -> float:
    """Height (SI extent in mm) of label 26's largest contiguous cluster.
    0.0 if no label 26."""
    ext = _sacrum_main_cluster_extent(vert)
    if ext is None:
        return 0.0
    _, _, start, end_excl, step_mm = ext
    return (end_excl - start) * step_mm


def build_sacrum_weight_nii(fixed_vert: NII, *, top_weight: float = 1.0, bottom_weight: float = 0.1) -> NII | None:
    """Build a per-voxel weight NII on the fixed (CT) grid for Polyrigid.

    Everywhere outside label 26: weight = ``top_weight`` (unchanged default).
    Inside label 26: linear gradient from ``top_weight`` at the superior
    endplate down to ``bottom_weight`` at the inferior end of the main
    cluster. Voxels of other labels are not touched.

    The intent is to tell the registration loss that sacrum voxels near the
    L5/S1 junction matter most and voxels deep in the sacral body matter
    least, without hard-dropping any mass (which would under-constrain the
    rigid's rotation).
    """
    ext = _sacrum_main_cluster_extent(fixed_vert)
    if ext is None:
        return None
    axis_I, sign, run_start, run_end_excl, _ = ext
    arr = fixed_vert.get_seg_array()
    base = arr % 100
    mask26 = (base == 26)
    w = np.full(arr.shape, float(top_weight), dtype=np.float32)
    if not mask26.any():
        return fixed_vert.set_array(w, seg=False)
    # Build a 1D gradient along axis_I across [run_start, run_end_excl).
    # Exponential decay (log-spaced) from top_weight at the superior edge to
    # bottom_weight at the inferior edge — top voxels dominate more aggressively
    # than a linear ramp.
    n = run_end_excl - run_start
    if n == 1:
        ramp = np.array([top_weight], dtype=np.float32)
    else:
        top_to_bottom = np.geomspace(float(top_weight), float(bottom_weight), n, dtype=np.float32)
        ramp = top_to_bottom if sign == 1 else top_to_bottom[::-1]
    # Expand to an N-D gradient broadcast across non-SI axes.
    shape = [1, 1, 1]
    shape[axis_I] = arr.shape[axis_I]
    grad_1d = np.full(arr.shape[axis_I], float(top_weight), dtype=np.float32)
    grad_1d[run_start:run_end_excl] = ramp
    grad_nd = grad_1d.reshape(shape)
    # Only the sacrum voxels get the gradient value; everyone else stays at top_weight.
    w = np.where(mask26, np.broadcast_to(grad_nd, arr.shape), w)
    return fixed_vert.set_array(w, seg=False)


def trim_sacrum_cap(vert: NII, *, keep_mm: float = _TRIM_MR_S1_MM, side: str = "", verbose: bool = False) -> NII:
    """Trim label 26 to the superior ``keep_mm`` along the inferior/superior axis.

    SPINEPS tags the whole sacrum with one label (26), but MR and CT see very
    different portions of it (MR cuts off above the lower pelvis, CT shows
    the full sacrum). A naive registration treats the two "26" blobs as
    corresponding structures and the mask-overlap loss stretches whichever
    side is smaller to try to cover more of the larger one, dragging L5
    downward or the sacrum upward.

    Applying the same superior-cap trim to BOTH sides reduces label 26 to a
    thin cap at the S1 superior endplate - the same anatomic landmark on
    MR and CT. POI centroids now land at the same anatomic level on both
    sides (so Horn-init is unaffected) and the overlap loss has little mass
    on either side (so Adam can't stretch). The rest of the spine is
    untouched.
    """
    extent = _sacrum_main_cluster_extent(vert)
    if extent is None:
        return vert.copy()
    axis_I, sign, run_start, run_end_excl, step_mm = extent
    keep_vox = max(1, int(round(keep_mm / step_mm)))

    if sign == 1:
        superior_edge = run_start
        keep_lo, keep_hi = superior_edge, superior_edge + keep_vox
    else:
        superior_edge = run_end_excl - 1
        keep_lo, keep_hi = superior_edge - keep_vox + 1, superior_edge + 1

    vert = vert.copy()
    arr = vert.get_seg_array()
    base = arr % 100
    mask26 = (base == 26)

    axis_range = np.arange(arr.shape[axis_I])
    in_keep_1d = (axis_range >= keep_lo) & (axis_range < keep_hi)
    shape_broadcast = [1, 1, 1]
    shape_broadcast[axis_I] = arr.shape[axis_I]
    in_keep = in_keep_1d.reshape(shape_broadcast)

    kill = mask26 & ~in_keep
    if kill.any():
        new = arr.copy()
        new[kill] = 0
        before = int(mask26.sum())
        after = int((mask26 & in_keep).sum())
        if verbose:
            tag = f"[{side}] " if side else ""
            orient_char = "I" if sign == 1 else "S"
            log.on_log(f"[polyrigid] trim_sacrum_cap {tag}kept {after}/{before} voxels of label 26 (top {keep_mm:.1f} mm = {keep_vox} vox along axis {axis_I} orient='{orient_char}')")
        return vert.set_array(new, seg=True)
    return vert


def _apply_label_remap(vert: NII, remap: dict[int, int]) -> NII:
    """Apply a ``{old_label: new_label}`` remap to a vertebra mask in place.

    Used for MR-side forced remaps; the CT-side path goes through
    :func:`align_vertebra_labels` which handles the auto-walk + merge.
    """
    if not remap:
        return vert
    arr = vert.get_seg_array().astype(np.int32)
    lut_cap = max(int(arr.max()), *remap.keys(), *remap.values()) + 1
    lut = np.arange(lut_cap, dtype=np.int32)
    for old, new in remap.items():
        lut[int(old)] = int(new)
    return vert.set_array(lut[arr], seg=True)


# --------------------------------------------------------------------------- stitching outputs
def _preserve_old(path: Path) -> None:
    """Rename ``path`` to ``<stem>.old.<ext>`` to preserve a pre-overwrite baseline.

    Only acts on the very first rename: if the ``.old`` sibling already exists,
    the current file is left untouched so successive runs cannot clobber the
    original baseline. Nothing happens when ``path`` does not exist yet.
    """
    if not path.exists():
        return
    stem, _, ext = path.name.partition(".")
    old_path = path.with_name(f"{stem}.old.{ext}" if ext else f"{stem}.old")
    if old_path.exists():
        return
    path.rename(old_path)


def _parse_station_fields(path: Path) -> dict[str, str] | None:
    """Pull sub/ses/sequ/acq/part/suffix out of a BIDS-ish station filename."""
    m = _SUB_RE.match(path.name)
    if m is None:
        return None
    sub, ses, sequ, rest = m.groups()
    acq = re.search(r"acq-([^_]+)", rest)
    part = re.search(r"part-([^_]+)", rest)
    stem = path.name[: -len(".nii.gz")] if path.name.endswith(".nii.gz") else path.stem
    suffix = stem.rsplit("_", 1)[-1]
    return {
        "sub": sub, "ses": ses, "sequ": sequ,
        "acq": acq.group(1) if acq else "",
        "part": part.group(1) if part else "",
        "suffix": suffix,
    }


def _stitched_sequ_tag(sources: Sequence[MRStation | Path]) -> str:
    """``stitched-<s1>-<s2>-...`` sorted and de-duplicated across sources.

    Accepts a sequence of :class:`MRStation` (uses the in-phase path) or
    plain :class:`Path` objects, so Dixon-part saves can share the tag.
    """
    sequs: list[str] = []
    for src in sources:
        p = src.inphase if isinstance(src, MRStation) else src
        info = _parse_station_fields(p)
        if info:
            sequs.append(info["sequ"])
    uniq = sorted(set(sequs), key=lambda s: (len(s), s))
    return "stitched-" + "-".join(uniq)


def _replace_sequ(name: str, new_sequ: str) -> str:
    return re.sub(r"sequ-[^_]+", f"sequ-{new_sequ}", name, count=1)


def _rebase_under_root(ref: Path, dataset_root: Path, new_tree: str, new_name: str) -> Path:
    """Move ``ref`` from ``dataset_root/<old_tree>/...`` to ``dataset_root/<new_tree>/...``,
    renaming the basename to ``new_name`` while keeping the subject/ses/mod folders."""
    rel = ref.relative_to(dataset_root)
    parts = list(rel.parts)
    parts[0] = new_tree
    parts[-1] = new_name
    return dataset_root / Path(*parts)


def save_stitched_outputs(
    dataset_root: Path,
    stations: Sequence[MRStation],
    img: NII|Path,
    vert: NII|Path,
    sub: NII|Path,
    *,
    snap_vert: NII|Path|None = None,
    snap_sub: NII|Path|None = None,
    verbose: bool = True,
) -> dict[str, Path]:
    """Write the stitched image/segs/POI/snapshot into a BIDS-like layout.

    Layout (mirrors the per-station layout of ``rawdata/`` and SPINEPS' derivs):

    * image -> ``<dataset>/rawdata-stitched/<subj>/[ses-x/]T2w/sub-..._sequ-stitched-<s1>-<s2>_...``
    * vert mask -> ``<dataset>/derivative-spineps/<subj>/[ses-x/]T2w/..._seg-vert_msk.nii.gz``
    * spine mask -> ``...``/..._seg-spine_msk.nii.gz``
    * POI JSON -> ``..._seg-spine_ctd.json`` (``calc_poi_from_subreg_vert`` over RIGID_SUBREGS)
    * snapshot -> ``..._seg-spine_snp.png`` (SPINEPS-style ``mri_snapshot``, corpus POI only)

    Each save first preserves any existing file via :func:`_preserve_old`.
    """
    if not stations:
        return {}
    sequ_tag = _stitched_sequ_tag(stations)
    ref_img = stations[0].inphase
    ref_vert = stations[0].vert_msk
    ref_sub = stations[0].subreg_msk

    img_path = _rebase_under_root(ref_img, dataset_root, "rawdata-stitched", _replace_sequ(ref_img.name, sequ_tag))
    vert_path = _rebase_under_root(ref_vert, dataset_root, "derivative-spineps", _replace_sequ(ref_vert.name, sequ_tag))
    sub_path = _rebase_under_root(ref_sub, dataset_root, "derivative-spineps", _replace_sequ(ref_sub.name, sequ_tag))

    for p in (img_path, vert_path, sub_path):
        p.parent.mkdir(parents=True, exist_ok=True)
        _preserve_old(p)
    if not img_path.exists():
        to_nii(img).save(img_path, verbose=verbose)
    if not vert_path.exists():
        to_nii(vert).save(vert_path, verbose=verbose)
    if not sub_path.exists():
        to_nii(sub).save(sub_path, verbose=verbose)

    # POI next to the spine seg, and a SPINEPS-style snapshot (two frames of
    # vert overlay + one frame of subreg overlay, corpus POIs only).
    poi_path = sub_path.with_name(sub_path.name.replace("_seg-spine_msk.nii.gz", "_seg-spine_ctd.json"))
    if not poi_path.exists():
        #_preserve_old(poi_path)
        poi = calc_poi_from_subreg_vert(vert, sub, subreg_id=list(RIGID_SUBREGS),buffer_file=poi_path)
        poi.save(poi_path, verbose=verbose)

    # Preview snapshot: when the caller has a remapped vert/sub (i.e. a
    # review's label_remap was applied), render the snap from those so the
    # reviewer can visually verify their remap. The on-disk vert/sub files
    # above stay pristine — the snap is the only thing that follows the
    # review. Regenerate unconditionally in that case; otherwise keep the
    # "cache" behavior (don't rewrite if the PNG already exists).
    snp_path = sub_path.with_name(sub_path.name.replace("_seg-spine_msk.nii.gz", "_seg-spine_snp.png"))
    snap_vert_eff = snap_vert if snap_vert is not None else vert
    snap_sub_eff = snap_sub if snap_sub is not None else sub
    want_rewrite = snap_vert is not None or snap_sub is not None
    if want_rewrite or not snp_path.exists():
        if want_rewrite:
            # Use a private POI (not the pristine one next to the mask) so
            # the overlay labels match the remapped vert.
            preview_poi = calc_poi_from_subreg_vert(
                snap_vert_eff, snap_sub_eff, subreg_id=list(RIGID_SUBREGS),
            )
        else:
            preview_poi = POI.load(poi_path)
        corpus_poi = preview_poi.extract_subregion(Location.Vertebra_Corpus)
        mri_snapshot(img, snap_vert_eff, corpus_poi, subreg_msk=snap_sub_eff, out_path=snp_path, mode="MRI")

    return {"img": img_path, "vert": vert_path, "spine": sub_path, "poi": poi_path, "snp": snp_path}


def save_stitched_part_image(
    dataset_root: Path,
    part_sources: Sequence[Path],
    stitched_img: NII,
    *,
    verbose: bool = True,
) -> Path | None:
    """Save a stitched Dixon part (water/fat/out-phase/...) into ``rawdata-stitched/``.

    The filename is derived from the first ``part_sources`` entry; the sequ
    token is replaced with the stitched-tag computed from the sources' own
    sequs, so each part's save shares the exact sequ tag as the in-phase save
    (same set of station sequs).
    """
    if not part_sources:
        return None
    sequ_tag = _stitched_sequ_tag(list(part_sources))
    ref = part_sources[0]
    out = _rebase_under_root(ref, dataset_root, "rawdata-stitched", _replace_sequ(ref.name, sequ_tag))
    out.parent.mkdir(parents=True, exist_ok=True)
    _preserve_old(out)
    stitched_img.save(out, verbose=verbose)
    return out


# --------------------------------------------------------------------------- stitching
def stitch_t2w_station_set(
    stations: Sequence[MRStation],
    out_dir: Path,
    tag: str = "stitched",
    verbose: bool = True,
    overried=False,
) -> tuple[NII, NII, NII]|tuple[Path,Path,Path]:
    """Stitch Dixon in-phase + vert + subreg of one or more MR stations.

    With a single station this just reads/copies, so the caller can treat
    1-station and N-station subjects uniformly.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    img_paths = [s.inphase for s in stations]
    vert_paths = [s.vert_msk for s in stations]
    sub_paths = [s.subreg_msk for s in stations]

    out_img = out_dir / f"t2w_inphase_{tag}.nii.gz"
    out_vert = out_dir / f"t2w_vert_{tag}.nii.gz"
    out_sub = out_dir / f"t2w_subreg_{tag}.nii.gz"
    if not overried and out_img.exists() and out_vert.exists() and out_sub.exists():
        return out_img,out_vert,out_sub #make to_nii callse where this is an issue
        
    if len(stations) == 1:
        img = to_nii(img_paths[0], seg=False)
        vert = to_nii(vert_paths[0], seg=True)
        sub = to_nii(sub_paths[0], seg=True)
        img.save(out_img, verbose=verbose)
        vert.save(out_vert, verbose=verbose)
        sub.save(out_sub, verbose=verbose)
        return img, vert, sub

    img, _ = stitching(img_paths, out_img, is_seg=False, min_value=0.0,
                       bias_field=False, verbose=verbose, dtype="auto")
    vert, _ = stitching(vert_paths, out_vert, is_seg=True, verbose=verbose)
    sub, _ = stitching(sub_paths, out_sub, is_seg=True, verbose=verbose)
    # TPTBox.stitching() returns NII with seg=False even when is_seg=True;
    # force seg=True so filter_connected_components below passes its assert.
    vert.seg = True
    sub.seg = True
    # Ramp-blended stitching leaves speckle at the inter-station overlap.
    # Clean both label maps — tiny flecks shift the subreg centroid POIs
    # used to initialise the per-vertebra Horn fit.
    vert = keep_largest_component_per_label(vert)
    sub = keep_largest_component_per_vert_subreg(sub, vert)
    vert.save(out_vert, verbose=verbose)
    sub.save(out_sub, verbose=verbose)
    return img, vert, sub


# --------------------------------------------------------------------------- registration
def register_t2w_to_ct(
    ct: NII | Path,
    ct_vert: NII | Path,
    ct_subreg: NII | Path,
    t2w: NII | Path,
    t2w_vert: NII | Path,
    t2w_subreg: NII | Path,
    *,
    ddevice: str = "cpu",
    gpu: int | None = None,
    reference: NII | Path | None = None,
    crop_margin_vox: int | None = 20,
    refine_independent: bool | None | str | Sequence[int] = "non_horn",
    force_refine: Sequence[int] | None = None,
    crop_ct_to_vert: bool = False,
    trim_sacrum: bool = False,
    weight_sacrum_top: bool = False,
    blend_mode: str = "linear",
    filter_one_cc: bool = True,
    fixed_poi: POI | None = None,
    moving_poi: POI | None = None,
    verbose: bool = True,
) -> RegistrationResult:
    """Fit a Polyrigid field (fixed=CT, moving=T2w) from POIs inside the bone.

    The POI rigid init only uses points inside the bone (Vertebra_Corpus,
    Spinosus_Process, Arcus_Vertebrae). It is followed by an independent
    per-vertebra mask-overlap refinement (``refine_independent=True``) that
    cancels systematic MR vs CT subregion-centroid biases - without this the
    thoracic region of multi-station T2w is shifted ~5 mm anteriorly.

    ``reference`` lets the caller force an output grid (e.g. a down-sampled
    CT grid for speed); otherwise the fixed CT grid is used (cropped to the
    vertebrae bounding box + ``crop_margin_vox``).
    """
    ct_nii = to_nii(ct, seg=False)
    ct_v = to_nii(ct_vert, seg=True)
    ct_s = to_nii(ct_subreg, seg=True)
    mv_nii = to_nii(t2w, seg=False)
    mv_v = to_nii(t2w_vert, seg=True)
    mv_s = to_nii(t2w_subreg, seg=True)

    # Review-driven: pre-crop the CT (image + its masks) to the CT vertebrae
    # bbox. Default ``crop_margin_vox=20`` on the output grid already trims
    # non-spine CT anatomy, but when the raw CT acquisition extends far
    # beyond the spine (whole-torso / whole-body), computing the polyrigid
    # field on the full CT wastes memory and time on empty slabs. The crop
    # is derived from the CT vert mask alone (``dist=crop_margin_vox or 20``
    # voxel margin), so the registration behaviour is unchanged aside from
    # a smaller input grid.
    if crop_ct_to_vert:
        margin = int(crop_margin_vox) if crop_margin_vox is not None else 20
        ex = ct_v.compute_crop(dist=margin)
        ct_nii = ct_nii.apply_crop(ex)
        ct_v = ct_v.apply_crop(ex)
        ct_s = ct_s.apply_crop(ex)
        if verbose:
            log.on_log(f"[polyrigid] crop_ct_to_vert: cropped CT to {ct_nii.shape} (margin={margin} vox)")

    # Sacrum cap for REGISTRATION ONLY. Keep pristine mv_v / ct_v for the
    # output transforms so the saved vert masks (and the snapshot) show the
    # full segmentation. keep_mm is picked dynamically: 50% of the shorter
    # sacrum's SI height (MR almost always is the limiting one). This matches
    # the two caps to a similar anatomic span on both sides, keeping POI
    # centroids aligned without stripping so much mass that the sacrum
    # disappears from the loss.
    mv_v_reg = mv_v
    ct_v_reg = ct_v
    if trim_sacrum:
        if _TRIM_SACRUM_USE_DYNAMIC:
            mr_h = sacrum_height_mm(mv_v)
            ct_h = sacrum_height_mm(ct_v)
            keep_mm = 0.5 * min(mr_h, ct_h) if (mr_h > 0 and ct_h > 0) else _TRIM_MR_S1_MM
            if verbose:
                log.on_log(f"[polyrigid] trim_sacrum (dynamic): mr_h={mr_h:.1f}mm, ct_h={ct_h:.1f}mm, keep_mm={keep_mm:.1f}mm")
        else:
            keep_mm = _TRIM_MR_S1_MM
            if verbose:
                log.on_log(f"[polyrigid] trim_sacrum (fixed): keep_mm={keep_mm:.1f}mm")
        mv_v_reg = trim_sacrum_cap(mv_v, keep_mm=keep_mm, side="mr", verbose=verbose)
        ct_v_reg = trim_sacrum_cap(ct_v, keep_mm=keep_mm, side="ct", verbose=verbose)

    # Per-voxel weight on the CT grid: sacrum voxels get a linear top=1.0 → bottom=0.1
    # gradient; everything else stays at 1.0. See ``build_sacrum_weight_nii``.
    fixed_voxel_weight = None
    if weight_sacrum_top:
        fixed_voxel_weight = build_sacrum_weight_nii(ct_v_reg)
        if verbose and fixed_voxel_weight is not None:
            log.on_log("[polyrigid] weight_sacrum_top: exponential top=1.0 → bottom=0.1 over label 26")
    
    reg = Polyrigid_Registration(
        fixed_vert=ct_v_reg,
        fixed_subreg=ct_s,
        moving_vert=mv_v_reg,
        moving_subreg=mv_s,
        fixed_voxel_weight=fixed_voxel_weight,
        # "auto" uses shared bone POIs when 3+ are available (Horn fit) and
        # falls back to translation-only / mask-centroid init otherwise, so
        # vertebrae with a single shared POI - like the sacrum, where MR has
        # only one subreg label - still take part in the optimisation.
        init="auto",
        landmarks=False,            # no POIs outside the bone
        rigid_subregs=RIGID_SUBREGS,
        refine_independent=refine_independent,
        force_refine=force_refine,
        joint_refine=False,
        reference=reference,
        crop_margin_vox=crop_margin_vox,
        ddevice=ddevice,
        gpu=gpu,
        blend_mode=blend_mode,
        filter_one_cc=filter_one_cc,
        fixed_poi=fixed_poi,
        moving_poi=moving_poi,
        verbose=verbose,
    )

    warped_t2w = reg.transform_nii(mv_nii)
    warped_vert = reg.transform_nii(mv_v)
    warped_sub = reg.transform_nii(mv_s)

    ct_on_ref = ct_nii.resample_from_to(reg.ref, mode="constant", verbose=False)
    ctv_on_ref = ct_v.resample_from_to(reg.ref, mode="constant", verbose=False)
    cts_on_ref = ct_s.resample_from_to(reg.ref, mode="constant", verbose=False)

    # Trim the warped MR to the CT acquisition FOV: the MR scan range is
    # routinely taller than the CT, so without this the output shows MR
    # anatomy in slabs where the CT has only air (-1024). We mask the warp
    # BEFORE computing the warped POIs so a vertebra whose MR centroid lands
    # outside the CT acquisition does not emit a stray POI.
    ct_fov_on_ref = _ct_fov_mask_on_ref(ct_nii, reg.ref)
    warped_t2w = apply_ct_fov_mask(warped_t2w, ct_fov_on_ref, fill=0)
    warped_vert = apply_ct_fov_mask(warped_vert, ct_fov_on_ref, fill=0)
    warped_sub = apply_ct_fov_mask(warped_sub, ct_fov_on_ref, fill=0)

    # POIs on the fixed grid: recomputed from the (resampled) CT masks and
    # from the warped MR masks. ct_mri_snapshot uses them to label vertebrae
    # and to centre the sagittal/coronal cuts on actual anatomy.
    ct_poi = calc_poi_from_subreg_vert(ctv_on_ref, cts_on_ref, subreg_id=list(RIGID_SUBREGS))
    warped_poi = calc_poi_from_subreg_vert(warped_vert, warped_sub, subreg_id=list(RIGID_SUBREGS))
        
    return RegistrationResult(
        reg=reg,
        t2w_stitched=mv_nii,
        t2w_vert_stitched=mv_v,
        t2w_subreg_stitched=mv_s,
        ct=ct_on_ref,
        ct_vert=ctv_on_ref,
        ct_subreg=cts_on_ref,
        warped_t2w=warped_t2w,
        warped_t2w_vert=warped_vert,
        warped_t2w_subreg=warped_sub,
        ct_poi=ct_poi,
        warped_t2w_poi=warped_poi,
        ct_fov_on_ref=ct_fov_on_ref,
    )


# --------------------------------------------------------------------------- BIDS helper
# SPINEPS writes the body sub-region mask as ``seg-spine_msk`` (contains Corpus,
# endplate, disc, spinal cord, …) and the vertebra instance mask as
# ``seg-vert_msk``. The original pre-SPINEPS derivatives wrote the sub-region mask
# as ``seg-subreg_msk``. We fall back to the old name when needed.
def _subject_tree(dataset_root: Path, subject: str, base: str) -> Path:
    """Spinegan uses bare ``<base>/<subject>``; NOVA uses ``<base>/sub-<subject>``."""
    raw_bare = dataset_root / "rawdata" / subject
    folder = subject if raw_bare.is_dir() else f"sub-{subject}"
    return dataset_root / base / folder


def _find_seg(deriv_root: Path, prefix: str, kind: str) -> Path | None:
    """Rglob a ``_seg-<kind>_msk.nii.gz`` whose filename starts with ``prefix``.

    ``kind`` is ``vert``, ``spine``, or ``subreg``. Works regardless of whether
    the file sits directly under the deriv root (Spinegan) or inside a ses
    subfolder (NOVA), and tolerates key-order variations between SPINEPS
    versions (``_part-inphase_mod-dixon_`` vs ``_mod-dixon_part-inphase_``).
    """
    for p in deriv_root.rglob(f"{prefix}*_seg-{kind}_msk.nii.gz"):
        return p
    return None


def _mr_seg_paths(deriv: Path, sub: str, ses: str, sequ: str) -> tuple[Path | None, Path | None]:
    """Return (vert, spine|subreg) sibling masks for the same acquisition.

    When a sequ has multiple acquisitions (e.g. NOVA's ``acq-iso`` and
    ``acq-sag`` both under ``sequ-204``), independent rglobs for ``vert``
    and ``spine`` could pick different acqs — their masks would then have
    different shapes and ``prepare_spineps_for_registration`` crashes on
    ``vert_arr[spine_mask]``. Derive the spine/subreg path from the vert
    filename so the two are guaranteed to be siblings on one acquisition.
    """
    prefix = f"sub-{sub}_ses-{ses}_sequ-{sequ}_"
    vert = _find_seg(deriv, prefix, "vert")
    if vert is None:
        return None, None
    spine_name = vert.name.replace("_seg-vert_msk.nii.gz", "_seg-spine_msk.nii.gz")
    subreg_name = vert.name.replace("_seg-vert_msk.nii.gz", "_seg-subreg_msk.nii.gz")
    spine = vert.with_name(spine_name) if (vert.with_name(spine_name)).is_file() else None
    if spine is None:
        subreg = vert.with_name(subreg_name)
        spine = subreg if subreg.is_file() else None
    return vert, spine


_ct_seg_paths = _mr_seg_paths


def _is_inphase(p: Path) -> bool:
    return "_part-inphase_" in p.name and p.name.endswith(("_T2w.nii.gz", "_dixon.nii.gz"))


def _discover_stations(dataset_root: Path, subject: str, ses_mr: str | None, derivative_name: str) -> list[MRStation]:
    t2w_root = _subject_tree(dataset_root, subject, "rawdata")
    deriv_root = _subject_tree(dataset_root, subject, derivative_name)
    # Prefer Dixon in-phase (Spinegan + NOVA Dixon acquisitions); fall back to
    # plain _T2w with no _part- key when a subject has no in-phase at all.
    inphase = sorted(p for p in t2w_root.rglob("sub-*_part-inphase_*.nii.gz") if _is_inphase(p))
    if not inphase:
        plain = [p for p in t2w_root.rglob("sub-*_T2w.nii.gz") if "_part-" not in p.name]
        sag = [p for p in plain if "_acq-sag_" in p.name]
        inphase = sorted(sag) if sag else sorted(plain)
    stations: list[MRStation] = []
    for mr in inphase:
        m = _SUB_RE.match(mr.name)
        if m is None:
            continue
        sub, ses, sequ, _ = m.groups()
        if ses_mr is not None and ses != ses_mr:
            continue
        vert, subreg = _mr_seg_paths(deriv_root, sub, ses, sequ)
        if vert is not None and subreg is not None:
            stations.append(MRStation(inphase=mr, vert_msk=vert, subreg_msk=subreg))
    return stations


def _pick_ct(
    dataset_root: Path,
    subject: str,
    ses_ct: str | None,
    ct_sequ: str | None,
    want: set[int],
    derivative_name: str,
) -> tuple[Path, Path, Path, str]:
    ct_root = _subject_tree(dataset_root, subject, "rawdata")
    deriv_root = _subject_tree(dataset_root, subject, derivative_name)
    best: tuple[int, Path, Path, Path, str] | None = None
    for ct in sorted(ct_root.rglob("sub-*_ct.nii.gz")):
        m = _SUB_RE.match(ct.name)
        if m is None:
            continue
        sub, ses, sequ, _ = m.groups()
        if ses_ct is not None and ses != ses_ct:
            continue
        if ct_sequ is not None and sequ != ct_sequ:
            continue
        vert, subreg = _ct_seg_paths(deriv_root, sub, ses, sequ)
        if vert is None or subreg is None:
            continue
        ct_verts = {int(i) for i in to_nii(vert, seg=True).unique() if 0 < i < 100}
        overlap = len(ct_verts & want)
        if best is None or overlap > best[0]:
            best = (overlap, ct, vert, subreg, sequ)
    if best is None:
        raise FileNotFoundError(f"no CT with segmentation under {ct_root} (derivative {derivative_name})")
    _, ct, vert, subreg, sequ = best
    return ct, vert, subreg, sequ


def stitch_t2w_for_subject(
    dataset_root: str | Path,
    subject: str,
    *,
    ses_mr: str | None = None,
    derivative_name: str = "derivative-spineps",
    delete_mr: list[int] | None = None,
    remap_mr: dict[int, int] | None = None,
    out_dir: str | Path | None = None,
    restrict_to_inphase: Path | None = None,
    verbose: bool = True,
) -> tuple[NII, NII, NII, Path]:
    """Prep + double-stitch T2w stations once per subject.

    Returns ``(t2w_img, t2w_vert, t2w_sub, out_dir)`` so the caller can pass
    the first three into every pair's :func:`register_stitched_t2w_to_ct` as
    ``stitched=…`` — avoiding N repeats of the same per-station prep + both
    stitches + ``save_stitched_outputs`` for a subject with N CTs.
    """
    dataset_root = Path(dataset_root)
    if out_dir is None:
        out_dir = dataset_root / "_polyrigid" / subject
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stations = _discover_stations(dataset_root, subject, ses_mr, derivative_name)
    if not stations:
        raise FileNotFoundError(
            f"no MR stations with segmentation under {dataset_root}/{derivative_name}/{subject}/T2w"
        )
    # "Do not stitch MR" mode: the caller names a single MR station (its raw
    # in-phase path) and we filter ``stations`` down to just that one. The
    # rest of this function runs unchanged — stitching one station is a
    # no-op fast path — so the output tuple is the prepped single station,
    # not a stitched mosaic.
    if restrict_to_inphase is not None:
        restrict = Path(restrict_to_inphase).resolve()
        stations = [st for st in stations if Path(st.inphase).resolve() == restrict]
        if not stations:
            raise FileNotFoundError(
                f"restrict_to_inphase={restrict_to_inphase!r} not among MR stations for {subject}"
            )
    if verbose:
        tag = "1 station (no-stitch)" if restrict_to_inphase is not None else f"{len(stations)} MR station(s)"
        log.on_log(f"[polyrigid] {subject}: stitching {tag} ({derivative_name})")

    prepared: list[MRStation] = []
    for idx, st in enumerate(stations):
        #TODO remove this code if the files are never used
        v_path = out_dir / f"t2w_station{idx}_vert_prepped.nii.gz"
        s_path = out_dir / f"t2w_station{idx}_subreg_prepped.nii.gz"

        prepared.append(MRStation(inphase=st.inphase, vert_msk=v_path, subreg_msk=s_path))
        # Cache hit check — skip prep only when the cache is known to be
        # valid for this station. ``t2w_station{idx}`` is keyed by position,
        # so a prior full-subject run (3 stations) leaves station0 content
        # that will be MISMATCHED if ``restrict_to_inphase`` now picks a
        # different physical station as "station 0". Always re-prep in
        # restrict mode (also when a remap is active).
        if v_path.exists() and s_path.exists() and not remap_mr and not delete_mr and restrict_to_inphase is None:
            continue
        v = to_nii(st.vert_msk, seg=True)
        s = to_nii(st.subreg_msk, seg=True)
        v, s = prepare_spineps_for_registration(v, s, delete_labels=delete_mr)
        if remap_mr:
            # TODO look if remap_mr is only active once
            v = _apply_label_remap(v, remap_mr)
        v.save(v_path, verbose=False)
        s.save(s_path, verbose=False)
    
    # In restrict mode the SAME output filename (``t2w_inphase_stitched.nii.gz``)
    # gets re-used for each MR station iteration, so we must force a rewrite —
    # otherwise ``stitch_t2w_station_set`` short-circuits on file existence
    # and every restricted pair ends up with the FIRST station's stitched
    # content.
    force_restitch = restrict_to_inphase is not None or bool(remap_mr) or bool(delete_mr)
    t2w_img, t2w_vert, t2w_sub = stitch_t2w_station_set(
        prepared, out_dir=out_dir, tag="stitched", verbose=verbose, overried=force_restitch,
    )

    # Skip the pristine stitch + the rawdata-stitched/ snapshot when the
    # caller restricted us to one station: a "stitched" file built from a
    # single station would overwrite any true subject-level stitched one
    # written on a previous full-subject pass and confuse downstream reruns.
    if restrict_to_inphase is None:
        _, pristine_vert, pristine_sub = stitch_t2w_station_set(
            stations, out_dir=out_dir, tag="stitched_pristine", verbose=False
        )
        # When a review remap was applied, render the stitched SPINEPS
        # preview snap against the REMAPPED vert so the reviewer sees what
        # their remap produced. Keep the PRISTINE subreg for the overlay —
        # ``prepare_spineps_for_registration`` collapses most SPINEPS
        # subregion labels (so the in-registration stitched sub only has
        # RIGID_SUBREGS), which would blank out the subregion colors in
        # the snapshot. The remap targets vertebra ids, not subregions,
        # so using pristine sub keeps the overlay intact.
        snap_vert = t2w_vert if remap_mr else None
        snap_sub = pristine_sub if remap_mr else None
        save_stitched_outputs(
            dataset_root, stations, t2w_img, pristine_vert, pristine_sub,
            snap_vert=snap_vert, snap_sub=snap_sub, verbose=verbose,
        )

    return t2w_img, t2w_vert, t2w_sub, out_dir


def register_stitched_t2w_to_ct(
    dataset_root: str | Path,
    subject: str,
    *,
    ses_mr: str | None = None,
    ses_ct: str | None = None,
    ct_sequ: str | None = None,
    out_dir: str | Path | None = None,
    iso_mm: float | None = None,
    ddevice: str = "cpu",
    gpu: int | None = None,
    derivative_name: str = "derivative-spineps",
    review: dict | None = None,
    stitched: tuple | None = None,
    restrict_mr_to: Path | None = None,
    verbose: bool = True,
) -> RegistrationResult:
    """End-to-end: stitch T2w stations of one subject, register onto its CT.

    Reads SPINEPS-style ``seg-vert`` + ``seg-spine`` masks from
    ``<dataset_root>/<derivative_name>/<subject>/{CT,T2w}/`` and runs them
    through :func:`prepare_spineps_for_registration` so that both modalities
    share the CT-style corpus definition (the endplate sits on the bone, not
    on the disc). IVD voxels are stripped from the vertebra mask.

    Args:
        dataset_root: BIDS dataset root (with ``rawdata/<subject>`` and the
            SPINEPS derivatives directory alongside it).
        subject: e.g. ``spinegan0002``.
        ses_mr / ses_ct: restrict to a session (default: any).
        ct_sequ: pick a specific CT sequ id (default: the one with the most
            overlapping vertebrae with the stitched MR).
        out_dir: where to write stitched / warped NIfTIs. Default:
            ``<dataset_root>/_polyrigid/<subject>``.
        iso_mm: optional isotropic down-sampling of the fixed grid (fast).
        derivative_name: subfolder of ``dataset_root`` holding the SPINEPS
            outputs. The pre-SPINEPS ``derivatives`` layout also works - this
            function falls back to the ``seg-subreg_msk`` filename when
            ``seg-spine_msk`` is absent.
    """
    dataset_root = Path(dataset_root)
    out_dir = Path(out_dir) if out_dir is not None else dataset_root / "_polyrigid" / subject
    out_dir.mkdir(parents=True, exist_ok=True)

    # Extract per-pairing overrides from the review JSON. All of these are
    # None/empty on a clean (un-reviewed) pairing.
    delete_mr, delete_ct = _review_deletes(review)
    remap_mr, remap_ct = _review_remaps(review)
    ov_iso, ov_crop, ov_refine, ov_crop_ct, ov_trim_mr_s1, ov_weight_sac, ov_blend, ov_filter_one_cc = _review_overrides(review)
    if review and verbose:
        log.on_log(
            f"[polyrigid] {subject}: review active "
            f"recompute={bool(review.get('recompute'))} "
            f"remap_mr={remap_mr} remap_ct={remap_ct} "
            f"delete_mr={delete_mr} delete_ct={delete_ct} "
            f"overrides(iso={ov_iso},crop={ov_crop},refine={ov_refine},crop_ct={ov_crop_ct},"
            f"trim_mr_s1={ov_trim_mr_s1},weight_sacrum_top={ov_weight_sac},"
            f"blend_mode={ov_blend},filter_one_cc={ov_filter_one_cc})"
        )

    if stitched is None:
        t2w_img, t2w_vert, t2w_sub, _ = stitch_t2w_for_subject(
            dataset_root, subject,
            ses_mr=ses_mr, derivative_name=derivative_name,
            delete_mr=delete_mr, remap_mr=remap_mr,
            out_dir=out_dir,
            restrict_to_inphase=restrict_mr_to,
            verbose=verbose,
        )
    else:
        t2w_img, t2w_vert, t2w_sub = stitched
        if verbose:
            log.on_log(f"[polyrigid] {subject}: reusing cached subject-level stitched T2w")
    t2w_vert = to_nii(t2w_vert,True)
    mr_vert_ids = {int(i) for i in t2w_vert.unique() if 0 < int(i) < 100}
    ct_file, ct_vert_path, ct_sub_path, ct_sequ_used = _pick_ct(
        dataset_root, subject, ses_ct, ct_sequ, mr_vert_ids, derivative_name
    )
    if verbose:
        log.on_log(f"[polyrigid] {subject}: CT sequ={ct_sequ_used}")
    # Drop spurious 4D singleton axes on NOVA-style raw CTs so the affine
    # stays 4x4 all the way through resample_from_to; SPINEPS masks for
    # these series are already 3D on disk.
    ct_file = _ensure_3d_ct(ct_file, out_dir)

    # Prepare CT in the same CT-style convention (idempotent: no endplate-generic voxels)
    ct_vert_nii = to_nii(ct_vert_path, seg=True)
    ct_sub_nii = to_nii(ct_sub_path, seg=True)
    ct_vert_nii, ct_sub_nii = prepare_spineps_for_registration(ct_vert_nii, ct_sub_nii, delete_labels=delete_ct)

    # Belt-and-suspenders against the T13/T11 shift: walk caudal -> cranial
    # from the shared sacrum and remap CT labels to the MR label set when
    # the k-th vertebra above sacrum disagrees. For new SPINEPS runs this is
    # a no-op because `run_spineps_on_subject.py` sets
    # `proc_lab_force_no_tl_anomaly=True`, which already forces a shared
    # 12-thoracic labelling. It still protects any pre-existing derivative.
    # The review's CT-side ``label_remap`` entries are applied on top via
    # ``force_remap``.
    ct_vert_nii, _ = align_vertebra_labels(t2w_vert, ct_vert_nii, verbose=verbose, force_remap=remap_ct or None)

    ct_vert_prepped = out_dir / "ct_vert_prepped.nii.gz"
    ct_sub_prepped = out_dir / "ct_subreg_prepped.nii.gz"
    ct_vert_nii.save(ct_vert_prepped, verbose=False)
    ct_sub_nii.save(ct_sub_prepped, verbose=False)
    ct_vert_path, ct_sub_path = ct_vert_prepped, ct_sub_prepped

    if verbose:
        diag = diagnose_label_mismatch(t2w_vert, ct_vert_nii)
        log.on_log(f"[polyrigid] {subject}: labels shared={diag['shared']} mr_only={diag['mr_only']} ct_only={diag['ct_only']}")

    iso_eff = ov_iso if ov_iso is not None else iso_mm
    ref_grid = None
    if iso_eff is not None:
        ct_tmp = to_nii(ct_file, seg=False)
        if ov_crop_ct:
            margin = int(ov_crop) if ov_crop is not None else 20
            ex = ct_vert_nii.compute_crop(dist=margin)
            ct_tmp = ct_tmp.apply_crop(ex)
        ref_grid = ct_tmp.rescale((iso_eff, iso_eff, iso_eff), verbose=False)
    
    fixed_poi = calc_poi_from_subreg_vert(ct_vert_path, ct_sub_path, subreg_id=RIGID_SUBREGS)
    moving_poi = calc_poi_from_subreg_vert(t2w_vert, t2w_sub, subreg_id=RIGID_SUBREGS)
    # S1 anchor swap: S1's own mask CMS drifts between MR and CT (coverage
    # differs; MR truncates at the promontory, CT reaches further caudally),
    # so the single (26, Vertebra_Corpus) POI pins the "points" init to a
    # moving target. Replace it on BOTH sides with a stable landmark:
    #   1st choice: the L5-S1 disc centroid (subreg=100 of the vertebra that
    #               sits above S1). Needs SPINEPS to emit discs on both sides.
    #   fallback  : that same vertebra's Vertebra_Corpus centroid (subreg=50),
    #               always available because it's part of RIGID_SUBREGS.
    # Both sides must use the SAME source so the "points" init translation
    # measures a real inter-modality shift and not a mismatched landmark.
    if 26 in fixed_poi.keys_region():
        fixed_poi_ivd = calc_poi_from_subreg_vert(ct_vert_path, ct_sub_path, subreg_id=(100,))
        moving_poi_ivd = calc_poi_from_subreg_vert(t2w_vert, t2w_sub, subreg_id=(100,))
        prev_ct = Vertebra_Instance.S1.get_previous_poi(fixed_poi)
        prev_mr = Vertebra_Instance.S1.get_previous_poi(moving_poi)
        if prev_ct is None or prev_mr is None:
            log.on_warning(
                f"[polyrigid] {subject}: S1 anchor swap skipped -- no vertebra above S1 "
                f"has a POI (prev_ct={prev_ct}, prev_mr={prev_mr}); keeping S1 own CMS"
            )
        elif prev_ct is not prev_mr:
            log.on_warning(
                f"[polyrigid] {subject}: S1 anchor swap skipped -- previous vertebra differs "
                f"between sides (ct={prev_ct.name}, mr={prev_mr.name}); keeping S1 own CMS"
            )
        else:
            prev = prev_ct
            try:
                fixed_poi[26, 50] = fixed_poi_ivd[prev.value, 100]
                moving_poi[26, 50] = moving_poi_ivd[prev.value, 100]
                if verbose:
                    log.on_log(
                        f"[polyrigid] {subject}: S1 anchor swapped to {prev.name}-S1 disc "
                        f"centroid (subreg=100 of {prev.name})"
                    )
            except KeyError as disc_err:
                # Disc POI missing on at least one side -- fall back to the
                # corpus centroid of the same vertebra. We keep the sides
                # symmetric by using Vertebra_Corpus (subreg=50) of ``prev``
                # on BOTH sides; that's guaranteed to exist since ``prev`` was
                # found via ``get_previous_poi`` on the RIGID_SUBREGS POIs.
                try:
                    fixed_poi[26, 50] = fixed_poi[prev.value, 50]
                    moving_poi[26, 50] = moving_poi[prev.value, 50]
                    if verbose:
                        log.on_log(
                            f"[polyrigid] {subject}: S1 anchor swapped to {prev.name} corpus "
                            f"centroid (disc fallback: {disc_err})"
                        )
                except KeyError as corpus_err:
                    log.on_warning(
                        f"[polyrigid] {subject}: S1 anchor swap skipped -- neither "
                        f"{prev.name}-S1 disc ({disc_err}) nor {prev.name} corpus "
                        f"({corpus_err}) available on both sides; keeping S1 own CMS"
                    )
    reg_kwargs: dict = dict(
        ct=ct_file, ct_vert=ct_vert_path, ct_subreg=ct_sub_path,fixed_poi=fixed_poi,
        t2w=t2w_img, t2w_vert=t2w_vert, t2w_subreg=t2w_sub,moving_poi=moving_poi,
        reference=ref_grid, ddevice=ddevice, gpu=gpu, verbose=verbose,
    )
    if ov_crop is not None:
        reg_kwargs["crop_margin_vox"] = ov_crop
    if ov_refine is not None:
        reg_kwargs["refine_independent"] = ov_refine
    if ov_crop_ct:
        reg_kwargs["crop_ct_to_vert"] = True
    if ov_trim_mr_s1:
        reg_kwargs["trim_sacrum"] = True
    if ov_weight_sac:
        reg_kwargs["weight_sacrum_top"] = True
    if ov_blend is not None:
        reg_kwargs["blend_mode"] = ov_blend
    if ov_filter_one_cc is not None:
        reg_kwargs["filter_one_cc"] = bool(ov_filter_one_cc)
    # Wrong-WK flags from the review GUI force those vertebrae into the
    # independent Adam refinement stage on top of the default non-Horn set.
    wrong_wks = [int(x) for x in (review.get("wrong_wks") if review else []) or [] if str(x).lstrip("-").isdigit()]
    if wrong_wks:
        reg_kwargs["force_refine"] = wrong_wks
        if verbose:
            log.on_log(f"[polyrigid] {subject}: force_refine={wrong_wks} (wrong_wks)")
    
    
    res = register_t2w_to_ct(**reg_kwargs)

    # Scratch-side writes removed: these eight outputs are already written to
    # ``registrated/<subject>/.../<pair>/{CT,T2w}/`` by the caller
    # (``register_subject_one_ct``) via ``paths["ct"]`` etc., and the snapshot
    # now renders from the in-memory ``res`` instead of re-reading them.
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/media/data/robert/datasets/dataset-spinegan_T2w_all")
    ap.add_argument("--subject", default="spinegan0002")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--iso-mm", type=float, default=1.5)
    ap.add_argument("--ddevice", default="cuda")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    register_stitched_t2w_to_ct(
        args.dataset, args.subject,
        out_dir=args.out_dir,
        iso_mm=args.iso_mm, ddevice=args.ddevice, gpu=args.gpu,
    )
