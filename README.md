# polylinear_test

Polyrigid MR→CT spine registration on top of [TPTBox](https://github.com/Hendrik-code/TPTBox).

Per-vertebra rigid transforms are fused with a log-Euclidean blend
(Little/Hill/Hawkes 1997, Arsigny 2006/2009) so bones register rigidly
while soft tissue between them deforms smoothly.

## Dependencies

Runtime:

- Python ≥ 3.12
- [TPTBox](https://github.com/Hendrik-code/TPTBox) with its `deepali`,
  `spineps`, `stitching`, and `snapshot2D` modules importable
- `flask` (review server)
- `numpy`, `matplotlib`
- CUDA GPU for registration (CPU fallback via `--ddevice cpu`)

TPTBox pulls SPINEPS as a vertebra-segmentation backbone; model weights
are managed by TPTBox itself.

## Project layout

```
register_t2w_to_ct.py           polyrigid registration core
run_registration_dataset.py     batch sweep over a BIDS dataset
run_spineps_on_subject.py       SPINEPS pre-step for a single subject
snap_levels.py                  per-level snapshot generation
review_server.py                Flask UI for inspecting results
check_station_label_consistency.py  multi-station label checks
fix_station_label_offsets.py        multi-station label fixer
smoke_isolate_deformation.py    small deformation smoke test
make_test_figure.py             paper figure helper
templates/, static/             review UI assets
run                             local cheat-sheet (not executable)
```

## Expected dataset layout

BIDS-ish. Two layouts are supported out of the box:

**spinegan** — bare subject folder:
```
<dataset>/rawdata/<subject>/{CT,T2w}/*.nii.gz
<dataset>/derivative-spineps/<subject>/{CT,T2w}/...
```

**nova** — `sub-` prefix, lowercase modality:
```
<dataset>/rawdata/sub-<subject>/ses-<date>/{t2w,ct,...}/*.nii.gz
<dataset>/derivative-spineps/sub-<subject>/...
```

Registration outputs land under `<dataset>/registrated/`; review state
under `<dataset>/registrated/review/<subject>__<pair>.json`.

## Quick start — register a dataset

```bash
export PYTHONPATH=$(pwd)
python run_registration_dataset.py \
    --dataset /path/to/dataset-spinegan_T2w_all
```

For nova (different subject glob):

```bash
python run_registration_dataset.py \
    --dataset /path/to/dataset-nova \
    --subject-glob 'nova*'
```

Useful flags:

| flag | default | notes |
|---|---|---|
| `--subject-glob` | `spinegan*` | restrict subjects by pattern |
| `--limit N` | — | first N subjects only (smoke test) |
| `--iso-mm` | `0.8` | fixed-grid isotropic voxel size (mm). Bump to `1.0`–`1.5` for OOM relief; polyrigid blend memory scales ~ `1/iso³` |
| `--ddevice` | `cuda` | or `cpu` |
| `--gpu` | `0` | CUDA device index |
| `--no-skip-existing` | off | force re-registration even if outputs exist |
| `--no-auto-spineps` | off | skip the SPINEPS pre-step |
| `--derivative-name` | `derivative-spineps` | override segmentation source dir |
| `--space-prefix` | `ct` | output-space prefix |
| `--test` | off | dry-run: name preview only |
| `--debug` | off | verbose logging |

## SPINEPS on a single subject

```bash
python run_spineps_on_subject.py \
    --dataset /path/to/dataset-spinegan_T2w_all \
    --subject spinegan0001
```

Add `--ct-sequs 206 303` / `--mr-sequs 301` to restrict stations.
`--force` overwrites existing outputs. `--cpu` disables CUDA.

## Review server

```bash
python review_server.py \
    --dataset /path/to/dataset-spinegan_T2w_all \
    --dataset /path/to/dataset-nova
```

Binds `127.0.0.1:8787` by default. If running on a remote host, tunnel
in from your laptop:

```bash
ssh -L 8787:localhost:8787 <host>
# then open http://localhost:8787
```

In the UI you can mark a pair as `recompute`, add `do_not_register`,
`do_not_stitch_mr`, apply per-label `label_remap`, or set per-pair
registration overrides. These land in
`<dataset>/registrated/review/<subject>__<pair>.json` and are consumed
by the next sweep.

## Typical workflow

1. Run the sweep — produces registrations + QC snapshots.
2. Browse the review server; mark problem pairs.
3. Re-run the sweep — only pairs with `recompute=true` (or missing
   outputs) are re-processed.
4. For label-shift issues across MR stations, use
   `check_station_label_consistency.py` to diagnose and
   `fix_station_label_offsets.py` to patch.

## Notes

- Multi-station MR gets stitched by `TPTBox.stitching`. This loads all
  stations into memory; whole-body stations can peak above 70 GB RSS.
  If the sweep OOMs during stitching, either raise `--iso-mm` or mark
  the offending subjects' pairs with `do_not_stitch_mr: true` in their
  review JSONs.
- Register uses a `_polyrigid/` cache per subject. Deleting it forces a
  clean re-build on the next run.
