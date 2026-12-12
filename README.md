# phasefield-surrogate

A neural-network surrogate of a quantitative phase-field model of dendritic solidification
(binary alloy, isothermal, many grains). It steps the microstructure on a grid 4x coarser than
the solver, 50-100 tau0 at a time, and carries both the solid and the solute. It is
**165-230x faster** than a fused GPU phase-field solver. It is valid up to Omega 0.45, the
training range.

This is a feasibility study. The material is fixed: Al-7 wt% Si, k = 0.113. Supersaturation
and crystal orientation vary. The reference solver is
[phasefield-dendrite](https://github.com/jaavedakram/phasefield-dendrite) (Echebarria et al.
2004 thin-interface model, anti-trapping current, multigrain); it is installed automatically.

![solver vs surrogate, 256 grains](docs/big_domain_om0p40.png)
*4800 x 4800 fine cells, 256 grains, Omega 0.40, 3000 tau0. Left: solver (34 min).
Middle: surrogate (9 s). Right: difference.*

## How it works

The state per coarse cell (4 x 4 fine cells, 3.2 W0) is the solid fraction fs, the conserved
solute c, and the grain orientation (cos 4θ, sin 4θ). A U-Net (498k parameters, seeing
about 30 coarse cells in each direction) predicts the change in fs and solute fluxes across cell faces. Some
physics is built in, not learned (`cg/model.py`, `cg/common.py`):

- Solute moves only by face fluxes: total solute is conserved to rounding, and walls are closed.
- Solid can grow only within a few cells of existing solid, so no grains nucleate in the bulk liquid.
- fs stays in [0, 1]. At inference, outgoing fluxes are scaled down wherever a cell would go
  negative.
- New solid takes the orientation of the neighbouring grain.
- Omega is not an input. The far-field solute carries it.

Two networks are used: one steps 50 tau0 (`cg4_u50f.pt`), the other 100 tau0 (`cg4_u100f.pt`).
The **mixed recipe** takes one 50 tau0 step from the seeds and then 100 tau0 steps. It is the
fastest and the most accurate.

## Accuracy (final models f, mixed recipe, runs never used in training)

**Measures:**
- **solid fraction error:** mean fs / true − 1.
- **mismatch:** Σ|fs − fs_true| / Σ fs_true.
- **solute error:** rms of c in the liquid, as a share of the supersaturation (1 − k) Ω.
- **merges:** solver grains that the surrogate joins into one.

Test runs: 2400 x 2400 fine cells, 16 / 64 / 144 grains, to 3000 tau0, from the seeds.
Undercooling is for Al-7Si.

| Omega | undercooling | solid fraction error | mismatch | solute error | merges |
|---|---|---|---|---|---|
| 0.35-0.45 (trained) | 22-32 K | −0.34 to +0.05% | 0.7-1.4% | 0.64% mean | 0 |
| 0.20-0.30 | 10-17 K | up to −1.1% | ~1% | ~1% | 0 |
| 0.10-0.15 | 5-7 K | −1.3 to +0.2% | 1.3-2.3% | 2.8-3.4% | 0 |

**Long runs** (64 grains, to 15,000 tau0, 5x the training span):
- At Omega 0.10 and 0.15, the solid fraction stays within 0.9% throughout.
- The mismatch rises slowly, from 2% to 3.4%.
- The solute error levels off at about 4%.
- All 64 grains stay separate.

![long run](docs/long_om0p10_fields.png)

**Larger domain** (4800 x 4800 fine cells, 256 grains, 3000 tau0):

| | Omega 0.40 | Omega 0.15 |
|---|---|---|
| solver (fused GPU, fp32) | 2024 s | 2026 s |
| surrogate, mixed | 9.0 s (226x) | 8.8 s (229x) |
| solid fraction error / mismatch / solute | +0.03% / 0.8% / 0.63% | −0.94% / 1.5% / 2.5% |

**Usable range:** Omega 0.10-0.45 (about 5-32 K for Al-7Si). Training holds up to 0.45; above it
the surrogate is not reliable.

## Scaling (surrogate only, GTX 1050 Ti 4 GB, Omega 0.40, to 3000 tau0)

| fine cells | grains | surrogate | peak GPU memory |
|---|---|---|---|
| 2400² | 64 | 2.3 s | 0.2 GB |
| 4800² | 256 | 8.9 s | 0.8 GB |
| 9600² | 1,024 | 49 s (tiled) | 0.6 GB |
| 19200² | 4,096 | 203 s (tiled) | 2.4 GB |

The time grows in step with the area. The network looks only about 30 coarse cells away, so large
domains run in tiles with a 48-cell overlap, and the result matches the whole-domain one to
about 1e-6. The solver used 2.3 GB at 4800², so 9600² (4x the cells) does not fit a 4 GB card; there is no solver reference
at the larger sizes.

![19200 x 19200](docs/scale_19200.png)

## Zoom window: full resolution where it is wanted

The surrogate gives the whole domain at 3.2 W0 per cell. Where full detail is needed, `cg/zoom.py`
rebuilds the fine fields of a window from the coarse state (φ from fs, U from the solute) and
runs the exact solver (`pf/fast.py`) in it. A 16-cell rim follows the coarse frames and is the
window's boundary condition; inside it the physics is exact.

`cg/zoom_check.py` tests this on a held-out run (`multi09`: 5 grains, Omega 0.45, 600 x 600 fine
cells). The surrogate runs from the seeds; at 1050 tau0 a 320 x 320 window starts from its
coarse state and runs to 1550 tau0. Scored inside the rim against the full solver run at 1550 tau0:

| coarse state driving the window (`--drive`) | solid fraction | interface offset (fine cells) | solute error in the liquid: window / coarse |
|---|---|---|---|
| surrogate, mixed recipe (`mixed`) | +0.66% | 0.39 | 1.16% / 1.28% |
| solver, coarsened: the limit of the method (`truth`) | +0.78% | 0.22 | 1.00% / 1.06% |

The window costs 2.3 s for 500 tau0. Along the profile line below, the solute is within
0.27 wt% Si (rms) of the solver in the window, against 0.66 wt% for the coarse state, which
cannot resolve the jump at the interface.

![zoom window](docs/zoom_multi09.png)
*Si in the window at 1550 tau0, mixed recipe: coarse state, zoom window, solver, and the profile
along the dashed line.*

## Quick start

Needs an NVIDIA GPU with CUDA and [uv](https://docs.astral.sh/uv/). The surrogate runs on
any GPU PyTorch supports; the solver needs Taichi and CUDA.

```
uv sync
cd cg
uv run python demo.py --n 2400 --omega 0.40 --tend 3000         # 64 grains, ~2.5 s
uv run python demo.py --n 9600 --omega 0.20 --tend 6000 --tile 512
uv run python scale.py                                            # the scaling table above
uv run python zoom_check.py --drive mixed --fig                  # zoom window (needs data_pf_multi32)
```

Pictures and fields go to `output/`.

## Layout

```
pf/   fast.py            the solver as fused Taichi GPU kernels (same equations as phasefield-dendrite)
      generate*.py       single- and multi-grain training runs (600 x 600, phasefield-dendrite)
cg/   model.py, common.py   the surrogate step and the built-in rules
      cg4_u50f.pt, cg4_u100f.pt   the final trained models
      demo.py, scale.py  run from seeds; time and memory against domain size
      coarsen.py, gen_train.py   training data (coarsened phase-field runs; multi-grain runs by round)
      train.py           training, unrolled (--ckpt: gradient checkpointing for long unrolls)
      testset.py         test runs (any size, grains, Omega, length)
      compare.py, long.py, compare_big.py, metrics.py   accuracy against the solver
      zoom.py, zoom_check.py   the exact solver in a window driven by the surrogate, and its check
build_all.sh   every step from nothing to the f models and the test sets
```

## Reproducing

`build_all.sh` regenerates all the data (about 25 GB) and the five training rounds. Each
round fine-tunes the one before:

| round | data added | what it fixed |
|---|---|---|
| b | phase-field runs (1-6 grains, 600²) + sparse (2-6) and dense grains, Omega 0.35-0.45 | base model |
| c | crowds and rows of meeting grains, Omega 0.35-0.60 | grains merging |
| d, e | high-Omega crowds and rows (0.50-0.60), unrolls of 10-12 steps | high-Omega error, long rollouts |
| f | sparse (2-6) and dense grains at Omega 0.50-0.62 | lower high-Omega error |

**Which solver makes which data.** Only the first two steps of round b need the
phasefield-dendrite package (`uv sync` installs it from GitHub):

| script | solver | runs |
|---|---|---|
| `pf/generate.py` | `PhaseField` (phasefield-dendrite) | 45 single-grain runs: Omega 0.35-0.45 x 9 orientations |
| `pf/generate_multi.py` | `MultiGrain` (phasefield-dendrite) | 20 runs of 2-6 grains, stopped at first contact |
| `cg/gen_train.py` | `FastPF` (`pf/fast.py`) | 124 multi-grain runs of rounds b-f (sparse, dense, crowd, rows and their high-Omega variants) |
| `cg/testset.py` | `FastPF` (`pf/fast.py`) | all test runs |

`FastPF` solves the same equations as `MultiGrain` with fused Taichi kernels: it agrees with
it to rounding (max |Δφ| 7e-15 after 1000 steps in fp64) and is 19x faster in fp32 at 2400². It needs Taichi and CUDA but
not phasefield-dendrite. The speed-ups in this README are measured against `FastPF`. Running the
trained models (`demo.py`, `scale.py`) needs neither solver.

This takes about two days on a GTX 1050 Ti. The b-round options are reconstructed from the
training logs and the saved checkpoints, so a rebuild matches the published models in
recipe, not bit for bit.

## Limits

- One material. ε4, k and D are fixed; only Omega and orientation vary.
- 2D and isothermal. No temperature gradient, no nucleation in the melt.
- Fails below Omega 0.10: seeds near the critical radius grow far too fast.
- Not reliable above Omega 0.45.
- One phase field for all grains: there is no grain-boundary energy, so grains that touch fuse.
  After contact the surrogate follows the solver, not grain-boundary physics.
- Accuracy has been checked against the solver up to 4800² fine cells and 15,000 tau0.

## License

MIT
