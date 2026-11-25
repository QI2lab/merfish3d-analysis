# Scientific workflow audit

> This audit describes the scientific workflow before the cosine decoder
> replacement. The current normalization and chromatic method are documented
> in [the API notes](api.md).

**2026-11-22.** Reviewed the working tree on `comparison/simulation-baseline`
at `6ed083921738` against [v0.7.5](https://github.com/QI2lab/merfish3d-analysis/tree/a764dd15f1541c6cd1ff5ff82cda94949ff1d53b)
and the [May 19, 2025 snapshot](https://github.com/QI2lab/merfish3d-analysis/tree/86af9777a5aee291c1be4632fe6531a0b84dbb5e).
I traced the current acquisition CLI, simulation CLI, Zhuang example, and
comparison adapters through their image, transform, spot, and scoring
consumers. Commit IDs identify the changes visible in the repository history.
The run settings below include the choices approved for the comparison.

## Corrections verified in this run

- **HW4/HD4 decode distance.** Two nearest weight-four codewords share two
  on-bits. Their normalized dot product is 1/2, and the unit-vector distance
  to the angular midpoint is `sqrt(2 - sqrt(3)) = 0.517638…`. The restored
  0.5176 applies to pixel assignment and final calls, with fresh fits using
  the same cutoff. The larger two-stage gates came from `1abdbc5` and
  `13f07ab`. The historical entry points had different settings. The May
  decoder used 0.5172, v0.7.5's library final decoder used 0.5176 and its
  public optimizer used 0.52, and the v0.7.5 simulation CLI supplied 1.0
  explicitly. [Current decoder](../src/merfish3danalysis/PixelDecoder.py#L49)
  · [v0.7.5 decoder](https://github.com/QI2lab/merfish3d-analysis/blob/a764dd15f1541c6cd1ff5ff82cda94949ff1d53b/src/merfish3danalysis/PixelDecoder.py#L2491)
  · [v0.7.5 simulation CLI](https://github.com/QI2lab/merfish3d-analysis/blob/a764dd15f1541c6cd1ff5ff82cda94949ff1d53b/src/merfish3danalysis/cli/statphysbio/pixeldecode.py#L20)
- **Deconvolution settings.** The published simulations used RLGC for both
  channels at 0.315 and 1.0 µm and corrected images for both at 1.5 µm.
  The 1.5 µm integration check caught the general CLI forcing fiducial
  deconvolution despite `--no-decon`. The general CLI now has three modes.
  Its default deconvolves both, `--no-decon` disables both, and
  `--fiducial-decon-only` runs feature prediction on corrected readouts.
  The dedicated simulation CLI follows the spacing rule. The mixed-mode
  integration check switched a previously processed datastore to corrected
  readouts and verified the predictor input, fusion input, and active
  readout image. [General CLI](../src/merfish3danalysis/cli/qi2lab_microscopes/preprocess.py#L19)
  · [Simulation CLI](../src/merfish3danalysis/cli/statphysbio_simulation/register_and_deconvolve.py#L36)
  · [Mixed-mode integration](../tests/test_data_registration.py#L135)

## Conversion and calibration

| Finding | Evidence and effect |
| --- | --- |
| **Voxel spacing is rounded before computation.** | The May and v0.7.5 datastore setters preserve supplied values. Since `e28865a`, three-decimal rounding applies to stored spacing and consumers including PSF generation, warp, duplicate search, and fusion. The published 0.08125 µm XY spacing becomes 0.081 µm, a difference of 0.06375 µm across 255 pixel intervals. The 4T1 adapter compensates for 0.174129 → 0.174 µm in the world affine. Local optics and calibration still use the rounded spacing. [Spacing helper](../src/merfish3danalysis/utils/spacing.py#L10) · [Datastore setter](../src/merfish3danalysis/qi2labDataStore.py#L1322) |
| **Illumination eligibility and fit resolution changed.** | v0.7.5 used one 100-tile sample and fit each readout bit separately. The current converter samples at most 100 eligible FOVs and pools bits by dye. The shared `e849560` signal screen uses a 3 × 3 median of the max-Z projection, median + 5 × 1.4826 MAD, and a connected region of at least nine pixels. It governs both shading and normalization sampling. It is an empirical contrast rule in camera pixels. BaSiC now sorts intensities and works at half the native lateral dimensions (`fead82b`, `77ffc6a`), where the old call used the library defaults. These changes can alter the fitted maps or exclude dim FOVs. [Tile selection](../src/merfish3danalysis/cli/qi2lab_microscopes/create_datastore.py#L736) · [Signal screen and BaSiC](../src/merfish3danalysis/utils/imageprocessing.py#L72) |
| **Restarting standard conversion can apply flatfield correction again.** | With an existing output directory the converter skips raw conversion. The later estimation and application block still runs when `use_illuminations` is false, reading the current corrected image and dividing by the newly fitted field. It does not check the stored shading flag there. This follows from the control flow and can change pixels on repeated conversion. v0.7.5's example reread the raw acquisition before fitting. [Existing-store branch](../src/merfish3danalysis/cli/qi2lab_microscopes/create_datastore.py#L547) · [Application loop](../src/merfish3danalysis/cli/qi2lab_microscopes/create_datastore.py#L789) |
| **PSF support changed.** | The v0.7.5 qi2lab example generated 51 axial samples. The current qi2lab converter uses the acquisition depth, with a 51-pixel lateral support and the same vectorial model. The published simulator's 2D cases used a one-plane PSF in v0.7.5. They now store a PSF for the retained stack depth. This changes the deconvolution forward model at 1.0 µm even though the caller is 2D. The measured native runs use 3D RLGC and the requested spacing rule. [Native converter](../src/merfish3danalysis/cli/qi2lab_microscopes/create_datastore.py#L515) · [Simulation converter](../src/merfish3danalysis/cli/statphysbio_simulation/convert_to_datastore.py#L350) |
| **Camera conventions and stage handling.** | The native ORCA and FLIR gain/offset paths, channel reversal, zyx stage order, and stage mirror calculation trace to v0.7.5. That example already replaced short channel stacks with zeros and trimmed excess Z planes. The published simulations supply gain 1.0 and offset 500, so the reciprocal gain convention that differed between May and v0.7.5 has no effect on these files. The 4T1 adapter uses the specified Prime 95B 25 mm, 100 ADU and 1/1.33 e⁻/ADU, and applies the measured camera flips and tissue-derived XY calibration in its stage and camera transforms. [Camera and stage conversion](../src/merfish3danalysis/cli/qi2lab_microscopes/create_datastore.py#L119) |

## Preprocessing and registration

- **Cached fiducial image selection.** I reproduced a fusion run with
  explicit `--no-decon` that published a maximum of 800 from an existing
  deconvolved fiducial while the corrected maximum was 100. SOFIMA loaded
  fiducials using the same availability preference. I routed the explicit
  preprocessing setting to both consumers and added a fusion integration
  case with both products present. Saved registrations can still be
  reused under `--no-overwrite` without recording the channel mode that
  originally produced them. The readout path records the active U-FISH
  source and selects it on reopen. [SOFIMA input](../src/merfish3danalysis/DataRegistration.py#L789)
  · [Fusion input](../src/merfish3danalysis/DataRegistration.py#L1809)
  · [Image selection](../src/merfish3danalysis/qi2labDataStore.py#L285)
- **RLGC port.** v0.7.5 already used the full Z stack, fixed lateral overlap,
  and feathered reconstruction. The requested port uses full Z with
  disjoint retained YX cores with one discrete PSF support of lateral halo.
  Startup allocation failure
  reduces YX extent by about one quarter. The first update on which both KL
  scores worsen triggers rollback. Chunks share the largest first-local
  accepted budget and resume with their saved RNG states. The donor chunks
  along its scan axis, so the native YX layout is an adaptation for this
  library. The gradient-consensus rule follows the donor. The shared
  stopping rule is an estimator choice, and different chunk layouts can
  produce different reconstructions. Normal preprocessing uses the
  solver's default zero read-noise variance on camera-corrected input.
  [Native layout](../src/merfish3danalysis/utils/rlgc.py#L907)
  · [Shared stopping](../src/merfish3danalysis/utils/rlgc.py#L1090)
  · [Pinned OPM donor](https://github.com/QI2lab/opm-processing-v2/blob/683fc356ed572eab9fade95c84ee042edcc098b5/src/opm_processing/imageprocessing/rlgc.py)
- **Local alignment changed before the NGFF refactor.** v0.7.5 used its
  downsampled rigid initialization and SimpleITK warp. The current path
  fits XY on max-Z projections and then a 3D residual on valid overlap.
  It selects among phase, unnormalized, and identity candidates using
  overlap-weighted correlation. Choosing the maximum-overlap periodic
  representative is a prior on the plausible shift, and can favor a
  smaller alias for large drifts. The stored transform is a physical zyx
  pull transform from round 1 to the moving round. Known-shift checks
  passed for the expected sign and sampled coordinates.
  [Translation estimation](../src/merfish3danalysis/utils/multiview_registration.py#L219)
- **SOFIMA tuning is in pixel units.** The 10 × 32 × 32 patch, 30-pixel
  motion limit, 5-pixel local deviation, and two residual passes are
  later empirical settings. The Z component is clipped to the median
  ±5 planes, corresponding to ±1.575, ±5, and ±7.5 µm at the three steps.
  A field that fails to reduce normalized fiducial-image MSE falls back to
  identity. This criterion concerns image alignment. It gives no
  mathematical guarantee of improving downstream F1. The standard test
  nevertheless compares rounded F1 with affine-only and requires SOFIMA
  to match or exceed it. The actual scores were equal in this matrix.
  [SOFIMA configuration](../src/merfish3danalysis/utils/sofima_registration.py#L85)
  · [Acceptance criterion](../src/merfish3danalysis/utils/sofima_registration.py#L760)
  · [Integration assertion](../tests/test_simulation_example_pipeline.py#L1320)
- **Feature prediction moved before geometric resampling.** In v0.7.5
  U-FISH saw the registered intensities. Since `412413b`, U-FISH sees native
  intensities and decoding warps the predictions and readouts together.
  A nonlinear predictor can respond differently in the two orderings.
  The current default explicitly names `simfish`. The old code delegated
  weight selection to U-FISH. The 7 × 5 × 5 pixel spot summary window is
  inherited, now clipped at image edges. [Prediction and spot windows](../src/merfish3danalysis/DataRegistration.py#L1171)
  · [Decode warp](../src/merfish3danalysis/utils/decode_warping.py#L373)
- **Global placement and persistence.** The 3 × 6 × 6 MVS binning and
  two-decimal global-affine rounding follow the v0.7.5 qi2lab example.
  A two-decimal round on a translation gives at most 0.005 µm error per
  component. If a caller selects a transform with a rotation or scale,
  the same rounding applies to its dimensionless coefficients. The
  dedicated single-tile simulator's zero global origin is also inherited.
  The native matrix uses the recorded stage origin and matches truth in
  that same frame. The acquisition Scene registers round 1 to world and
  keeps subsequent rounds in distinct frames. The fused products use an
  axis-aligned grid. [Global configuration](../src/merfish3danalysis/DataRegistration.py#L49)
  · [Scene construction](../src/merfish3danalysis/storage/ome.py#L124)

## Decoding and normalization

| Finding | Evidence and effect |
| --- | --- |
| **Component and magnitude thresholds changed independently of distance.** | v0.7.5's public final decoder used a two-pixel minimum, an extraction cap of 1,000 pixels and a 0.9 magnitude floor. The current general CLI uses 7 pixels in 2D, 16 in 3D, and a 1.5 magnitude floor in 3D. The cap changed to 500 in `c824ecc`. Both CLIs use 0.7 or 0.2 in 2D according to which of 3× or 5× a fixed 0.315 µm reference is nearer. This is an empirical lookup, independent of the experiment's actual NA or emission spectrum. The simulation matrix uses explicit spot areas of 28, 7, and 7 pixels and magnitude floors of 0.9, 0.7, and 0.2. [Native CLI defaults](../src/merfish3danalysis/cli/qi2lab_microscopes/pixeldecode.py#L22) · [Component cap](../src/merfish3danalysis/PixelDecoder.py#L3018) |
| **Distance used for component quality changed from mean to minimum.** | v0.7.5 used mean distance in filtering and duplicate selection. `b9f249d` switched to the smallest voxel distance. This can prefer a spot with one close pixel over one with better average agreement. Restoring the 0.5176 acceptance gates leaves this later ranking statistic in effect. [Component statistic](../src/merfish3danalysis/PixelDecoder.py#L3101) · [Duplicate ranking](../src/merfish3danalysis/PixelDecoder.py#L4177) |
| **Default normalization can depend on segmentation.** | `8962fe4` makes `cells` the default normalization population. With outlines present, only their pixels or contained features contribute. Without segmentation it uses all features. The fiducial signal screen can further restrict the sampled tiles. The 10th and 90th percentile cuts in initial normalization are inherited. The simulation matrix and 4T1 adapter use three rounds, while the general CLI still fits five. Final decode applies learned vectors whether chromatic fitting is enabled or the existing correction is reused. [Normalization population](../src/merfish3danalysis/PixelDecoder.py#L576) · [Three-round matrix](../tests/test_simulation_example_pipeline.py#L39) · [General CLI fit](../src/merfish3danalysis/cli/qi2lab_microscopes/pixeldecode.py#L461) |
| **Saved vectors lack matching settings provenance.** | The iterative profile records codebook, excluded genes, and feature population. Loading validates codebook, population, and vector dimensions. It does not validate the fit cutoff, active readout revision, area, or chromatic calibration. A cached vector set from the larger cutoffs can pass these checks. The corrected reruns used fresh profiles, and the separate saved-profile tests reopened their own perturbed datastore. [Profile metadata](../src/merfish3danalysis/PixelDecoder.py#L864) · [Profile loading](../src/merfish3danalysis/PixelDecoder.py#L1262) |
| **Chromatic fitting introduces empirical bounds.** | The RNA optimizer drops the lowest weighted-centroid quartile, uses a bounded lateral scale of 0.85–1.05 and shear of 0.08, and supports only a lateral affine in 2D. Its 3D axial fit and outlier cutoffs use voxel-spacing-derived bounds. These settings arrived after v0.7.5 and can reject physically real corrections outside the chosen range. Applied corrections are cumulative and matched by channel or emission wavelength. Eligibility is limited to the two RNA-optimizer estimator labels, so standalone bead-fit metadata alone gives identity in this decoding path. [RNA fit configuration](../src/merfish3danalysis/PixelDecoder.py#L138) · [Chromatic selection](../src/merfish3danalysis/utils/decode_warping.py#L121) |
| **Four on-bits are assumed.** | The active MERFISH decoder excludes one-bit rows and takes exactly four on-bit indices when extracting features. The extraction code comments refer to codebook validation, yet entry validation only removes one-bit rows. A non-HW4 row can be accepted and produce invalid foreground or background statistics. The old MERFISH path also assumed HW4 for features and had a separate smFISH mode. The tested codebooks are HW4/HD4. [Codebook loading](../src/merfish3danalysis/PixelDecoder.py#L777) · [Feature extraction](../src/merfish3danalysis/PixelDecoder.py#L3207) |

## Filtering and scoring

- **The 5% blank-fraction target is evaluated before duplicate collapse.**
  The later histogram method replaced the v0.7.5 default logistic fit. It
  uses magnitude, area, and minimum vector distance, with up to ten bins
  per dimension. The proxy divides retained calls per blank codeword by
  retained calls per codeword across the codebook. With no blank candidates
  it passes finite calls through and reports that no estimate was reached.
  When every tested threshold misses 5%, it falls back to the threshold
  with the lowest estimate. The native original cases had zero blank
  candidates. The 1.5 µm cells MERMAKE arm went from 2.71% estimated before
  collapse to 5.04% afterward, with 45.98% false calls against simulation
  truth. The configured 5% target and the measured fraction of false calls
  answer different questions. [Blank-fraction calculation](../src/merfish3danalysis/PixelDecoder.py#L3847)
  · [No-blank behavior](../src/merfish3danalysis/PixelDecoder.py#L3558)
- **Duplicate neighborhoods have different semantics.** The chosen 2D
  radii are one X pixel during normalization and three at final filtering,
  with one Z step in both. At 0.081 µm/pixel the XY values are 0.081 and
  0.243 µm. Within-tile collapse clusters transitive same-gene neighbors.
  The distinct-plane check compares world Z coordinates, so a transform
  that mixes Z with lateral position can affect it. The separate
  same-gene cross-tile radius is the inherited 0.75 µm spherical cutoff.
  Fresh multi-tile 2D decoding runs both collapses. Refiltering in 2D runs
  only within-tile collapse, retaining the branch split from the old
  refiltering path. The 4T1 adapter calls refiltering after per-tile decode,
  making that difference relevant at overlaps. [Within-tile collapse](../src/merfish3danalysis/PixelDecoder.py#L4220)
  · [Fresh filtering](../src/merfish3danalysis/PixelDecoder.py#L4888)
  · [Refiltering](../src/merfish3danalysis/PixelDecoder.py#L5021)
- **All rows entered the scorer in these 30 runs.** The scorer includes the
  full sampled Z support, aligns voxel centers and compares physical
  coordinates, with a spherical radius of 1.0, 1.0, or 1.5 µm. Its general
  simulator wrapper still excludes coordinates outside the first tile's
  axial support. I independently matched the number of ground-truth rows
  to TP + FN and the number of filtered output rows to TP + FP for every
  native run. [Coordinate mapping and bounds](../src/merfish3danalysis/cli/statphysbio_simulation/calculate_F1.py#L65)
- **Closest-first matching is inherited and can leave valid pairs unused.**
  The one-to-one matcher has used greedy distance ordering since
  `4b03b7a` in September 2025. I compared it with a maximum-cardinality
  matching of the same same-gene edges. Only uniform 1.5 µm with chromatic
  aberration changed, by one true positive in each registration mode and
  the saved-fit case. On those rows the alternate F1 would be 0.9610
  instead of the reported 0.9601. The reported matrix uses the established
  matcher. [Matcher](../src/merfish3danalysis/utils/metrics.py#L93)

## Experimental comparison

The current MERMAKE arm uses native Wiener and drift estimation followed by
merfish3d-analysis decoding. Serval uses its own caller. The six native
comparison runs exactly reproduced the native integration scores. These
published inputs contain one tile each, so these scores give limited
coverage of multi-tile placement and overlap de-duplication.

The 4T1 conversion and preprocessing outputs have separate provenance. The
old wide-distance calls, vector fit, and related concordance outputs are
retired. Stage 03 uses the native decoder and stage 04 takes a mean of its
accepted voxel distances. With all candidate pixels bounded by 0.5176,
every component mean is at most 0.5176. An upward mean-distance sweep from
that value therefore has constant counts. The previous upper bound of
0.765366865 in the adapter cannot expand native candidate generation.
The stand-alone qi2lab bulk-correlation CLI uses log10 FPKM and counts,
while the 4T1 adapter evaluates Pearson and Spearman on matched TPM and
pseudo-bulk counts. [Standard correlation CLI](../src/merfish3danalysis/cli/qi2lab_microscopes/bulkseq_correlation.py#L277)

The installed `sim-buildfigure` entry point currently invokes the F1
command. The figure implementation lives in its own module.
[Entry point](../pyproject.toml#L168) · [Figure implementation](../src/merfish3danalysis/cli/statphysbio_simulation/build_figure.py)

## Verification

- All six originals, both registration modes, both chromatic conditions
  and all six saved-normalization cases produced 30 precision, recall,
  and F1 rows. The highest original false discovery proportion was
  0.168%. The stress tests reopen a perturbed datastore with its own
  saved fit. Each unperturbed case was processed independently.
- All 18 original three-workflow comparison cases completed. The complete
  per-run settings and counts are in `precision_recall_f1.csv` under
  `runs/native-hw4-hd4-05176/` and in the comparison `runs/2412c7b8dcaa60c1/scores.csv`.
- All 24 published-data integration cases passed, counting the corrected
  1.5 µm CLI case on its rerun and the added dedicated simulation CLI
  coverage. The initial CLI failure was reproduced during testing and
  corrected. Additional unit and integration checks covered codeword
  geometry, known shifts, RLGC point recovery and chunk continuation,
  SOFIMA warp, coordinate mapping, and filter math.
- Nine unit and integration cases passed after the cached-fiducial fix.
  They included fusion with both products saved, the 1.5 µm preprocessing
  CLI, and the original uniform 1.5 µm matrix case. Both registration
  modes reproduced all six scoring metrics in that case.
- Multi-tile registration recovered ZYX shifts of (0.95, 0, 0.97),
  (3.00, 0, 0.97), and (4.50, 0, 0.97) µm at the three axial steps.
  The planted values were (0.945, 0, 0.972), (3.00, 0, 0.972), and
  (4.50, 0, 0.972) µm. These are the known shifts in the multi-tile
  integration fixture. [Shift integration](../tests/test_data_registration.py#L677)
- This is a source and call-path audit with targeted execution and measured
  simulation outcomes. Original snapshots were reviewed from Git. The
  measured runs use the current checkout and environment, so the results
  quantify current behavior on this test data.
