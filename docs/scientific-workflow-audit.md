# Scientific workflow audit

> This historical audit describes the workflow before the unified ist3d
> decoders. The current shared chromatic estimator and both normalization
> strategies are documented in [the API notes](api.md).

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
  explicitly. [Current decoder](../src/ist3d/decoding/_iterative.py)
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
  readout image. [General CLI](../src/ist3d/cli/qi2lab_microscopes/preprocess.py#L19)
  · [Simulation CLI](../src/ist3d/cli/statphysbio_simulation/register_and_deconvolve.py#L36)
  · [Mixed-mode integration](../tests/test_data_registration.py#L135)

## Conversion and calibration

| Finding | Evidence and effect |
| --- | --- |
| **Voxel spacing is rounded before computation.** | The May and v0.7.5 datastore setters preserve supplied values. Since `e28865a`, three-decimal rounding applies to stored spacing and consumers including PSF generation, warp, duplicate search, and fusion. The published 0.08125 µm XY spacing becomes 0.081 µm, a difference of 0.06375 µm across 255 pixel intervals. The 4T1 adapter compensates for 0.174129 → 0.174 µm in the world affine. Local optics and calibration still use the rounded spacing. [Spacing helper](../src/ist3d/utils/spacing.py#L10) · [Datastore setter](../src/ist3d/qi2labDataStore.py#L1322) |
| **Illumination eligibility and fit resolution changed.** | v0.7.5 used one 100-tile sample and fit each readout bit separately. The current converter samples at most 100 eligible FOVs and pools bits by dye. The shared `e849560` signal screen uses a 3 × 3 median of the max-Z projection, median + 5 × 1.4826 MAD, and a connected region of at least nine pixels. It governs both shading and normalization sampling. It is an empirical contrast rule in camera pixels. BaSiC now sorts intensities and works at half the native lateral dimensions (`fead82b`, `77ffc6a`), where the old call used the library defaults. These changes can alter the fitted maps or exclude dim FOVs. [Tile selection](../src/ist3d/cli/qi2lab_microscopes/create_datastore.py#L736) · [Signal screen and BaSiC](../src/ist3d/utils/imageprocessing.py#L72) |
| **Restarting standard conversion can apply flatfield correction again.** | With an existing output directory the converter skips raw conversion. The later estimation and application block still runs when `use_illuminations` is false, reading the current corrected image and dividing by the newly fitted field. It does not check the stored shading flag there. This follows from the control flow and can change pixels on repeated conversion. v0.7.5's example reread the raw acquisition before fitting. [Existing-store branch](../src/ist3d/cli/qi2lab_microscopes/create_datastore.py#L547) · [Application loop](../src/ist3d/cli/qi2lab_microscopes/create_datastore.py#L789) |
| **PSF support changed.** | The v0.7.5 qi2lab example generated 51 axial samples. The current qi2lab converter uses the acquisition depth, with a 51-pixel lateral support and the same vectorial model. The published simulator's 2D cases used a one-plane PSF in v0.7.5. They now store a PSF for the retained stack depth. This changes the deconvolution forward model at 1.0 µm even though the caller is 2D. The measured native runs use 3D RLGC and the requested spacing rule. [Native converter](../src/ist3d/cli/qi2lab_microscopes/create_datastore.py#L515) · [Simulation converter](../src/ist3d/cli/statphysbio_simulation/convert_to_datastore.py#L350) |
| **Camera conventions and stage handling.** | The native ORCA and FLIR gain/offset paths, channel reversal, zyx stage order, and stage mirror calculation trace to v0.7.5. That example already replaced short channel stacks with zeros and trimmed excess Z planes. The published simulations supply gain 1.0 and offset 500, so the reciprocal gain convention that differed between May and v0.7.5 has no effect on these files. The 4T1 adapter uses the specified Prime 95B 25 mm, 100 ADU and 1/1.33 e⁻/ADU, and applies the measured camera flips and tissue-derived XY calibration in its stage and camera transforms. [Camera and stage conversion](../src/ist3d/cli/qi2lab_microscopes/create_datastore.py#L119) |

## Preprocessing and registration

- **Cached fiducial image selection.** I reproduced a fusion run with
  explicit `--no-decon` that published a maximum of 800 from an existing
  deconvolved fiducial while the corrected maximum was 100. SOFIMA loaded
  fiducials using the same availability preference. I routed the explicit
  preprocessing setting to both consumers and added a fusion integration
  case with both products present. Saved registrations can still be
  reused under `--no-overwrite` without recording the channel mode that
  originally produced them. The readout path records the active U-FISH
  source and selects it on reopen. [SOFIMA input](../src/ist3d/DataRegistration.py#L789)
  · [Fusion input](../src/ist3d/DataRegistration.py#L1809)
  · [Image selection](../src/ist3d/qi2labDataStore.py#L285)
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
  [Native layout](../src/ist3d/utils/rlgc.py#L907)
  · [Shared stopping](../src/ist3d/utils/rlgc.py#L1090)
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
  [Translation estimation](../src/ist3d/utils/multiview_registration.py#L219)
- **SOFIMA tuning is in pixel units.** The 10 × 32 × 32 patch, 30-pixel
  motion limit, 5-pixel local deviation, and two residual passes are
  later empirical settings. The Z component is clipped to the median
  ±5 planes, corresponding to ±1.575, ±5, and ±7.5 µm at the three steps.
  A field that fails to reduce normalized fiducial-image MSE falls back to
  identity. This criterion concerns image alignment. It gives no
  mathematical guarantee of improving downstream F1. The standard test
  nevertheless compares rounded F1 with affine-only and requires SOFIMA
  to match or exceed it. The actual scores were equal in this matrix.
  [SOFIMA configuration](../src/ist3d/utils/sofima_registration.py#L85)
  · [Acceptance criterion](../src/ist3d/utils/sofima_registration.py#L760)
  · [Integration assertion](../tests/test_simulation_example_pipeline.py#L1320)
- **Feature prediction moved before geometric resampling.** In v0.7.5
  U-FISH saw the registered intensities. Since `412413b`, U-FISH sees native
  intensities and decoding warps the predictions and readouts together.
  A nonlinear predictor can respond differently in the two orderings.
  The current default explicitly names `simfish`. The old code delegated
  weight selection to U-FISH. The 7 × 5 × 5 pixel spot summary window is
  inherited, now clipped at image edges. [Prediction and spot windows](../src/ist3d/DataRegistration.py#L1171)
  · [Decode warp](../src/ist3d/utils/decode_warping.py#L373)
- **Global placement and persistence.** The 3 × 6 × 6 MVS binning and
  two-decimal global-affine rounding follow the v0.7.5 qi2lab example.
  A two-decimal round on a translation gives at most 0.005 µm error per
  component. If a caller selects a transform with a rotation or scale,
  the same rounding applies to its dimensionless coefficients. The
  dedicated single-tile simulator's zero global origin is also inherited.
  The native matrix uses the recorded stage origin and matches truth in
  that same frame. The acquisition Scene registers round 1 to world and
  keeps subsequent rounds in distinct frames. The fused products use an
  axis-aligned grid. [Global configuration](../src/ist3d/DataRegistration.py#L49)
  · [Scene construction](../src/ist3d/storage/ome.py#L124)

## Decoding and normalization

| Finding | Evidence and effect |
| --- | --- |
| **Component and magnitude thresholds changed independently of distance.** | v0.7.5's public final decoder used a two-pixel minimum, an extraction cap of 1,000 pixels and a 0.9 magnitude floor. The current general CLI uses 7 pixels in 2D, 16 in 3D, and a 1.5 magnitude floor in 3D. The cap changed to 500 in `c824ecc`. Both CLIs use 0.7 or 0.2 in 2D according to which of 3× or 5× a fixed 0.315 µm reference is nearer. This is an empirical lookup, independent of the experiment's actual NA or emission spectrum. The simulation matrix uses explicit spot areas of 28, 7, and 7 pixels and magnitude floors of 0.9, 0.7, and 0.2. [Native CLI defaults](../src/ist3d/cli/qi2lab_microscopes/pixeldecode.py#L22) · [Component cap](../src/ist3d/decoding/_iterative.py) |
| **Distance used for component quality changed from mean to minimum.** | v0.7.5 used mean distance in filtering and duplicate selection. `b9f249d` switched to the smallest voxel distance. This can prefer a spot with one close pixel over one with better average agreement. Restoring the 0.5176 acceptance gates leaves this later ranking statistic in effect. [Component statistic](../src/ist3d/decoding/_iterative.py) · [Duplicate ranking](../src/ist3d/PixelDecoder.py) |
| **Default normalization can depend on segmentation.** | `8962fe4` makes `cells` the default normalization population. With outlines present, only their pixels or contained features contribute. Without segmentation it uses all features. The fiducial signal screen can further restrict the sampled tiles. The 10th and 90th percentile cuts in initial normalization are inherited. The simulation matrix and 4T1 adapter use three rounds, while the general CLI still fits five. Final decode applies learned vectors whether chromatic fitting is enabled or the existing correction is reused. [Normalization population](../src/ist3d/decoding/_iterative.py) · [Three-round matrix](../tests/test_simulation_example_pipeline.py#L39) · [General CLI fit](../src/ist3d/cli/qi2lab_microscopes/pixeldecode.py#L461) |
| **Saved vectors lack matching settings provenance.** | The iterative profile records codebook, excluded genes, and feature population. Loading validates codebook, population, and vector dimensions. It does not validate the fit cutoff, active readout revision, area, or chromatic calibration. A cached vector set from the larger cutoffs can pass these checks. The corrected reruns used fresh profiles, and the separate saved-profile tests reopened their own perturbed datastore. [Profile metadata](../src/ist3d/decoding/_iterative.py) · [Profile loading](../src/ist3d/decoding/_iterative.py) |
| **Chromatic fitting introduces empirical bounds.** | The RNA optimizer drops the lowest weighted-centroid quartile, uses a bounded lateral scale of 0.85–1.05 and shear of 0.08, and supports only a lateral affine in 2D. Its 3D axial fit and outlier cutoffs use voxel-spacing-derived bounds. These settings arrived after v0.7.5 and can reject physically real corrections outside the chosen range. Applied corrections are cumulative and matched by channel or emission wavelength. Eligibility is limited to the two RNA-optimizer estimator labels, so standalone bead-fit metadata alone gives identity in this decoding path. [Current RNA fit configuration](../src/ist3d/utils/chromatic.py) · [Chromatic selection](../src/ist3d/utils/decode_warping.py#L121) |
| **Four on-bits are assumed.** | The active MERFISH decoder excludes one-bit rows and takes exactly four on-bit indices when extracting features. The extraction code comments refer to codebook validation, yet entry validation only removes one-bit rows. A non-HW4 row can be accepted and produce invalid foreground or background statistics. The old MERFISH path also assumed HW4 for features and had a separate smFISH mode. The tested codebooks are HW4/HD4. [Codebook loading](../src/ist3d/decoding/_iterative.py) · [Feature extraction](../src/ist3d/decoding/_iterative.py) |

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
  answer different questions. [Blank-fraction calculation](../src/ist3d/PixelDecoder.py)
  · [No-blank behavior](../src/ist3d/PixelDecoder.py)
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
  making that difference relevant at overlaps. [Within-tile collapse](../src/ist3d/PixelDecoder.py)
  · [Fresh filtering](../src/ist3d/PixelDecoder.py)
  · [Refiltering](../src/ist3d/PixelDecoder.py)
- **All rows entered the scorer in these 30 runs.** The scorer includes the
  full sampled Z support, aligns voxel centers and compares physical
  coordinates, with a spherical radius of 1.0, 1.0, or 1.5 µm. Its general
  simulator wrapper still excludes coordinates outside the first tile's
  axial support. I independently matched the number of ground-truth rows
  to TP + FN and the number of filtered output rows to TP + FP for every
  native run. [Coordinate mapping and bounds](../src/ist3d/cli/statphysbio_simulation/calculate_F1.py#L65)
- **Closest-first matching is inherited and can leave valid pairs unused.**
  The one-to-one matcher has used greedy distance ordering since
  `4b03b7a` in September 2025. I compared it with a maximum-cardinality
  matching of the same same-gene edges. Only uniform 1.5 µm with chromatic
  aberration changed, by one true positive in each registration mode and
  the saved-fit case. On those rows the alternate F1 would be 0.9610
  instead of the reported 0.9601. The reported matrix uses the established
  matcher. [Matcher](../src/ist3d/utils/metrics.py#L93)

## Experimental comparison

The current MERMAKE arm uses native Wiener and drift estimation followed by
ist3d decoding. Serval uses its own caller. The six native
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
pseudo-bulk counts. [Standard correlation CLI](../src/ist3d/cli/qi2lab_microscopes/bulkseq_correlation.py#L277)

The installed `sim-buildfigure` entry point currently invokes the F1
command. The figure implementation lives in its own module.
[Entry point](../pyproject.toml#L168) · [Figure implementation](../src/ist3d/cli/statphysbio_simulation/build_figure.py)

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

## CoSiD implementation audit — 2026-11-26

Reviewed the CoSiD changes relative to the preprocessing baseline at
`20a8db8`, using the v0.7.5 and May 2025 implementations as the coding
style reference. This pass separates required scientific/GPU operations
from avoidable state, wrappers, and duplicated settings.

| Processing step | Audit finding and disposition |
| --- | --- |
| Conversion and preprocessing | CoSiD uses the existing datastore, camera correction, illumination estimation, RLGC, and rigid registration. The upstream U-FISH default is now the official generic model. Resumption reuses current RLGC products and complete fiducial registrations. This cleanup adds no per-array model metadata or datastore schema. |
| Masking and warping | Readout intensity is retained only where the native U-FISH prediction exceeds 0.05. There is no multiplication by the prediction or low-pass filter. The existing physical round, chromatic, and SOFIMA transforms are applied through the shared GPU warp functions. |
| Histogram and cosine fit | The positive-bin histogram, prescaling quantile, training area, magnitude gates, and regularization defaults are unchanged. The tissue analysis identified that Serval's implementation weights its penalties by the represented codewords and readouts rather than the training-pixel count in the published equation. The GPU decoder now uses the published pixel-count weighting. Projected BFGS backtracking falls back to the gradient until no distinct trial is representable; numerical reductions remain on CuPy. Convergence retains the original assignment-stability and solver-tolerance checks; transient selection hashes and detailed optimizer diagnostics are no longer saved for every iteration. Scaling vectors, sample counts, and convergence indicators remain available for the existing comparison analyses. |
| Chromatic fit | The native U-FISH spot table provides peak candidates, and masked intensities give subpixel weighted centers. Existing physical-frame maps locate corresponding peaks. GPU RANSAC retains its shared radial XY scale and ZYX translation model; the sample and refinement steps now use a single affine-fitting calculation and reuse the homogeneous source coordinates. The minimum-pair setting is read from the existing configuration instead of passing it twice. The CPU bead-calibration method is unchanged. |
| GPU allocation | Persistent workers, tile affinity, registered-image caching, and host-buffer fallback are retained because they avoid repeated CUDA initialization, image warping, and allocation failures. They use the existing worker launch and CuPy memory-budget/cleanup patterns. A second CPU decoder was not introduced. |
| Pixel decode and extraction | One unit-normalized codebook, the established distance cutoff, learned divisors, and GPU connected components are used. Final 2D and 3D component defaults remain seven and sixteen pixels/voxels. Removed duplicate decode-mode state and reused the crop-coordinate helper. Distance, magnitude, component, and world-coordinate calculations are unchanged. |
| Collapse and filtering | Within-tile and overlap collapse precede blank-fraction filtering. The three-pixel lateral default and 5% estimated gross misidentification target are unchanged. The filter now accumulates counts grouped by histogram-bin blank fraction instead of rescanning transcripts at each threshold. Its existing selection rule, unreachable-target fallback, diagnostics, and output columns are preserved. Removed the classifier, its selector and validation, and the direct scikit-learn dependency. |
| Datastore and CLI | The existing normalization JSON stores the two vectors and fit settings once per decode run. Named runs avoid copying the preprocessed datastore. Both decoder CLIs expose only the chromatic on/off switch; the full fitting configuration remains available through the Python API. Blank-fraction filtering is the only filter. All changed functions and configuration fields have parameter documentation. |

`PixelDecoder.py` decreased from 5,041 lines in the preprocessing baseline
to 2,466 lines (v0.7.5 had 2,620 lines). The blank-fraction method decreased
from 456 to 210 lines. The classifier and its FDR calculation were removed.
Scikit-learn remains available through U-FISH's own requirements; joblib
is still used by native fusion. Existing transcript measurement columns
and the persistent multi-GPU session are retained.

Verification: the model switch and native resume passed 13 unit and four
GPU integration cases. The final CoSiD cleanup passed 68 unit and integration
cases. Re-filtering the saved calls from all twelve simulation conditions
and the four 4T1 cosine conditions at the full distance cutoff produced
identical retained tables, histogram counts, thresholds, and filter
diagnostics. No published simulation images were reprocessed or decoded
for this filter verification.

## Implementation and API reuse audit (2026-12-02)

Reviewed the unified decoders and segmentation-source implementation against
v0.7.5, the May 2025 revisions, and the current Ruff configuration.

- Native round, bit, and optical-channel image selectors now share identifier
  validation, paths, image I/O, and derived-image validity checks. Dedicated
  morphology channels use the same API and readout deconvolution as barcode
  channels, without U-FISH or additional codebook bits.
- Native and Zhuang conversion share optical-channel illumination sampling,
  BaSiC estimation, and application. The 4T1 converter reuses the sampling
  and estimation routines while reading camera-corrected samples directly
  from its TIFFs, avoiding an additional datastore write.
- Both decoders share registered readout loading and the decoding entry-point
  implementation. Iterative weighting, CoSiD masking, normalization,
  magnitudes, distance cutoffs, and chromatic and registration conventions
  remain unchanged.
- Axial duplicate collapse uses SciPy connected components with the existing
  graph edges, distance ranking, and index tie-breaking.
- Retained the Scene-update coordinator and TensorStore-backed MVS adapter:
  the installed yaozarrs API lacks a batched Scene update operation, and MVS
  requires a lazy adapter for sharded native arrays. No upstream library or
  dependency configuration was modified.

The library lost 1,308 lines, including 1,072 nonblank, noncomment,
nondocstring lines. The examples lost another 95 lines. Tests share the
acquisition and CUDA fixtures, use actual datastore operations, and retain
fault injection only where needed. Documentation covers every named function
parameter and configuration dataclass field.

Validation: Ruff and the parameter-documentation audit passed. The complete
CPU suite passed (511 tests; 190 GPU cases deselected). A real 4T1 tissue FOV
retained bitwise-identical round-one corrected pixels under the new selector;
all three round-nine volumes, both stain roles, wavelengths, stage transforms,
and the 16-bit codebook were verified after storage and reopening.

The original and SciPy duplicate-collapse implementations produced identical
retained rows on both complete, unfiltered 4T1 tissue transcript tables.
For 6,200,549 iterative calls, collapse time decreased from 61.0 to 16.0 s;
for 6,431,493 CoSiD calls, from 67.4 to 12.6 s. The inputs and outputs were
CPU tables, so no additional GPU dependency was introduced.

The GPU-isolation review confirmed that worker startup, physical device
assignment, local device-zero convention, tile scheduling, and memory budgets
were unchanged by the audit. Four CPU tests of actual spawned-worker masks
passed. The existing integration cases now cover one and two GPUs for both
normalization/decoding strategies and preprocessing, including the auxiliary
channels. CUDA isolation tests verify both frameworks see one device and
check its PCI identity. The 35 selected GPU cases are queued before tissue
regeneration; the seven two-GPU cases require hardware not installed locally.
The existing physical-index convention is unchanged: workers use devices
0 through N-1 rather than remapping an arbitrary parent CUDA mask.

## Second API and implementation audit (2026-12-02)

- Removed the unused simulation `hot_pixel_image_path` argument and the
  inactive RLGC `safe_mode` argument. Subsequent options are keyword-only
  to avoid silently reinterpreting positional arguments. Native hot-pixel
  correction and RLGC stopping behavior are unchanged.
- Shared acquisition shape correction, camera correction, optical-channel
  image storage, normalization tile selection, and iterative normalization
  vector validation. Retained each decoder's sampling, masks, and numerical
  calculations, and the existing simulation PSF normalization.
- Read acquisition associations directly from Scene metadata and reused the
  validated Scene transform models. Removed duplicate acquisition metadata
  from newly written image arrays and consolidated transform publication.
- Unified the viewer's transcript indexing, boundary geometry, table cache,
  and preferred Cellpose boundary loading.
- Replaced the custom fused-image maximum reduction with TensorStore's
  downsample operation. The TIFF export reuses the saved projection rather
  than reading the fused volume again.

The second pass removed 662 library lines, including 426 nonblank,
noncomment, nondocstring lines. Ruff and the documentation audit passed
(all 3,021 named parameters and dataclass fields documented). The 379
targeted CPU unit and integration cases passed. An actual simulation
conversion retained identical pixels in all 24 volumes, PSFs, stage
transforms, channel associations, and spacing. The maximum projection of
the saved 4T1 fused volume was bitwise identical.

Seventeen GPU scheduling, device assignment, memory-budget, and processing
functions were unchanged. The worker implementation, chromatic calibration,
decoder mathematics, and dependency configuration were not changed.
The remaining tests requiring CUDA, including the installed MVS memory
cleanup path, are deferred until the ongoing Zhuang job releases the GPU.

## CoSiD memory cleanup (2026-12-05)

The Zhuang final normalization was killed by systemd-oomd during its third
iteration (63.8 GiB service peak, host memory pressure; no CUDA allocation
error or imposed RAM limit). The original anonymous/file-cache split was
not retained after termination.

A native nine-FOV chromatic pass reproduced GPU cache exhaustion and host
fallback. Process RSS peaked at 8.4 GiB, retained 5.6 GiB at the stage end,
and decreased to 2.4 GiB after the existing full cleanup. On one real FOV,
GPU and host-fallback chromatic correspondences were bitwise identical.
Ordinary warp invalidation left 836 MiB of unused pinned host buffers and
3.5 GiB of unused device allocations, released by full cleanup.

Warp invalidation and allocation retries now reuse full cleanup. The fit
streams assigned images if their registered volumes cannot fit within the
existing physical-device budget, rather than filling and repeatedly
evicting the cache. Twenty Zhuang volumes require 48.1 GiB before scratch
arrays. Small fitting sets retain their cache. Device isolation, allocation
budgets, normalization, thresholds, and chromatic calculations are unchanged.

Real GPU integration tests covered streaming, host fallback, pool release,
normalization, and chromatic correction. Nine targeted unified-branch tests
and 24 segmentation-branch tests passed; three multi-GPU cases were skipped
on the single-GPU workstation. Full-scale validation is ongoing; the
original service's entire memory peak cannot be attributed to the measured
cleanup gap alone.
