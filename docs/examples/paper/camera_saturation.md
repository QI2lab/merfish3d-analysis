# Camera saturation in FISHsim

The [paper configuration for scenario 4](https://github.com/Roth-Lab/serval-fishsim-smk/blob/0ef6d604e3a70c28038f8629119f8a007561ce56/config/runs/paper/scenario4.yaml) combines low spot contrast with high background. In round 6, the peak background of one cell is 5,000 / 0.2 = 25,000 photons per pixel. Overlapping cell profiles, the global background and the emitter signal contribute to the same pixel.

## Simulator correction

The [pinned simulator](https://github.com/Roth-Lab/FISHsim/blob/c0d2096e40cc57acc3223d66cd9f65ff1c49a050/fishsim/simulate.py#L158-L218) limits individual emitter draws. The total charge at a pixel can still exceed the full well. The [TIFF writer](https://github.com/Roth-Lab/FISHsim/blob/c0d2096e40cc57acc3223d66cd9f65ff1c49a050/fishsim/run.py#L63-L82) casts the result directly to `uint16`, so a bright pixel can wrap to a small value.

The example applies `fishsim.patch` to an isolated copy of FISHsim. It uses two physical limits, as distinguished in [EMVA 1288, section 2.7](https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf#page=11).

1. Limit the total collected charge to the configured 80,000 electrons per pixel after shot noise and before read noise.
2. Apply the existing read noise, gain of 1.33 electrons/ADU and bias of 100 ADU. Clip the digital output to 0–65,535 ADU before converting to `uint16`.

A full well corresponds to about 60,250 ADU before read noise. The simulator keeps the original random draws and in-range quantization. The patch also exports each emitter's actual on-bits for spot labels.

## Scenario 4 verification

The unpatched replay reproduced all 16 TIFF planes for both seeds exactly. The corrected replay changed only pixels above full well and preserved the emitter tables' original columns.

| Seed | Pixels above full well | Wrapped pixels before correction | Wrapped pixels after correction |
| ---: | ---: | ---: | ---: |
| 0 | 1,209 | 0 | 0 |
| 1 | 3,833 | 140 | 0 |

At zero-based row 821, column 14 of seed 1, bit 11, the simulated charge was 89,098 electrons. The original 67,091 ADU wrapped to 1,555 ADU. The corrected TIFF recorded 60,250 ADU.

ist3d keeps camera-corrected images and saved RLGC readouts in `uint16`. Its conversion to electron counts still saturates at 65,535 electrons. On seed 1, bit 11, the simulator correction changed 140 pixels entering RLGC. With the same stopping rule, RLGC stopped at 32 iterations instead of 106.

Regenerate the TIFFs and downstream images from the same seeds when applying the patch. The saved low ADU values alone cannot identify which pixels wrapped.
