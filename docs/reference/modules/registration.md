# Image Registration Module

## Local registration and image warping

Within each tile, ist3d aligns later rounds to the first round. cuCIM estimates
the lateral shift from maximum-Z projections and the residual ZYX shift from
the overlapping volume. Both stages use tenth-pixel precision.

The GPU follows multiview-stitcher's shift selection for finite images. It
rescales each image to [0, 1] and reuses the same Fourier transforms for
phase-normalized and unnormalized estimates. It tests both signs and periodic
alternatives on each axis, requiring at least 10% overlap. The shift with the
highest structural similarity (SSIM) wins. SSIM compares the full reference
grid with the linearly interpolated moving image, filling uncovered pixels
with zeros.

The stored affine maps reference coordinates to positions in the moving
round. Image warping and spot decoding sample the same patch-centered SOFIMA
field. Multiview-stitcher handles global tile registration and fusion. It uses
Spearman correlation to rate the selected links between tiles.

::: ist3d.utils.local_registration

## SOFIMA deformable registration

::: ist3d.utils.sofima_registration
