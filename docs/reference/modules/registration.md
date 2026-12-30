# Image Registration Module

## Local registration and image warping

Within each tile, ist3d aligns later rounds to the first round. cuCIM estimates
the lateral shift from maximum-Z projections and the residual ZYX shift from
the overlapping volume. Each stage reuses the same GPU Fourier transforms
for phase-normalized and unnormalized estimates. The shift with the highest
overlap-weighted correlation in real space wins, including zero displacement.

The stored affine maps reference coordinates to positions in the moving
round. Image warping and spot decoding sample the same patch-centered SOFIMA
field. Global registration and fusion of overlapping tiles use multiview-stitcher.

::: ist3d.utils.local_registration

## SOFIMA deformable registration

::: ist3d.utils.sofima_registration
