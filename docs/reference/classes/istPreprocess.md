# istPreprocess

Pass a calibrated [istDatastore](istDatastore.md) to
`ist3d.istPreprocess(datastore)`. Call `register_all_tiles()` to process
the acquisition. Set `global_registration=True` at construction to also
register first-round tiles and fuse their fiducials. See the
[preprocessing examples](../../api.md#preprocessing) for the complete
`ist3d-preprocess` settings and the individual processing stages.

::: ist3d.istPreprocess
    options:
      show_root_heading: true
      filters: ["!^_"]

## Global registration settings

::: ist3d.preprocess.GlobalRegistrationConfig
    options:
      show_root_heading: true
      filters: ["!^_"]

## Image measurements

::: ist3d.preprocess.readout_spots

::: ist3d.preprocess.max_projection_from_fused_array
