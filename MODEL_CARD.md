# VGM-Net/GM-Net model card

## Model overview

This release packages two grouped multi-task multilayer perceptrons behind one
inference interface. Both use a shared encoder followed by a peak-parameter
branch (`NmF2`, `hmF2`, `H0`) and a profile-shape branch (`a1`, `a2`). They
differ only in whether interpolated GIM VTEC is part of the trained input.

| Item | VGM-Net | GM-Net |
| --- | --- | --- |
| Software version | `1.0.0-rc.2` | `1.0.0-rc.2` |
| Role | VTEC-guided manuscript model | No-VTEC manuscript model |
| Routing condition | `GIMVTEC > 0` | `GIMVTEC <= 0` |
| Internal feature count | 13 | 12 |
| Output count | 5 | 5 |
| Training split seed | 2025 | 2025 |
| Checkpoint SHA-256 | `f3e7d480936db43abc6510229648c7d566d825c1592f2eefb22bd01381bec7e8` | `9a2ff0cb1be8aaadc0ae67695ab08d9d23507364e8bd272325c88d7738bd2f46` |

## Routing semantics

`GIMVTEC` is a required numeric field in the unified input schema:

- a positive value is treated as an available physical GIM VTEC observation
  and selects VGM-Net;
- zero or a negative value is a sentinel meaning VTEC is unavailable and
  selects GM-Net.

For GM-Net rows, the sentinel is removed before standardization. It is not a
zero-filled physical input. Mixed-mode tables are separated by row, processed
with the appropriate checkpoint and scaler, and restored to their original
order. Missing, nonnumeric, infinite, or `NaN` routing values are rejected.

## Intended use

The software is intended for research inference of five alpha-Chapman profile
parameters from prepared observation tables containing UTC time, geographic
and magnetic position, F10.7, and Kp. It can use VGM-Net when interpolated GIM
VTEC is available and fall back to GM-Net when it is not.

It may support reproducibility studies, sensitivity analysis, comparison with
other empirical models, and electron-density profile reconstruction when used
with the associated alpha-Chapman equation.

## Out-of-scope use

The models are not intended to replace validated operational ionospheric
products, safety-critical navigation systems, or expert quality control. The
software does not download, interpolate, or validate external drivers and
must not be described as a raw-observation-to-profile pipeline.

## Training and evaluation data

Both models were trained on the same processed radio-occultation profile
records and F10.7/Kp drivers used in the associated manuscript; VGM-Net also
used the aligned GIM VTEC field. Complete training records are not
redistributed in this inference repository.

The archived split contains 1,782,097 training, 381,879 validation, and
381,879 test samples. Metrics in the main README come from the manuscript's
fixed random split with seed 2025. Random-split metrics can be optimistic when
nearby times or related observations occur across splits; users should perform
independent temporal and spatial validation for their application.

## Preprocessing

The unified predictor:

1. validates the eight-column public input schema and parses time as UTC;
2. interprets `GIMVTEC > 0` as VGM-Net and `GIMVTEC <= 0` as GM-Net;
3. computes day of year and local solar time;
4. cyclically encodes day of year, local time, geographic longitude, and
   magnetic longitude;
5. constructs the 12 common features and appends GIM VTEC only for VGM-Net;
6. applies the scaler fitted for the selected model;
7. reverses target standardization and exponentiates the `NmF2` log-space
   output;
8. enforces positive `NmF2`, `hmF2`, and `H0`, and clips `a1` and `a2` to
   `[-1, 1]`, matching manuscript-model evaluation;
9. returns predictions in the original input row order.

## Known limitations

- Basic input-range checks are not a substitute for distribution-shift
  detection.
- GM-Net does not reconstruct or estimate the missing VTEC input; it is a
  separately trained 12-feature model and has lower archived `NmF2`
  performance than VGM-Net.
- Prediction uncertainty is not supplied.
- The accuracy of magnetic coordinates and external indices directly affects
  the result.
- The models may not generalize to epochs, regions, solar conditions, or data
  products poorly represented during training.
- Parameter-level metrics do not alone establish full-profile accuracy for
  every altitude.

## Artifact integrity and security

Both checkpoints are PyTorch state dictionaries rather than serialized model
objects. The loader uses `torch.load(..., weights_only=True)`, verifies each
SHA-256 digest, and requires the state-dictionary keys and tensor shapes to
match the recorded architecture. Users should obtain releases only from a
repository or archive controlled by the authors.

## Citation and contact

Use the metadata in `CITATION.cff`. Issue reporting and contact information
may be added after the public repository URL and release license are fixed.
