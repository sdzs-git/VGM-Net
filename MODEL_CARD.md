# VGM-Net model card

## Model overview

VGM-Net is a VTEC-guided grouped multi-task multilayer perceptron. A shared
encoder feeds a peak-parameter branch (`NmF2`, `hmF2`, `H0`) and a
profile-shape branch (`a1`, `a2`). The released checkpoint has 334,218 learned
scalar parameters, including the training-only task weights.

| Item | Value |
| --- | --- |
| Software version | `1.0.0-rc.1` |
| Checkpoint role | Final manuscript VGM-Net model |
| Checkpoint date | 2026-05-29 |
| Internal feature count | 13 |
| Output count | 5 |
| Training split seed | 2025 |
| Checkpoint SHA-256 | `f3e7d480936db43abc6510229648c7d566d825c1592f2eefb22bd01381bec7e8` |

## Intended use

The model is intended for research inference of five alpha-Chapman profile
parameters from a prepared observation table containing UTC time, geographic
and magnetic position, F10.7, Kp, and interpolated GIM VTEC.

It may support reproducibility studies, sensitivity analysis, comparison with
other empirical models, and electron-density profile reconstruction when used
with the associated alpha-Chapman equation.

## Out-of-scope use

The model is not intended to replace validated operational ionospheric
products, safety-critical navigation systems, or expert quality control. It
does not download, interpolate, or validate external drivers. It must not be
described as a raw observation-to-profile pipeline.

## Training and evaluation data

The model was trained on the processed radio-occultation profile records and
external GIM/F10.7/Kp drivers used in the associated manuscript. The complete
training records are not redistributed in this inference repository.

The archived split contains 1,782,097 training, 381,879 validation, and
381,879 test samples. The test results in the main README come from a random
split with seed 2025. Random-split metrics can be optimistic when nearby times
or related observations occur across splits; users should perform independent
temporal and spatial validation for their application.

## Preprocessing

The predictor:

1. parses `UT_DateTime` as UTC;
2. computes day of year and local solar time;
3. cyclically encodes day of year, local time, geographic longitude, and
   magnetic longitude;
4. orders the 13 features exactly as recorded in `scalers.json`;
5. applies the training-set feature mean and standard deviation;
6. reverses target standardization and exponentiates the `NmF2` log-space
   output;
7. enforces positive `NmF2`, `hmF2`, and `H0`, and clips `a1` and `a2` to
   `[-1, 1]`, matching manuscript-model evaluation.

## Known limitations

- Basic input-range checks are not a substitute for distribution-shift
  detection.
- Prediction uncertainty is not supplied.
- The accuracy of magnetic coordinates and external indices directly affects
  the result.
- The model may not generalize to epochs, regions, solar conditions, or data
  products poorly represented during training.
- Metrics are parameter-level and do not alone establish full-profile accuracy
  for every altitude.

## Artifact integrity and security

The packaged checkpoint is a PyTorch state dictionary, not a serialized model
object. The loader uses `torch.load(..., weights_only=True)` and verifies that
the state-dictionary keys and tensor shapes match the recorded architecture.
Users should still obtain releases only from a repository or archive controlled
by the authors and compare the SHA-256 digest above.

## Citation and contact

Use the metadata in `CITATION.cff`. Issue reporting and contact information may
be added to the GitHub repository after the public repository URL is fixed.
