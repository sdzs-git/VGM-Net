# Changelog

## 1.0.0-rc.2 - 2026-08-11

- Added the pretrained 12-feature GM-Net checkpoint and fitted scaler.
- Unified VGM-Net and GM-Net behind one CSV command and Python API.
- Added automatic per-row routing: `GIMVTEC > 0` selects VGM-Net and
  `GIMVTEC <= 0` selects GM-Net.
- Ensured nonpositive routing sentinels are excluded from GM-Net features and
  are never passed to VGM-Net.
- Added mixed-mode, zero-value, negative-value, artifact-integrity, and
  inference-regression tests.
- Updated the example, model card, and English and Chinese documentation for
  the unified workflow.

## 1.0.0-rc.1 - 2026-08-10

- Added a dedicated CSV-to-five-parameter inference command.
- Added strict input-schema and physical-range validation.
- Automated construction of the 13 training-time model features.
- Packaged the final VGM-Net state dictionary and fitted scalers.
- Added a Python API, reproducible example, model card, and smoke tests.
- Removed GM-Net, training code, split indices, test arrays, figures, and
  peer-review-only notes from the public inference scope.
- Reduced software authorship metadata to Qingxue Wang and Mengjie Wu.
