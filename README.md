# VGM-Net

VGM-Net is a pretrained VTEC-guided grouped multi-task neural network for
inferring five alpha-Chapman ionospheric electron-density profile parameters:
`NmF2`, `hmF2`, `H0`, `a1`, and `a2`.

> **Release status:** `v1.0.0-rc.1` is a public-release candidate. The
> scientific model and inference workflow are complete, but the two authors
> must approve an open-source license before this repository is made public.

This repository is intentionally inference-only. It contains the final
VGM-Net checkpoint, its fitted scalers, input validation, feature engineering,
a command-line interface, a Python API, and a reproducible example. It does
not contain training data, training/test split indices, or the GM-Net research
baseline.

## Quick start

Python 3.10 or later is recommended.
The release has been tested with PyTorch 2.9.1 on CPU.

```bash
cd VGM-Net

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python predict.py \
  --input examples/example_input.csv \
  --output predictions.csv
```

The output has one row per input row and five columns:

```text
NmF2,hmF2,H0,a1,a2
```

To install the reusable command and Python package:

```bash
python -m pip install -e .
vgmnet-predict \
  --input examples/example_input.csv \
  --output predictions.csv
```

Use `--device cuda` for an available CUDA device or leave the default
`--device auto`. The included network is small enough for ordinary CPU
inference.

## Input schema

The input is a UTF-8 CSV with exactly one observation per row. These eight
columns are required; any additional columns are ignored.

| Column | Unit/format | Meaning |
| --- | --- | --- |
| `UT_DateTime` | ISO 8601 UTC | Observation time; a missing offset is interpreted as UTC |
| `edmaxlat` | degrees | Geographic latitude, from -90 to 90 |
| `edmaxlon` | degrees east | Geographic longitude, from -180 to 180 |
| `Mlat` | degrees | IGRF magnetic latitude, from -90 to 90 |
| `Mlon` | degrees east | IGRF magnetic longitude, from -180 to 180 |
| `F10.7` | sfu | F10.7 solar radio flux, greater than 0 and less than 400 |
| `Kp` | index | Planetary Kp index, from 0 to 9 |
| `GIMVTEC` | TECU | Interpolated GIM vertical TEC, greater than 0 |

VGM-Net does **not** expect users to supply its 13 internal features. The
software derives them in the original training order:

```text
DOY_sin, DOY_cos, LT_sin, LT_cos,
edmaxlat, edmaxlon_sin, edmaxlon_cos,
Mlat, Mlon_sin, Mlon_cos, F10.7, Kp, GIMVTEC
```

Local time is calculated as
`(UTC hour + edmaxlon / 15) mod 24`. Day of year, local time, geographic
longitude, and magnetic longitude are then cyclically encoded exactly as in
model training.

See [examples/example_input.csv](examples/example_input.csv) and the matching
[examples/expected_output.csv](examples/expected_output.csv).

## Output schema

| Column | Unit | Meaning |
| --- | --- | --- |
| `NmF2` | electrons cm^-3 | F2-layer peak electron density |
| `hmF2` | km | F2-layer peak height |
| `H0` | km | Scale height at `hmF2` |
| `a1` | dimensionless | Topside scale-height variation rate |
| `a2` | dimensionless | Bottomside scale-height variation rate |

Rows are never reordered. Use `--include-input` if the output should also
contain the eight original input columns.

## Python API

```python
import pandas as pd

from vgmnet.predictor import VGMNetPredictor

inputs = pd.read_csv("examples/example_input.csv")
predictor = VGMNetPredictor(device="auto")
outputs = predictor.predict_dataframe(inputs)
print(outputs)
```

## Packaged model

- Architecture: shared MLP encoder with peak and shape branches
- Internal inputs: 13 standardized features
- Outputs: five standardized multi-task predictions, transformed back to
  physical units
- Checkpoint SHA-256:
  `f3e7d480936db43abc6510229648c7d566d825c1592f2eefb22bd01381bec7e8`
- Model loading uses PyTorch's restricted `weights_only=True` mode

Final held-out test metrics archived with the manuscript model are:

| Parameter | RMSE | Pearson R |
| --- | ---: | ---: |
| `NmF2` | 103347.60 electrons cm^-3 | 0.9741 |
| `hmF2` | 17.3818 km | 0.9290 |
| `H0` | 7.5360 km | 0.8524 |
| `a1` | 0.03190 | 0.6794 |
| `a2` | 0.14793 | 0.6483 |

These figures come from the fixed random test split used for the associated
manuscript and should not be interpreted as performance guarantees for every
location, time, data source, or space-weather condition.

## Scope and limitations

- This release performs pretrained inference; it is not a raw-data processing
  or model-training repository.
- Users must obtain or compute magnetic coordinates, F10.7, Kp, and GIM VTEC.
- Predictions outside the training distribution may be unreliable. The input
  checks only enforce basic physical and formatting constraints.
- The software does not estimate predictive uncertainty.
- It is research software and is not intended as an operational safety or
  navigation product.

Further provenance and limitations are documented in
[MODEL_CARD.md](MODEL_CARD.md).

## Tests

```bash
python -m unittest discover -s tests -v
```

## Citation

Citation metadata is provided in [CITATION.cff](CITATION.cff). The associated
manuscript is under peer review; its final bibliographic record and DOI should
be added after acceptance.

## Authors

- Qingxue Wang
- Mengjie Wu

## License

No open-source license has yet been approved for this release candidate. Do
not publish this repository as “open source” until `LICENSE` is replaced by
the license agreed by both authors and, where required, their institution.
