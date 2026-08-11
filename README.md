# VGM-Net

VGM-Net is a unified pretrained inference program for five alpha-Chapman
ionospheric electron-density profile parameters: `NmF2`, `hmF2`, `H0`, `a1`,
and `a2`. A single `GIMVTEC` input controls which released model is used for
each row:

| `GIMVTEC` value | Model | Internal inputs |
| --- | --- | ---: |
| `> 0` | VGM-Net (VTEC-guided) | 13 features, including GIM VTEC |
| `<= 0` | GM-Net (no VTEC) | 12 features; the sentinel is excluded |

This is model selection, not zero-filling: a nonpositive `GIMVTEC` value is
never standardized or passed to VGM-Net.

> **Release status:** `v1.0.0-rc.2` is a public-release candidate. Both
> pretrained models, their fitted scalers, automatic routing, tests, and
> examples are complete. The two authors must approve an open-source license
> before this repository is made public.

The repository is intentionally inference-only. It does not contain training
data, training code, split indices, test arrays, or upstream raw-data
processing.

## Quick start

Python 3.10 or later is recommended. The release has been tested with PyTorch
2.9.1 on CPU.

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

The bundled example intentionally contains one positive, one zero, and one
negative `GIMVTEC` value. The command reports how many rows used each model
and writes five output columns:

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
`--device auto`. Both included networks are small enough for ordinary CPU
inference.

## Input schema and automatic routing

The input is a UTF-8 CSV with one observation per row. These eight columns are
required; additional columns are ignored.

| Column | Unit/format | Meaning |
| --- | --- | --- |
| `UT_DateTime` | ISO 8601 UTC | Observation time; a missing offset is interpreted as UTC |
| `edmaxlat` | degrees | Geographic latitude, from -90 to 90 |
| `edmaxlon` | degrees east | Geographic longitude, from -180 to 180 |
| `Mlat` | degrees | IGRF magnetic latitude, from -90 to 90 |
| `Mlon` | degrees east | IGRF magnetic longitude, from -180 to 180 |
| `F10.7` | sfu | F10.7 solar radio flux, greater than 0 and less than 400 |
| `Kp` | index | Planetary Kp index, from 0 to 9 |
| `GIMVTEC` | TECU or routing sentinel | Positive GIM VTEC selects VGM-Net; zero or a negative value selects GM-Net |

`GIMVTEC` must always be present and numeric because it is the routing field.
For a row without available VTEC, use `0` or a negative value. Missing values,
`NaN`, and nonnumeric text are rejected rather than guessed.

The software derives the 12 common features in the original training order:

```text
DOY_sin, DOY_cos, LT_sin, LT_cos,
edmaxlat, edmaxlon_sin, edmaxlon_cos,
Mlat, Mlon_sin, Mlon_cos, F10.7, Kp
```

For VGM-Net rows, `GIMVTEC` is appended as the 13th feature. For GM-Net rows,
it is excluded. Local time is calculated as
`(UTC hour + edmaxlon / 15) mod 24`; day of year, local time, geographic
longitude, and magnetic longitude are cyclically encoded exactly as in model
training.

A CSV may mix rows from both modes. The program separates them internally,
performs inference with the appropriate checkpoint and scaler, and restores
the original row order. See [examples/example_input.csv](examples/example_input.csv)
and [examples/expected_output.csv](examples/expected_output.csv).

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
print(predictor.last_model_counts)
```

## Packaged models

Both checkpoints use the same grouped multi-task architecture: a shared MLP
encoder with peak (`NmF2`, `hmF2`, `H0`) and shape (`a1`, `a2`) branches.
Outputs are transformed from standardized training space back to physical
units. Model loading uses PyTorch's restricted `weights_only=True` mode and
verifies both checkpoint hashes.

| Model | Features | Checkpoint SHA-256 |
| --- | ---: | --- |
| VGM-Net | 13 | `f3e7d480936db43abc6510229648c7d566d825c1592f2eefb22bd01381bec7e8` |
| GM-Net | 12 | `9a2ff0cb1be8aaadc0ae67695ab08d9d23507364e8bd272325c88d7738bd2f46` |

Final held-out test metrics archived with the manuscript models are:

| Model | Parameter | RMSE | Pearson R |
| --- | --- | ---: | ---: |
| VGM-Net | `NmF2` | 103347.60 electrons cm^-3 | 0.9741 |
| VGM-Net | `hmF2` | 17.3818 km | 0.9290 |
| VGM-Net | `H0` | 7.5360 km | 0.8524 |
| VGM-Net | `a1` | 0.03190 | 0.6794 |
| VGM-Net | `a2` | 0.14793 | 0.6483 |
| GM-Net | `NmF2` | 145051.04 electrons cm^-3 | 0.9487 |
| GM-Net | `hmF2` | 18.4639 km | 0.9194 |
| GM-Net | `H0` | 7.7479 km | 0.8432 |
| GM-Net | `a1` | 0.03246 | 0.6648 |
| GM-Net | `a2` | 0.14988 | 0.6364 |

These figures come from the fixed random test split used for the associated
manuscript and are not performance guarantees for every location, time, data
source, or space-weather condition.

## Scope and limitations

- This release performs pretrained inference; it is not a raw-data processing
  or model-training repository.
- Users must obtain or compute magnetic coordinates, F10.7, and Kp. GIM VTEC
  is additionally required only when selecting VGM-Net.
- A nonpositive VTEC sentinel means “use GM-Net”; it is not a physical VTEC
  observation and is not passed into the model.
- Predictions outside the training distribution may be unreliable. Input
  checks enforce basic physical and formatting constraints only.
- The software does not estimate predictive uncertainty.
- It is research software and is not intended as an operational safety or
  navigation product.

Further provenance and limitations are documented in
[MODEL_CARD.md](MODEL_CARD.md).

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite verifies both artifact checksums and scaler dimensions, positive and
nonpositive routing, mixed-row order preservation, feature construction, and
reproduction of the bundled expected output.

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
