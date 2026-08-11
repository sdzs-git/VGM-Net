# VGM-Net 五参数统一推理软件

本软件使用一个统一程序推理 alpha-Chapman 电离层电子密度剖面的五个参数：
`NmF2`、`hmF2`、`H0`、`a1`、`a2`。程序根据每一行输入的 `GIMVTEC`
自动选择模型：

| `GIMVTEC` 输入值 | 使用的模型 | 模型内部输入 |
| --- | --- | ---: |
| `> 0` | VGM-Net（有 VTEC） | 13个特征，包含 GIM VTEC |
| `<= 0` | GM-Net（无 VTEC） | 12个特征，不包含该控制值 |

这里执行的是模型切换，不是把缺失的 VTEC 补成零。零值或负值仅表示“没有
VTEC”，不会被标准化，也不会送入 VGM-Net。

> 当前版本为 `v1.0.0-rc.2` 发布候选版。两个预训练模型、对应 scaler、
> 自动切换逻辑、测试和示例均已整理；正式公开前仍需两位作者确认开源许可证。

## 快速运行

建议使用 Python 3.10 或更高版本。本版本已使用 PyTorch 2.9.1 CPU 环境测试。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate
python -m pip install -r requirements.txt

python predict.py \
  --input examples/example_input.csv \
  --output predictions.csv
```

示例文件包含一行正 VTEC、一行零值和一行负值，用于同时演示两个模型。程序
运行结束时会报告分别由 VGM-Net 和 GM-Net 处理的行数。输出文件仍然统一为：

```text
NmF2,hmF2,H0,a1,a2
```

## 用户需要提供的8列输入

| 列名 | 单位或格式 | 说明 |
| --- | --- | --- |
| `UT_DateTime` | ISO 8601 UTC | 观测时刻；不写时区时按 UTC 处理 |
| `edmaxlat` | 度 | 地理纬度，范围 -90 至 90 |
| `edmaxlon` | 东经度 | 地理经度，范围 -180 至 180 |
| `Mlat` | 度 | IGRF 地磁纬度，范围 -90 至 90 |
| `Mlon` | 东经度 | IGRF 地磁经度，范围 -180 至 180 |
| `F10.7` | sfu | F10.7 太阳射电流量，大于0且小于400 |
| `Kp` | 指数 | Kp 指数，范围0至9 |
| `GIMVTEC` | TECU或控制值 | 正值使用 VGM-Net；零值或负值使用 GM-Net |

`GIMVTEC` 列始终必须存在并且必须是有限数值，因为它同时承担模型选择功能。
没有 VTEC 时填 `0` 或任意负值；空白、`NaN` 或非数字文本会报错。

程序先按训练代码构造以下12个共同特征：

```text
DOY_sin, DOY_cos, LT_sin, LT_cos,
edmaxlat, edmaxlon_sin, edmaxlon_cos,
Mlat, Mlon_sin, Mlon_cos, F10.7, Kp
```

VGM-Net 在上述特征后加入 `GIMVTEC`，形成13特征输入；GM-Net 只使用前12个
特征。地方时为 `(UTC 小时 + 地理经度 / 15) mod 24`，年积日、地方时、
地理经度和地磁经度均按原训练代码进行周期编码。

同一个 CSV 可以混合包含有 VTEC 和无 VTEC 的行。程序会在内部拆分推理，使用
各自的 checkpoint 和 scaler，并按原始行序恢复输出。具体格式见
[examples/example_input.csv](examples/example_input.csv) 和
[examples/expected_output.csv](examples/expected_output.csv)。

## 输出单位

| 参数 | 单位 |
| --- | --- |
| `NmF2` | electrons cm^-3 |
| `hmF2` | km |
| `H0` | km |
| `a1` | 无量纲 |
| `a2` | 无量纲 |

## 软件所包含的两个模型

| 模型 | 用途 | 特征数 |
| --- | --- | ---: |
| VGM-Net | 有有效 GIM VTEC 时的五参数推理 | 13 |
| GM-Net | 没有 GIM VTEC 时的五参数推理 | 12 |

两个模型使用相同的分组多任务输出结构，但 checkpoint 和输入 scaler 分开加载。
软件会校验两个 checkpoint 的 SHA-256，防止模型文件损坏或错配。

## 本仓库不包含的内容

- 训练代码和完整训练数据；
- 训练、验证和测试索引；
- 审稿包中的测试真值与预测数组；
- 论文全部制图和上游原始数据处理程序。

这些删减是有意的：本仓库只面向预训练五参数推理，不把审稿复现包原样搬到
GitHub。完整 Python API、模型指标、限制、测试和引用方式见英文版
[README.md](README.md) 与 [MODEL_CARD.md](MODEL_CARD.md)。

## 作者

- Qingxue Wang
- Mengjie Wu

## 许可证

当前仍是内部发布候选版。两位作者及必要时所在机构确认开源许可证并替换
`LICENSE` 前，不应将仓库描述为已经正式开源。
