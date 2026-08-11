# VGM-Net 五参数推理软件

VGM-Net 用于根据时空位置、空间天气指数和 GIM VTEC，推理 alpha-Chapman
电离层电子密度剖面的五个参数：`NmF2`、`hmF2`、`H0`、`a1`、`a2`。

> 当前版本为 `v1.0.0-rc.1` 发布候选版。推理程序、最终模型、归一化参数和
> 示例已经整理完成；正式公开前仍需两位作者确认开源许可证。

## 快速运行

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate
python -m pip install -r requirements.txt

python predict.py \
  --input examples/example_input.csv \
  --output predictions.csv
```

输出文件包含：

```text
NmF2,hmF2,H0,a1,a2
```

## 用户需要提供的 8 列输入

| 列名 | 单位或格式 | 说明 |
| --- | --- | --- |
| `UT_DateTime` | ISO 8601 UTC | 观测时刻；不写时区时按 UTC 处理 |
| `edmaxlat` | 度 | 地理纬度，范围 -90 至 90 |
| `edmaxlon` | 东经度 | 地理经度，范围 -180 至 180 |
| `Mlat` | 度 | IGRF 地磁纬度，范围 -90 至 90 |
| `Mlon` | 东经度 | IGRF 地磁经度，范围 -180 至 180 |
| `F10.7` | sfu | F10.7 太阳射电流量，0 至 400 之间 |
| `Kp` | 指数 | Kp 指数，范围 0 至 9 |
| `GIMVTEC` | TECU | 插值得到的 GIM 垂直 TEC，必须大于 0 |

程序会自动按训练时的定义构造 13 个内部特征，用户不要自行计算或改变顺序。
其中地方时为 `(UTC 小时 + 地理经度 / 15) mod 24`，年积日、地方时、地理经度
和地磁经度均按原训练代码进行周期编码。

## 输出单位

| 参数 | 单位 |
| --- | --- |
| `NmF2` | electrons cm^-3 |
| `hmF2` | km |
| `H0` | km |
| `a1` | 无量纲 |
| `a2` | 无量纲 |

## 本仓库不包含的内容

- GM-Net 对照模型；
- 训练代码和完整训练数据；
- 训练、验证和测试索引；
- 审稿包中的测试真值与预测数组；
- 论文全部制图和上游原始数据处理程序。

这些删减是有意的：本仓库只面向“五参数推理模型”的公开使用，不把审稿复现包
原样搬到 GitHub。

完整安装、Python API、模型指标、限制和引用方式见英文版
[README.md](README.md) 与 [MODEL_CARD.md](MODEL_CARD.md)。

