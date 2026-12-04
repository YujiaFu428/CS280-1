# 资料与代码来源

## 必读论文

| 资料 | 建议看哪里 | 与本方案的关系 |
| --- | --- | --- |
| [Li 等：Do Audio-Visual Segmentation Models Truly Segment Sounding Objects?](https://arxiv.org/pdf/2502.00358)；[AAAI 版本](https://ojs.aaai.org/index.php/AAAI/article/download/37542/41504) | 图 1：视觉偏好与负音频；图 2：整体方法；第 4.3–4.5 节及公式 (6)–(8)：样本、相似度、联合损失；表 4：消融；图 3：四种音频条件 | 本改进的直接来源。论文采用**整图匹配监督**，没有提出本仓库文档中讨论的区域级门控。 |
| [Zhou 等：Audio-Visual Segmentation（ECCV 2022）](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136970378.pdf) | TPAVI 模块示意与方法部分；S4/MS3 数据设置 | 原 TPAVI 分割基线。 |

## 官方仓库

| 代码 | 可直接定位的入口 | 使用说明 |
| --- | --- | --- |
| [OpenNLPLab/AVSBench](https://github.com/OpenNLPLab/AVSBench) | [S4 训练脚本](https://github.com/OpenNLPLab/AVSBench/blob/main/avs_scripts/avs_s4/train.py)、[S4 数据加载](https://github.com/OpenNLPLab/AVSBench/blob/main/avs_scripts/avs_s4/dataloader.py)、[PVT+TPAVI 模型](https://github.com/OpenNLPLab/AVSBench/blob/main/avs_scripts/avs_s4/model/PVT_AVSModel.py)、[TPAVI 模块](https://github.com/OpenNLPLab/AVSBench/blob/main/avs_scripts/avs_s4/model/TPAVI.py)、[原损失](https://github.com/OpenNLPLab/AVSBench/blob/main/avs_scripts/avs_s4/loss.py) | 作为基线来源；S4 的训练音频读取的是预处理的 `[5,1,96,64]` log-mel `.pkl`，不是直接读 `.wav`。 |
| [jiali-home/AVSBench-Robust](https://github.com/jiali-home/AVSBench-Robust) | [负音频生成脚本](https://github.com/jiali-home/AVSBench-Robust/blob/main/dataset_generation/audio_processing.py)、[README](https://github.com/jiali-home/AVSBench-Robust/blob/main/README.md) | 作者开放了鲁棒数据生成和 AVSegFormer 训练评估代码。README 中**没有给出可直接替换官方 TPAVI 的完整实现入口**，需要按本仓库接入指南适配。 |

## 阅读时特别注意

- 论文的“正/负”指**音画是否对应**，不是某个像素的前景/背景。负样本才把整张掩码设为全零。
- 论文的视觉向量来自末层视觉特征 $F_4$ 的空间池化；它不是一张逐像素匹配分数图。
- 原 TPAVI 的训练损失与论文简化表述的分割 BCE 不完全相同，接入时需明确保留哪一种。
- 作者仓库的原始音频生成结果仍需按 TPAVI 的预处理流程转换为所需的 log-mel `.pkl`，并检查形状及取值；不能把波形或全零张量直接塞进数据加载器。
