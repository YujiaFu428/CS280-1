# 接入官方 TPAVI 的具体位置

本说明以 [OpenNLPLab/AVSBench 的 S4 + PVT 基线](https://github.com/OpenNLPLab/AVSBench/tree/main/avs_scripts/avs_s4)为例。仓库目前没有复制上游项目，因此这些是**接入步骤**，不是已经完成的上游代码修改。

实际接入时，先把本仓库的 `reference/` 目录放入上游项目的 `avs_scripts/avs_s4/` 目录，使下方的 `from reference.robust_tpavi import ...` 可导入。训练端和模型端都需要导入所用的两个类与函数。

## 1. 数据：扩展训练集

官方 [`S4Dataset`](https://github.com/OpenNLPLab/AVSBench/blob/main/avs_scripts/avs_s4/dataloader.py) 的训练条目返回 `(imgs, audio_log_mel, masks)`，形状依次为 `[5,3,224,224]`、`[5,1,96,64]`、`[1,1,224,224]`。用 [`NegativePairDataset`](../reference/robust_tpavi.py) 包装后返回 `(imgs, audio_log_mel, masks, pair_label)`；负样本的图像不变，音频换成**同样预处理的** `.pkl`，掩码置零，标签为 0。

```python
from dataloader import S4Dataset, load_audio_lm
from reference.robust_tpavi import NegativePairDataset

base = S4Dataset("train")
# 每个 key 是 base 中一条视频的索引；value 是已经核实为不匹配、
# 且预处理成 TPAVI log-mel 格式的 .pkl 路径列表。
negative_audio_by_index = {
    0: ["/data/neg/silence/video_0.pkl", "/data/neg/offscreen/video_0.pkl"],
    # ... 为足够多的训练视频填写候选，才能达到约 10% 负样本比例。
}
train_dataset = NegativePairDataset(
    base, negative_audio_by_index, load_audio_lm,
    negative_fraction=0.10, seed=42,
)
```

这段路径只是**格式示例**，必须换成真实文件。作者的[生成脚本](https://github.com/jiali-home/AVSBench-Robust/blob/main/dataset_generation/audio_processing.py)可作为制作静音、噪声、无关音频的起点；训练/验证/测试集合需隔离。MS3 需用其数据加载器另行接入，不能直接照搬 S4 的单帧掩码假设。

## 2. 模型：暴露末层视觉特征

官方 [`PVT_AVSModel.py`](https://github.com/OpenNLPLab/AVSBench/blob/main/avs_scripts/avs_s4/model/PVT_AVSModel.py) 的 `forward` 已计算 `x1, x2, x3, x4 = self.encoder_backbone(x)`，其中 `x4` 为 `[B*5,512,7,7]`。在 TPAVI 融合前，用 [`PairSimilarityHead`](../reference/robust_tpavi.py) 接收 `x4` 与 VGGish 的 `audio_feature` `[B*5,128]`：

```python
from reference.robust_tpavi import PairSimilarityHead

# __init__ 中注册为子模块，使参数进入 model.parameters()
self.match_head = PairSimilarityHead(audio_dim=128, visual_dim=512)

# forward 中，在 x1, x2, x3, x4 = self.encoder_backbone(x) 之后
pair_logits = self.match_head(x4, audio_feature)  # [B*5]

# 原三项返回值后添加第四项；相应更新 train.py、test.py 的解包
return pred, feature_map_list, a_fea_list, pair_logits
```

相似度分支只提供训练监督；它没有在推理时硬性截断掩码。若采用 ResNet 视觉主干，应改用该主干的末层通道数，不能固定为 512。

## 3. 训练：联合损失

官方 [`train.py`](https://github.com/OpenNLPLab/AVSBench/blob/main/avs_scripts/avs_s4/train.py) 在循环中把图像/音频展平为 `[B*5,...]`，然后计算 `IouSemanticAwareLoss`。接入后读取新增的 `pair_label`（每段视频一个 0/1），沿帧维复制 5 次：

```python
from reference.robust_tpavi import pair_similarity_loss

imgs, audio, mask, pair_label = batch_data
# ... 保留原有张量搬运、展平与音频特征提取代码 ...
output, visual_map_list, a_fea_list, pair_logits = model(imgs, audio_feature)
seg_loss, loss_dict = IouSemanticAwareLoss(
    output, mask.unsqueeze(1).unsqueeze(1),
    a_fea_list, visual_map_list,
    lambda_1=args.lambda_1,
    count_stages=args.sa_loss_stages,
    sa_loss_flag=args.sa_loss_flag,
    mask_pooling_type=args.mask_pooling_type,
)
labels_per_frame = pair_label.to(pair_logits.device).repeat_interleave(5)
match_loss = pair_similarity_loss(pair_logits, labels_per_frame)
loss = seg_loss + 1.0 * match_loss
```

此处保留原 TPAVI 损失，并加论文的匹配项。`lambda=1` 是论文实验设置，可作为起点；本项目没有调参结果。验证和测试代码仍按原分割掩码计算指标，需同步适配模型第四个返回值，并额外统计负样本的 FPR。

## 4. 目前完成的范围

本仓库提供**可移植的 PyTorch 参考模块、数据包装器与准确接入点**。真实训练仍需要下载 TPAVI 基线、数据与权重，生成负音频及对应 log-mel 特征，并在上游工程内完成上述改动。没有声称已训练出模型或得到论文表 2 的数值。
