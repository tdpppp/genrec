# TIGER Semantic ID Collision 实验记录

## 1. 实验目标

在不改变 RQ-VAE checkpoint 和 TIGER 主体结构的前提下，区分 SID-level 指标与严格 item-level 指标，并验证第四个 disambiguation token 是否能减少 semantic ID collision 带来的 item 歧义。

## 2. 固定条件

- 数据集：Amazon Beauty
- RQ-VAE checkpoint：`out/tiger/amazon/beauty/rqvae/checkpoint_epoch_4999.pt`
- RQ-VAE semantic ID：3 层，每层 codebook size 为 256
- TIGER baseline：`add_disambiguation=False`，`sem_id_dim=3`
- TIGER disambiguation：`add_disambiguation=True`，`sem_id_dim=4`
- Baseline 已验证结果：Recall@5=0.0431，NDCG@5=0.0287，Recall@10=0.06633，NDCG@10=0.03618

## 3. Collision 统计

| 指标 | 结果 |
|---|---:|
| 全量 item 数 | 12,101 |
| 唯一 3-token SID 数 | 11,342 |
| Collision rate `(N-U)/N` | 6.2722% |
| Collision group 数 | 574 |
| 受影响 item 数及比例 | 1,333 / 11.0156% |
| 最大 collision group size | 27 |
| Train target collision exposure | 15,841 / 131,413 / 12.0544% |
| Valid target collision exposure | 2,616 / 22,363 / 11.6979% |
| Test target collision exposure | 2,302 / 22,363 / 10.2938% |

item embedding 行号、parquet `ItemID` 与 review 内部 item index 已验证安全对齐；无 invalid target。完整结果见 `results/tiger_beauty_collision_stats.json`。

## 4. 指标定义

- Legacy Recall/NDCG：保留原 trainer 的 batch-mean SID exact-match 指标，用于和历史日志对齐。
- SID Recall/NDCG：对样本数精确加权后的 SID exact-match 指标。
- Item Upper：预测 SID 对应的 item 集合包含 target item 即命中，是 item coverage 的乐观上界。
- Item Unique：只有预测 SID 唯一映射到 target item 才命中，是无 tie-break 时的保守下界。
- Item Strict：每个 SID 使用 train target popularity 固定选择一个 item 后计算的严格 item 指标，不使用 valid/test 信息。

## 5. 对照结果

| 实验 | SID 维度 | SID R@10 | Upper R@10 | Unique R@10 | Strict R@10 | SID N@10 | Strict N@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 3 | 待复评 | 待复评 | 待复评 | 待复评 | 待复评 | 待复评 |
| Disambiguation | 4 | 待训练 | 待训练 | 待训练 | 待训练 | 待训练 | 待训练 |

## 6. 运行记录

记录实际命令、随机种子、GPU、开始和结束时间、best epoch、模型路径及 W&B run。正式比较前先确认最大 collision group size 不超过 256。

全量 collision 统计：

```powershell
python scripts/analyze_tiger_collisions.py `
  --root dataset/amazon `
  --split beauty `
  --checkpoint out/tiger/amazon/beauty/rqvae/checkpoint_epoch_4999.pt `
  --encoder-model /root/workspace/models_hub/sentence-t5-xl `
  --output-json results/tiger_beauty_collision_stats.json
```

使用已有 baseline checkpoint 做 collision-aware 复评，不重新训练：

```powershell
python genrec/trainers/tiger_trainer.py config/tiger/amazon/tiger.gin `
  --split beauty `
  --gin "train.eval_only=True" `
  --gin "train.pretrained_tiger_path='out/tiger/amazon/beauty/tiger_rqvae4999/best_model.pt'" `
  --gin "train.collision_aware_eval=True" `
  --gin "train.collision_tie_break='train_popularity'" `
  --gin "train.wandb_logging=False"
```

4-token disambiguation 正式实验：

```powershell
python genrec/trainers/tiger_trainer.py `
  config/tiger/amazon/tiger_disambiguation.gin `
  --split beauty
```

## 7. 结论

第一阶段统计已确认：完整 catalog 中 6.2722% 的 item 是超出唯一 SID 数的重复项，但实际处于 collision group 的 item 达到 11.0156%；test target 的 collision exposure 为 10.2938%。因此现有 SID-level Recall 具有明确的 item 歧义风险，值得继续做 collision-aware baseline 复评。最大 collision group size 为 27，第四 suffix token 不会超过当前 256 大小的 token block。

SID 指标与严格 item 指标的差距、第四 token 的实际收益，以及额外序列长度和学习难度带来的代价，待有卡环境完成 baseline 复评和 disambiguation 训练后填写。
