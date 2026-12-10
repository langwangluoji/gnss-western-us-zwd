# Ground Field v2.2 完成报告

全部结果均为2019开发评价；2020及测试站标签保持隔离。

| 模型 | h0 站宏 RMSE/mm | F6 站宏 RMSE/mm |
|---|---:|---:|
| point | 11.2412 | 15.6473 |
| latent | 11.4717 | 15.2352 |
| clock | 10.9782 | 14.5836 |
| direction | 11.5373 | 14.9547 |
| hole | 10.9243 | 14.4916 |
| history | 11.0237 | 14.6537 |
| rollout | 11.0440 | 14.6876 |
| increment | 11.9266 | 15.5085 |

[最终选择](selection.json) · [概率比较与空间敏感性](probability_comparison.json) · [融合对照](fusion.json)

阶段校正区间与淘汰原因见各阶段 selection.json。每项机制只执行两个种子；未重新调参重复训练。
