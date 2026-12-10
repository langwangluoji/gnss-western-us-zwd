# v2.5 设计讨论证据

状态：用户已授权执行，实施及核验记录见 [EXECUTION.md](EXECUTION.md)，实际启动以 launch.json 为准。最终采用的方案见 [Codex 核定方案](../../../docs/research_notes/2026-12-10-ground-field-v25-reviewed-plan.md)。

2026-12-11 已启动本机正式队列，[启动回执](launch.json)确认 tp/seed17 的首个1000步开发监测、best.pt和last.pt均已产生，stderr为空。681项全仓测试通过。此处仅为启动快照，当前进度读取本地 `artifacts/ground_field_v2/refinement_v5_meteo_st_gen/campaign_status.json` 和各臂日志，最终结果以 completion.json、REPORT.md 为准。

队列：tp_17 → tp_42 → 仅在A晋级时 tp_st4_17 → tp_st4_42 → 冻结获选均值 → 90/30内部校准、Rank64与唯一隐式生成候选 → 诊断与轻量发布。每均值臂40k上限、20k后早停；断点每250步保存，所有恢复须通过代码/合同指纹与单进程锁。恢复入口为 `python -m research.ground_field_v2.v25_launch`，使用原PyTorch环境并设置项目src为PYTHONPATH。

通过 agent-cast 实际调用本机 Antigravity 原生 `pro` 档位；不能据此断言具体 Gemini 版本或独立 effort 设置。以下仅存最终公开答复，不含私有推理、凭据或数据数组。

- [第一轮](gemini-round1.md)：独立审查与路线讨论；尚未绑定项目。
- [第二轮](gemini-round2.md)：已有 GAN 对流层项目内讨论，接受四次均值训练上限等修正。
- [第三轮](gemini-round3.md)：同项目续聊确认，接受取消非负裁剪、修正均值漂移对照、固定 ES 主终点等最终裁定。

答复保留原文作为讨论证据，不代表其中每一条均被采纳。第二轮中的裁剪、64 样本精确中心化暗示、NLL 误差使用 mm、任意两项评分晋级等问题，已由第三轮及最终方案纠正。第一轮的概率开发暴露定性亦已纠正。最终方案中的具体工程容差是 Codex 拟定的执行合同参数，不冒称已有实验证据。

本机适配器已通过五项单元测试，以及新建项目绑定、最终答复回传和同项目续聊实际验证。配置位于用户级 agent-cast 目录，不包含在公开研究仓库中。
