项目内续聊确认

五项裁定全部接受，无实质数学错误，与“高精度、任意坐标一致查询、具配对实证价值的连续时空 ZWD 概率场”目标完全一致：

1. 均值双臂：A 保留原 10D ZWD token、通道 1 掩码与 ZWD 活度契约，仅加零末层 T/P 旁路，避免扩维 V=3 波及历史与 transport 索引；A 晋级才条件启动 B=A+ST4，否则停训冻结 v2.4 Hybrid。
2. 生成首试 G：query-independent 64 维 latent ODE + 冻结 mu/f/d，去有限 K 均值惩罚与 max 裁剪，消除方差塌缩和零点质量畸变，单列 P(Y<0) 检验。
3. 漂移对照与终点：以独立固定 context-only 样本估 m_hat，并行报告 G、Gaussian、G_center、Gaussian_shift 及 MC 倍增稳定性；锁定 ES 为主终点、pair/increment 作保护，暂缓 G-A 且不用 GAN 命名，消除了多重检验与概念混淆。
4. 数值规范：改用数值容差、区分量纲与随机 key 纳入条件身份均正确。

仅剩三项编码前须落定的具体参数：
- cal120 19 个不均空间单元（1–30 站）的确定性 cal-train/cal-val 切分清单；
- ES 晋级、pair/increment 保护及 P(Y<0) 容差的具体阈值；
- 连续查询条件下条件身份的确定性 key（layout_id 或条件哈希），及 B 的 4 帧滞后（如 -12/-6/-3/0）。
