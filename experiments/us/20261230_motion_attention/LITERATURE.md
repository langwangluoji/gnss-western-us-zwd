# 原文依据与可以被实验推翻的解释

本轮研究的目标是找出决定**可学习信息**的条件。以下按研究问题列出原文、适用假设、现有能力和具体对照。文献编号指向文末的原题和版本。符号与[运动推导](THEORY.md)、[读取容量](CAPACITY.md)一致。

## 哪些观测能区分方向

Gneiting 等从时空协方差的完整对称性出发，讨论交换空间或时间后相关结构是否改变 [Gne07]。Salvaña 等研究随速度搬移的拉格朗日协方差，允许不同变量采用多种平流 [Sal22]。Fitzner 和 Sester 研究从不规则地面传感器估计运动以及几何条件对误差的影响 [Fit16]。这三项工作分别给出对称性、协方差构造与几何误差的依据。

美国西部站网的时间戳与几何位置可以检验带符号的跨时关系。真实 ZWD 同时受湿度场演化、高差、测量误差和局地过程影响，纯平移只适合作为可控模型。原图模型已有随时效变化的空间位移，Transformer 的站间注意力也能比较站点状态。本轮将时间顺序显式编码为反对称乘积，检验它是否提供额外信息。

- 数学检查采用两个可见报告的时间差与沿轴间距乘积。若任意一项为零，该对报告的协方差就没有方向差。张量为每个目标 $16\times13$ 个报告，三个时差，真实数据取两个投影轴。
- 反证包括垂直线站网、同步快照、静止场、观测窗口错开，以及用同样协方差构造的高斯叠加场。即便两个独立站群给出相似分数，若静止场也能复制这种现象，真实运动的解释仍需其他证据。

## 为什么条件均值可能需要非线性读数

Flåm 等基于高斯混合统计量求均方误差最优估计 [Fla11]。本文沿用条件期望的混合形式，并针对给定掩码的两方向协方差推导后验、最优线性估计和近不可辨区的三次项。两个模型可有相同的起报协方差与不同的后验，这为判断非线性是否有用提供了直接对照。

Zaheer 等给出集合函数的变换与求和表示 [Zah17]。Wagstaff 等指出连续表示面对任意集合函数时受潜在维度限制 [Wag19]。这里给出的是具体分布、具体目标和标量归一化读数的平均风险下界。二通道构造使用一阶与二阶幂和，受集合表示研究启发。它不要求一切任务都需要相同的通道数。

- 两份独立于主场的示踪报告各自与方向无关。用单个投影保留和、保留差、或者均匀读出 $(z,z^2)$ 后解析解码，直接比较还能取回多少方向收益。
- 计算以双重求积和独立仿真相互核对。若单调标量读数能在四种符号组合上同时给出严格对角分离，第二节的阈值证明就失效。允许任意非单调解码的线性投影作为另一类函数单列。

## 注意力与图网络能否利用这些信息

Vaswani 等区分键、查询、值和多个头 [Vas17]。Kim 等在神经过程中先表达上下文，再用查询位置交叉读取 [Kim19]。Wu 等的归纳式图克里金通过抽取子图和消息传递推断未布站位置 [Wu20]。三者都允许多通道值或站间交互。已有骨干具备相关能力，研究问题因而落在**显式写入方向关系能否让相同训练预算更有效**。

FieldFormer 将传播速度尺度放入邻域距离并结合物理约束 [Bha25b]。UNISTOK 针对缺测条件下的归纳式插值，考察分步填补与下游任务的关系 [Xie26d]。前者提供移动读取的相关设计，后者提示将评价放在真正的目标位置。ZWD 数据没有提供可直接验证的风场或守恒方程。本轮使用同一固定速度尺度、同样的可见报告与成对掩码，重建损失落在查询位置。

- 原生、去符号和带符号三个网络各自从头训练。两新增分支都使用两个反向读取和相同的 17 个参数。若只改输入的符号就稳定改善，说明该分支提供了一种有用的计算方式。若在匹配协方差的单高斯场也有同等收益，运动状态的特异性解释就会减弱。
- Jain 与 Wallace 在文本任务中以扰动与替代权重检查解释可靠性 [Jai19]。本研究在自己的预测量上关掉、反转和拆分冻结读数。注意力图本身只显示模型采用的权重。计算路径对输出的影响由预测变化和误差变化判定。

## 从机制模型到真实 GNSS

Scholz 等比较再分析预训练和站点微调 [Sch23]。本轮把两种场和真实站网分开从头拟合，以检验同一计算结构跨环境的表现。Zus 等用对流层梯度改善欧洲站网的 ZWD 插值 [Zus19]。他们提供的梯度是额外信息。本轮参考站输入只有既有 ZWD、时间、可用状态和静态几何地形。空间差值是评价目标之一。

- 主比较在预先指定的 182 参考站布局上完成，同时检查高差、局地起伏、最近有效站距离、时效、动态缺测和站对结构。目标只有静态位置与时间，评价用的观测不参与前向推断。
- 2019 年已用于开发。结论限于匹配开发比较。新物理站、产品兼容与独立时段需要在设计冻结后另行核查。不得将 2020、其他接收机或长时效预报协议混入该面板。

## 所读版本

- [Gne07] T. Gneiting, M. G. Genton, P. Guttorp. *Geostatistical Space-Time Models, Stationarity, Separability and Full Symmetry*. 2007. DOI 10.1201/9781420011050.ch4.
- [Sal22] M. L. O. Salvaña, A. Lenzi, M. G. Genton. *Spatio-Temporal Cross-Covariance Functions under the Lagrangian Framework with Multiple Advections*. arXiv 2205.10943. DOI 10.1080/01621459.2022.2078330.
- [Fit16] D. Fitzner, M. Sester. *Field Motion Estimation with a Geosensor Network*. ISPRS International Journal of Geo-Information, 5, 175, 2016. DOI 10.3390/ijgi5100175.
- [Fla11] J. T. Flåm, S. Chatterjee, K. Kansanen, T. Ekman. *Minimum Mean Square Error Estimation Under Gaussian Mixture Statistics*. arXiv 1108.3410.
- [Zah17] M. Zaheer et al. *Deep Sets*. NeurIPS, 2017. arXiv 1703.06114.
- [Wag19] E. Wagstaff et al. *On the Limitations of Representing Functions on Sets*. ICML, 2019. arXiv 1901.09006.
- [Vas17] A. Vaswani et al. *Attention Is All You Need*. NeurIPS, 2017. arXiv 1706.03762.
- [Kim19] H. Kim et al. *Attentive Neural Processes*. ICLR, 2019. arXiv 1901.05761.
- [Wu20] Y. Wu et al. *Inductive Graph Neural Networks for Spatiotemporal Kriging*. arXiv 2006.07527.
- [Bha25b] A. Bhardwaj, A. Balashankar, L. Subramanian. *FieldFormer: Physics-Informed Transformers for Spatio-Temporal Field Reconstruction from Sparse Sensors*. Preprint, arXiv 2510.03589.
- [Xie26d] L. Xie et al. *Uniform Inductive Spatio-Temporal Kriging*. Preprint, arXiv 2603.05301.
- [Jai19] S. Jain, B. C. Wallace. *Attention is not Explanation*. NAACL, 2019. DOI 10.18653/v1/N19-1357.
- [Sch23] J. Scholz et al. *Sim2Real for Environmental Neural Processes*. arXiv 2310.19932.
- [Zus19] F. Zus et al. *Improving GNSS Zenith Wet Delay Interpolation by Utilizing Tropospheric Gradients: Experiments with a Dense Station Network in Central Europe in the Warm Season*. Remote Sensing, 11, 674, 2019. DOI 10.3390/rs11060674.
