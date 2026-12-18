from report58 import np, pd, here
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "axes.unicode_minus": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
fig, ax = plt.subplots(2, 2, figsize=(11.7, 7.5), layout="constrained")
teal, blue, gray = "#00786b", "#23588a", "#626978"
a, b, c, d = ax.flatten()
for idx, (arm, label, col) in enumerate(
    [("rotating", "轮换减固定", teal), ("hole", "挖洞减无挖洞", blue)]
):
    for j, k in enumerate([10, 20, 40]):
        z = pd.read_csv(here / f"mask{k}_ci.csv")
        r = z[(z.arm == arm) & (z.lead == "future")].iloc[0]
        y = j + 0.17 * idx
        a.plot([r.low, r.high], [y, y], color=col)
        a.scatter(r.delta, y, color=col, label=label if j == 0 else None)
a.axvline(0, ls="--", color=gray)
a.set(
    yticks=range(3),
    yticklabels=["10%", "20%", "40%"],
    xlabel="未来平均 RMSE 变化及 95% 时间区间（mm）",
    title="美国 2019 · 参考站抽样消融",
    ylim=(-0.35, 2.95),
)
a.legend(frameon=False, ncol=2)
z = (
    pd.read_csv(here / "benchmark.csv")
    .groupby("arm")
    .future.mean()
    .sort_values(ascending=False)
)
names = dict(
    control="v5.6 续训",
    joint="v4.8 联合",
    base="固定历史图",
    wave="Wave 适配",
    stgcn="STGCN 适配",
    patch="Patch",
    idw="IDW",
    cnn="CNN 组合",
    kriging="克里金",
)
b.barh(
    [names[k] for k in z.index],
    z,
    color=[teal if k in ("control", "joint") else blue for k in z.index],
)
for j, v in enumerate(z):
    b.text(v + 0.1, j, f"{v:.2f}", va="center", fontsize=9)
b.set(
    xlim=(0, 17.5),
    xlabel="未来 1–6 小时平均 RMSE（mm）",
    title="美国 2020 · 20% 参考站覆盖度",
)
z = pd.read_csv(here / "europe_spatial.csv")
for i, r in z.iterrows():
    c.plot([r.low, r.high], [i, i], color=teal)
    c.scatter(r.delta, i, color=teal)
c.axvline(0, color=gray, ls="--")
c.set(
    yticks=range(4),
    yticklabels=["当前", "+6 h", "未来平均", "+36 h"],
    title="欧洲 2024 · 联合模型减固定历史图模型",
    xlabel="RMSE 变化及 95% 空间区间（mm）",
    ylim=(3.5, -0.5),
)
z = pd.read_csv(here / "conditional_joint.csv")
for key, label, col in [
    ("global", "统一尺度", gray),
    ("conditional", "条件尺度", teal),
]:
    s = (
        z[z.model == key]
        .groupby("kind")
        .coverage.mean()
        .loc[["time", "space", "cross"]]
    )
    d.scatter(range(3), 100 * s, label=label, color=col, s=50)
d.axhline(95, ls="--", color=gray)
d.set(
    xticks=range(3),
    xticklabels=["同站跨时", "邻站同时", "邻站跨时"],
    title="美国 2020 · 联合 t 分布 95% 椭圆覆盖率",
    ylabel="实际覆盖率（%）",
    ylim=(94.7, 97.2),
)
d.legend(frameon=False, ncol=2)
fig.savefig(here / "results.png", dpi=110)
