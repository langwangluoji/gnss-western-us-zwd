"""Audit old results, convex aggregation identity and elevation strata."""

from gain import *

s = pd.read_csv(here / "gain_scores.csv").set_index(["case", "method"])
assert len(s) == 88
for x in pd.read_csv(here / "updates.csv").itertuples():
    if x.method in ["direct", "old", "localized"]:
        key = f"{x.start//10}_{x.end//10}_{x.condition}"
        assert (
            abs(s.loc[(key, x.method), "now" if x.lead == "h0" else x.lead] - x.rmse)
            < 1e-6
        )
rows = []
height = geom["dev"][:, 2] * 3000
for label in s.index.levels[0]:
    pre = "" if label == "4_8_cold" else label + "_"
    paths = sorted(out.glob("arrive_" + pre + "??_2026121?_0." + label[0] + ".npz"))
    assert len(paths) == 6
    e, d, l, v = np.moveaxis(load_batch(paths), -1, 0)
    for zone, mask in [
        ("all", height == height),
        ("low", height < 500),
        ("mid", (height >= 500) & (height < 1500)),
        ("high", height >= 1500),
    ]:
        D = (e + d)[:, :, mask, 1:]
        L = (e + l)[:, :, mask, 1:]
        A = (D + L) / 2

        def macro(y):
            return np.nanmean(np.sqrt(np.nanmean(y * y, axis=1)))

        penalty = np.nanmean(L**2 - D**2) / 2
        diversity = np.nanmean((L - D) ** 2) / 4
        assert abs(penalty - diversity - np.nanmean(A**2 - D**2)) < 1e-7
        if zone == "all":
            assert abs(macro(A) - s.loc[(label, "equal"), "future"]) < 1e-6
        rows.append(
            [
                label,
                zone,
                np.isfinite(A).any((0, 1, 3)).sum(),
                macro(D),
                macro(L),
                macro(A),
                penalty,
                diversity,
                penalty - diversity,
            ]
        )
pd.DataFrame(
    rows, columns="case height count direct local equal penalty diversity net".split()
).to_csv(here / "gain_check.csv", index=False)
