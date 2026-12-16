from compare import root, here, bootstrap, np, csv
import json, hashlib


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


rows = []
comparisons = {}
for group, n in [("p9_history", 14), ("p10_process", 6)]:
    done = sorted((root / group).glob("*/done"))
    assert len(done) == n
    for marker in done:
        folder = marker.parent
        arm, seed = folder.name.split("_")
        a = [json.loads(l) for l in (folder / "log.jsonl").read_text().splitlines()]
        steps = a[-1]["step"]
        assert steps == 40000 or a[-1]["wait"] == 4
        assert [r["step"] for r in a] == list(range(1000, steps + 1, 1000))
        ref = np.load(root / f"p8_scale/omit_{seed}/errors.npz")
        x = np.load(folder / "errors.npz")
        for k in ["layouts", "origins"]:
            assert np.array_equal(x[k], ref[k])
        assert np.array_equal(np.isfinite(x["errors"]), np.isfinite(ref["errors"]))
        if group == "p10_process":
            comparisons.setdefault(arm, []).append(
                bootstrap(x["errors"][1::3]) - bootstrap(ref["errors"][1::3])
            )
        rows.append(
            [
                group,
                arm,
                seed,
                steps,
                next(r["step"] for r in a if r["best"] == a[-1]["best"]),
                marker.read_text(),
                sha(folder / "best.pt"),
                sha(folder / "errors.npz"),
            ]
        )
with (here / "runs.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "stage arm seed steps selected code_sha256 best_sha256 error_sha256".split()
    )
    w.writerows(rows)
with (here / "vs_p8.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow("arm metric diff lower upper".split())
    for arm, v in comparisons.items():
        for k, b in zip(("h0", "mean1_6", "h6", "delta6"), np.mean(v, 0).T):
            w.writerow(
                [arm, k, *np.round([b[0], *np.quantile(b[1:], [0.025, 0.975])], 6)]
            )
print(len(rows), "runs paired")
