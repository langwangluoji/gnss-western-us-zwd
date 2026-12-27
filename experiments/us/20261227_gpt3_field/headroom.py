"""Changes under added references or twice the inference work. Original 111 only."""
from climate import ARCH, HERE, digest, read, dump, table
import numpy as np
import pandas as pd
from scores import (CONTRACT, dev_data, errors, SEEDS, Blocks, Macro, ENDPOINTS,
                    direct, stats)


def nested(layouts):
    counts = [91, 182, 363]
    groups = {}
    for name, ids in layouts.items():
        key = name.split("_")[0]
        assert len(set(ids)) == len(ids) and len(ids) in counts
        groups.setdefault(key, {})[len(ids)] = set(ids)
    assert len(groups) == 3 and len(layouts) == 9
    for g in groups.values():
        assert g[91] < g[182] < g[363]
    return list(groups)


def main():
    ts, q, y, labels = dev_data()
    split = read(CONTRACT)["split"]
    layouts = split["layouts"]
    nested(layouts)
    assert all(set(v) <= set(split["fit"]) for v in layouts.values())
    blocks = Blocks(ts, q)
    valid = np.isfinite(y)
    engine = Macro(blocks, valid, 1)
    stored = read(ARCH / "replay.json")["controls"]
    arrays, hashes = [], {}
    for seed in SEEDS:
        e, sha = errors("111", seed, ts, labels, valid)
        assert sha == next(r["errors"] for r in stored if r["seed"] == seed)
        hashes[str(seed)] = sha
        arrays.append(e.astype(float))
    fits = np.stack(arrays)
    rows, panel = [], {k: [] for k in ["91", "182", "363", "mean182"]}
    for layout, pair in zip(labels, fits.swapaxes(0, 1)):
        refs = str(len(layouts[layout]))
        for tag, batch in [(refs, pair), ("mean182", pair.mean(0, keepdims=True))]:
            if tag == "mean182" and refs != "182":
                continue
            draw = np.mean([engine.evaluate(e)[:, 0, 0] for e in batch], axis=0)
            np.testing.assert_allclose(draw[0], direct(batch).mean(0), atol=1e-10, rtol=0)
            rows.append(dict(layout=layout, group=tag, **dict(zip(ENDPOINTS, draw[0]))))
            panel[tag].append(draw)
    avg = {key: np.mean(v, axis=0) for key, v in panel.items()}
    pairs = [("182", "91"), ("363", "182"), ("mean182", "182")]
    diff = {f"{a}-{b}": avg[a] - avg[b] for a, b in pairs}
    ci = stats({k: x[:, 0] for k, x in diff.items()}, simultaneous=list(diff))
    ci["future"] = [diff[k][0, -1] for k in ci.name]
    table(HERE / "headroom_layouts.csv", pd.DataFrame(rows))
    table(HERE / "headroom.csv", ci)
    dump(HERE / "headroom.json", dict(blocks=blocks.records(), contract=digest(CONTRACT),
         program=digest(__file__), plan=digest(HERE / "headroom_plan.json"),
         errors=hashes, nested=True))
    print(pd.DataFrame(avg[k][0] for k in avg).set_axis(list(avg)).set_axis(ENDPOINTS, axis=1))
    print(ci.to_string(index=False))


if __name__ == "__main__":
    main()
