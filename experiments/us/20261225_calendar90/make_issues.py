"""Generate point forecasts and audit them against single-issue input prefixes."""

import argparse
import time
import numpy as np
import pandas as pd
import torch

from archive_design import DOMAINS, HERE, X, sha, SEED
from calendar_inputs import ALL
from issue_set import GROUP, METHODS, PROJECT, OLD, network, trials
from annual_surface import build
from choose_calendar import read
from reference_update import current
from casework import Save, prepare, complete
from forecast import Model, metadata
from originals import code as western_code
from fit_responses import configure, load, path, END
from refit import selection, SEEDS
from second_paths import feature_graph, norm_preds, absolute
from compare import windows


def code():
    version = western_code()
    for name in (
        "fit_responses",
        "learn_data",
        "responses",
        "second_paths",
        "refit",
        "forward_test",
    ):
        version["prior_" + name] = sha(X / (name + ".py"))
    version["prior_choice"] = sha(X / "carry_selection.json")
    for seed in SEEDS:
        file = path("pooled", END, "location", seed)
        version[file.name] = sha(file)
    for name in (
        "protocol.json",
        "static.csv",
        "issue_set.py",
        "make_issues.py",
        "decision.json",
        "annual_surface.py",
        "choose_calendar.py",
        "reference_update.py",
        "calendar_inputs.py",
        "before_inputs.json",
        "issues_inputs.json",
        "development.json",
        "archive_design.py",
    ):
        version["calendar_" + name] = sha(HERE / name)
    return version


def local_models(device):
    d = selection()
    assert (
        d["near"] == ["pooled", "location"]
        and d["cycle"] == "season"
        and d["selected"] == "early"
    )
    return [load("pooled", END, "location", k).to(device) for k in SEEDS]


def near(net, f, models, device):
    x, g = feature_graph(net, f, device)
    values = norm_preds("near_location", models, x, g)
    return absolute(f, np.mean(values, axis=0, dtype="f4"))


class Engine:
    def __init__(self, device="cpu", params=None):
        configure(42)
        self.device = device
        self.old = Model()
        self.local = local_models(device)
        self.fit = read() if params is None else params

    def paths(self, net, f):
        z, h, r, q, o, cut = net
        assert len(z) == o[-1] + 1 and "y" not in f and "labels" not in f
        yield from self.old.results(f, z, h, r, q, OLD, 2017)
        s = build(z[:cut], r, q, o, cut, f)
        for name, value in s.choices.items():
            yield name, value
        short = near(net, f, self.local, self.device)
        v = windows(f["season"]).copy()
        v[..., :7] = short
        yield PROJECT, v
        yield from current(s, z, q, self.fit, short)


def issue(c, engine, version):
    if complete(c, GROUP, version):
        print("verified", c.path.name, flush=True)
        return
    now = time.monotonic()
    net = network(c)
    f = prepare(net)
    z, h, r, q, o, cut = net
    archive = Save(c, GROUP, version)
    archive.write("info.npz", metadata(f, r, q))
    names = []
    for name, p in engine.paths(net, f):
        if name == "persistence":
            assert np.max(np.ptp(p, axis=-1)) == 0.0
            p = p[..., 0]
        names.append(name)
        archive.write(name + ".npy", p)
    assert sorted(names) == sorted(METHODS)
    archive.commit(
        methods=names,
        sites=len(q),
        eligible=len(f["refs"]),
        issues=len(o),
        cut=int(cut),
        end=int(o[-1]),
        last_record=len(z) - 1,
    )
    print(
        c.path.name,
        len(names),
        len(f["refs"]),
        round(time.monotonic() - now, 2),
        flush=True,
    )


def audit(c, engine):
    ids = np.sort(
        np.random.default_rng(SEED + c.year + DOMAINS.index(c.region)).choice(
            len(c.query()), size=8, replace=False
        )
    )
    rows = []
    for ix in (0, 59, len(c.orig) // 2, len(c.orig) - 1):
        net = network(c, ix, ids)
        f = prepare(net)
        for name, p in engine.paths(net, f):
            t = windows(p) if p.ndim == 2 else p
            e = np.abs(t[0] - c.read(name)[ix, ids])
            assert e.max() < 0.005, (name, e.max())
            rows.append(
                dict(
                    region=c.region,
                    year=c.year,
                    issue=ix,
                    model=name,
                    values=e.size,
                    max_mm=e.max(),
                    mean_mm=e.mean(),
                )
            )
    assert len(rows) == 4 * len(METHODS)
    print(c.path.name, "max", max(v["max_mm"] for v in rows), flush=True)
    return rows


def report(version):
    rows = []
    for c in trials():
        assert complete(c, GROUP, version)
        manifest = c.manifest()
        assert sorted(manifest["methods"]) == sorted(METHODS)
        info = c.info()
        assert info["origins"][-1] == manifest["last_record"]
        for k, v in manifest["arrays"].items():
            rows.append(
                dict(
                    region=c.region,
                    year=c.year,
                    file=k,
                    bytes=v["bytes"],
                    sha256=v["sha256"],
                    manifest=sha(c.path / (GROUP + ".json")),
                )
            )
        # Exact temporal separation, including the displacement controls.
        base = c.read("calendar")
        np.testing.assert_array_equal(base[..., 7:], c.read("early")[..., 7:])
        np.testing.assert_array_equal(
            c.read("no_early")[..., 7:], c.read("dynamic")[..., 7:]
        )
        np.testing.assert_array_equal(c.read("no_early")[..., :7], base[..., :7])
        for name in (
            "early",
            "history",
            "previous",
            "fixed",
            "regional",
            "local",
            PROJECT,
        ):
            np.testing.assert_array_equal(
                c.read(name)[..., :7], c.read("dynamic")[..., :7]
            )
    d = pd.DataFrame(rows)
    assert not d.duplicated(["region", "year", "file"]).any()
    assert len(d) == len(trials()) * (len(METHODS) + 1)
    d.to_csv(HERE / "issued.csv", index=False, lineterminator="\n")
    print("verified", len(d), "arrays", int(d.bytes.sum()), "bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["issue", "report", "audit"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--regions", nargs="+", choices=DOMAINS, default=DOMAINS)
    p.add_argument("--years", nargs="+", type=int, choices=ALL, default=ALL)
    a = p.parse_args()
    torch.set_num_threads(3)
    version = code()
    if a.job == "report":
        report(version)
    else:
        runner = Engine(a.device)
        rows = []
        for trial in trials(a.regions, a.years):
            if a.job == "issue":
                issue(trial, runner, version)
            else:
                assert complete(trial, GROUP, version)
                rows.extend(audit(trial, runner))
        assert version == code()
        if tuple(a.regions) == DOMAINS and tuple(a.years) == ALL:
            if a.job == "audit":
                pd.DataFrame(rows).to_csv(
                    HERE / "prefix_check.csv", index=False, lineterminator="\n"
                )
            else:
                report(version)
