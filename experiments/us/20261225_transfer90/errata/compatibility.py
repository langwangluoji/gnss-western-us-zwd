"""Post-release fixes confined to column names and empty result collectors."""

from pathlib import Path
import sys
import argparse
import datetime as dt
import numpy as np
import pandas as pd

FILE = Path(__file__).resolve()
HERE = FILE.parent.parent
sys.path.insert(0, str(HERE))
import out_profiles
import transfer_scores
from transfer_setup import sha, dump
from embargo import require_release

summarize_original = out_profiles.summarize
score_original = transfer_scores.process


def columns_local(frame):
    """The local-profile layer count is the right-hand column of the sealed merge."""
    assert "levels" not in frame and {"levels_x", "levels_y"} <= set(frame)
    result = frame.rename(columns={"levels_x": "igra_levels", "levels_y": "levels"})
    ok = result.status.eq("pass")
    assert ok.any() and result.loc[ok, "levels"].ge(result.loc[ok, "comparable"]).all()
    return result


def summarize(frame, errors, dest):
    return summarize_original(columns_local(frame), errors, dest)


def empty(c):
    """No eligible station in any mode. Keep every availability row and no score row."""
    assert c.soundings
    counts = []
    for sample in [
        *transfer_scores.SAMPLES,
        *([*transfer_scores.SENS] if c.year <= 2019 else []),
    ]:
        p = transfer_scores.TestPanel(c, sample)
        mask = p.keep()
        modes = ("standard", "complete", "any") if sample == "pair" else ("standard",)
        assert not any(p.keep(mode=mode).any() for mode in modes)
        counts.append(
            dict(
                panel=c.key,
                year=c.year,
                sample=sample,
                days=p.year_days,
                registered=len(p.names),
                origins=p.n,
                observations=int(p.nobs.sum()),
                any_days=int((p.nobs > 0).sum()),
                eligible=int((p.nobs >= 60).sum()),
                sites_d31_90=0,
                records_d31_90=0,
            )
        )
        assert not mask.any()
    return [pd.DataFrame() for _ in range(3)], counts


def process(c):
    if not c.soundings:
        return score_original(c)
    try:
        return score_original(c)
    except ValueError as exc:
        if str(exc) != "No objects to concatenate":
            raise
        result = empty(c)
        print(c.path.name, "no qualifying scores", flush=True)
        return result


def run(mode):
    release = require_release()
    assert release == "77af9845e15e9dfb0edbd1a865197af2f2df73aa"
    entry = FILE.parent / "notice.json"
    import json

    receipt = json.loads(entry.read_bytes())
    assert receipt["adapter"] == sha(FILE)
    assert receipt["base"] == release
    when = dt.datetime.now(dt.timezone.utc).isoformat()
    if mode == "profiles":
        original = out_profiles.summarize
        try:
            out_profiles.summarize = summarize
            out_profiles.run()
        finally:
            out_profiles.summarize = original
        check = [
            "profile_counts",
            "profile_overlap",
            "profile_join_qc",
            "column_closure",
        ]
        for name in check:
            assert (
                sha(out_profiles.DEST / (name + ".csv")) == receipt["unaffected"][name]
            )
        joined = pd.read_csv(out_profiles.OUT / "joined.csv")
        totals = (
            columns_local(joined)
            .query("status == 'pass'")
            .groupby("station")
            .levels.sum()
        )
        summary = pd.read_csv(out_profiles.DEST / "column_details.csv").set_index(
            "station"
        )
        np.testing.assert_equal(
            totals.to_numpy(), summary.loc[totals.index, "total_layers"].to_numpy()
        )
        output = out_profiles.DEST / "profile_receipt.json"
    else:
        original = transfer_scores.process
        try:
            transfer_scores.process = process
            transfer_scores.run()
        finally:
            transfer_scores.process = original
        output = transfer_scores.EVIDENCE / "summary_receipt.json"
    dump(
        dict(
            action=mode,
            release=release,
            started_utc=when,
            notice=sha(entry),
            adapter=sha(FILE),
            output=output.name,
            sha256=sha(output),
        ),
        FILE.parent / (mode + "_receipt.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["profiles", "score"])
    run(p.parse_args().step)
