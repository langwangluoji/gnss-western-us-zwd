"""Locked additional-site analysis. Does not train networks or calibrate a model."""

import argparse
from time import monotonic

import pandas as pd

from domain import ROOT, digest, dump, read, table
from release import EVIDENCE, RECEIPT, QUALITY, released
from seal import SEAL
from catalog import ALL
import point_analysis
import persistence
import strata
import increments
import moment_intervals
import joint_validation
import distribution
from audit_record import verify_target


def prepare():
    sealed = read(SEAL)["content"]
    assert __debug__ and tuple(sealed["models"]) == ALL
    for name, sha in sealed["programs"].items():
        if digest(ROOT / name) != sha:
            raise RuntimeError("Source mismatch " + name)
    inputs = released()
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    report = read(RECEIPT)
    dump(EVIDENCE / "release.json", report)
    checks = pd.read_csv(QUALITY, dtype={"station": str})
    # Quality summaries only, no per-epoch delays or individual model outputs.
    checks = checks.drop(columns=["first_error", "sha256"]).sort_values(
        ["station", "year"]
    )
    table(EVIDENCE / "archive_quality.csv", checks)
    return (*inputs, EVIDENCE)


def run(stage):
    t = monotonic()
    args = prepare()
    if stage == "records":
        verify_target()
    elif stage == "means":
        point_analysis.run(*args)
        strata.run(*args)
        persistence.run(*args)
        import regional_port
        import gate_moments
        import inductive_port
        import route_scores
        import query_scores
        import thin_scores
        import condition_scores
        import next_hour_scores
        import update_scale_scores
        import acquisition_scores
        import snapshot_scores
        import information
        import distill_scores
        import replicate_scores
        import sector_scores
        import velocity_age_scores
        import reflection_support

        regional_port.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        gate_moments.western(args[0], args[1], EVIDENCE)
        inductive_port.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        route_scores.western(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        query_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        thin_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        sector_scores.run(*args, read(SEAL)["content"])
        velocity_age_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        condition_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        next_hour_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        update_scale_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        acquisition_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        snapshot_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        reflection_support.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        information.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        distill_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        replicate_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
    elif stage == "increments":
        import projection_scores
        import positive_scores
        import error_weight_score
        import lead_order_scores

        increments.run(*args)
        moment_intervals.run(*args)
        projection_scores.run(*args)
        positive_scores.run(*args)
        error_weight_score.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        lead_order_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
    elif stage == "joint":
        joint_validation.run(*args)
        distribution.run(*args)
        import coherence_score
        import margin_scores
        import lag_scores
        import spectral_scores
        import local_direction_scores
        import orientation

        coherence_score.run(*args)
        margin_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        lag_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        spectral_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        local_direction_scores.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
        orientation.run(args[0], args[1], EVIDENCE, read(SEAL)["content"])
    elif stage == "checks":
        import numerical_audit

        numerical_audit.run(*args)
    else:
        raise ValueError(stage)
    print(stage, "complete", round(monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    choices = ["records", "means", "increments", "joint", "checks"]
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=choices + ["all"])
    opt = p.parse_args()
    for item in choices if opt.stage == "all" else [opt.stage]:
        run(item)
