"""Optional private-checkpoint replay. No data downloads or fitting."""
import json
import torch
from torch import nn
import numpy as np
import pandas as pd

import slot_probe as sp
import rate_probe as rp
from memory_fields import ART, GROUPS, file_sha
from diagnostics import PILOT, read, verify
from paired import frozen


@torch.no_grad()
def replay():
    torch.use_deterministic_algorithms(True)
    verify()
    logs = json.loads((PILOT/"run.json").read_text(encoding="utf8"))["fits"]
    tab = read("readout_units")
    gap, count = 0., 0
    for run in logs:
        law, arch = run["law"], run["readout"]
        path = ART/"pilot"/f"{law}_{arch}_1000_pilot.pt"
        assert file_sha(path) == run["weights"]
        weights = torch.load(path, map_location="cpu", weights_only=True)
        reader = sp.Readout(arch).to(sp.DEVICE)
        scorer = nn.Sequential(nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 3)).to(sp.DEVICE)
        reader.load_state_dict(weights["decoder"])
        scorer.load_state_dict(weights["scores"])
        reader.eval()
        scorer.eval()
        values, geo = sp.tensors(law, "pilot", 1024)
        subset = tab[(tab.law == law) & (tab.model == arch)].set_index(["template", "policy"])
        for key, v, g in zip(GROUPS["pilot"], values.split(1024), geo.split(1024)):
            rank = sp.choose(scorer(sp.features(g)), g)
            blind = g.clone()
            blind[:, 2] = 0
            rank["P_blind"] = sp.choose(scorer(sp.features(blind)), blind)["P"]
            # Independently gather a single chosen action before decoding.
            for policy, ids in rank.items():
                x = torch.stack([v.gather(1, ids[:, None]).flatten(), v[:, 2]], 1)
                loc = torch.stack([g.gather(1, ids[:, None]).flatten(), g[:, 2]], 1)
                risk = []
                for visible in (False, True):
                    mask = torch.tensor([True, visible], device=v.device).expand_as(x)
                    value = reader(x, loc, mask)
                    risk.append(float(((value-v[:, 3])*20).square().double().mean()))
                ref = subset.loc[(key, policy)]
                assert abs(float((ids == rank["near_B"]).float().mean())-ref.near_rate) < 1e-7
                gap = max(gap, float(np.abs(np.array(risk)-[ref.no_B, ref.with_B]).max()))
                count += 1
    assert gap < .001 and count == len(tab)
    print("Single-slot replay", count, gap, flush=True)
    rate = read("rate_units")
    rows = []
    for run in json.loads((PILOT/"rate_run.json").read_text(encoding="utf8"))["logs"]:
        net, actors = frozen(run)
        rows += rp.score_model(net, actors, run["law"], run["arch"])
    scores = pd.DataFrame(rows, columns=rp.COLUMNS)
    pd.testing.assert_frame_equal(rate, scores, atol=2e-6, rtol=1e-8)
    print("Rate replay", len(rows), abs(rate.yes_near-scores.yes_near).max())


if __name__ == "__main__":
    replay()
