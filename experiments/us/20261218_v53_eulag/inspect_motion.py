"""Hold Q, K and V fixed to isolate the positional effect in cross-attention."""

from eulag import *
from evaluate53 import layouts


@t.inference_mode()
def run():
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    rows = []
    for seed in [17, 42]:
        net = Model("mobile", seed).cuda().eval()
        net.load_state_dict(t.load(out / f"mobile_{seed}/final.pt", weights_only=True))
        unit = net.exchange
        original = unit.attend

        def inspect(query, src, qpos, spos, valid, proj):
            moving = original(query, src, qpos, spos, valid, proj)
            direction = "to_station" if proj is unit.push else "to_particle"
            anchor = qpos if direction == "to_station" else spos

            def matrix(offset):
                cost = (
                    offset[..., :2].square().sum(-1) / (0.075**2)
                    + offset[..., 2].abs() * 3
                )
                return normalize(
                    (proj(query) @ src.transpose(-1, -2)) / math.sqrt(24) - cost,
                    valid[:, None],
                )

            w = matrix(qpos[:, :, None] - spos[:, None])
            fixed = matrix(anchor[:, :, None] - anchor[:, None])
            t.testing.assert_close(moving, w @ src)
            tv = (w - fixed).abs().sum(-1) * 0.5
            delta = moving - fixed @ src
            # Same source vectors and content logits on stationary coordinates.
            spread = (
                ((fixed @ src.square() - (fixed @ src).square()).clamp_min(0))
                .mean()
                .sqrt()
            )
            records.append(
                [
                    direction,
                    tv.mean().item(),
                    moving.square().mean().sqrt().item(),
                    delta.square().mean().sqrt().item(),
                    spread.item(),
                ]
            )
            return moving

        unit.attend = inspect
        for key, ids in sorted(layouts.items()):
            g = obs.g[gpu(ids)].expand(6, -1, -1)
            for j in [0, 60, 120]:
                h = gpu(orig[j : j + 6])
                x = obs.read_history(
                    h[:, None, None] - int(hours[0]), gpu(ids)[:, None]
                )
                records = []
                p = (
                    net(
                        x,
                        g,
                        obs.d.expand(6, -1, -1),
                        t.ones_like(x[..., 0], dtype=t.bool),
                        h,
                    )[0]
                    * 45
                    + 80
                )
                assert p.isfinite().all() and len(records) == 8
                for k, record in enumerate(records[4:]):
                    rows.append([seed, key, j, 1 + k // 2, *record])
    df = pd.DataFrame(
        rows,
        columns="seed layout start step direction tv message_rms delta_rms spatial_sd".split(),
    )
    assert df[df.step.eq(1) & df.direction.eq("to_particle")].tv.max() == 0
    df.to_csv(here / "motion.csv", index=False)
    print(
        df.groupby(["step", "direction"])[
            ["tv", "message_rms", "delta_rms", "spatial_sd"]
        ].mean()
    )


if __name__ == "__main__":
    run()
