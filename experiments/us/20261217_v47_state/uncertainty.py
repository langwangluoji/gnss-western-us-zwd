"""Post-hoc diagnostic: retain original uncertainty while updating the mean."""

from assess import out, score, save, metrics, t, np, Update, pd


@t.no_grad()
def run():
    rows = []
    for seed in [17, 42]:
        for arm in ["direct", "instant", "joint"]:
            net = Update(arm).cuda().eval()
            net.load_state_dict(
                t.load(
                    out / f"{arm}_{seed}/final.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            for pct in [10, 20, 40, 60, 80]:
                errors = []
                scales = []
                for p in sorted(out.glob(f"dev_{seed}_*_{pct/100}.npz")):
                    a = np.load(p)
                    x = a["x"]
                    y = a["y"][:, -1]
                    b = x.transpose(0, 2, 1, 3).reshape(-1, 24, 29)
                    mu = np.concatenate(
                        [
                            net(t.as_tensor(b[i : i + 4096], device="cuda"))[0][:, -1]
                            .cpu()
                            .numpy()
                            for i in range(0, len(b), 4096)
                        ]
                    )
                    errors.append(mu.reshape(y.shape) - y)
                    scales.append(x[:, -1, :, 7:14])
                rows.append(
                    [arm, seed, pct, *score(np.stack(errors), np.stack(scales))]
                )
    d = save(rows, "arm seed percent " + metrics, "retained.csv")
    print(
        d.groupby("arm")[["h0", "crps0", "cov0", "mean1_6", "crps6", "cov6"]]
        .mean()
        .round(6)
    )


if __name__ == "__main__":
    run()
