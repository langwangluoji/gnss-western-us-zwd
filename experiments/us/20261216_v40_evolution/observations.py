from run import t, np, z, g, d, hours, orig, sp, layouts, gd, gpu, future, cfg

past336 = gpu(np.arange(-335, 1))


def read_history(pos, c):
    ts = pos + past336
    return z[ts.clamp_min(0), c].masked_fill(ts < 0, float("nan"))


strict_past = gpu(np.arange(-168, 0))


def station_history(array, pos, ids):
    ts = pos + strict_past
    return array[ts.clamp_min(0), ids].masked_fill(ts < 0, float("nan"))


def batch(c, m, q, i):
    pos = i[:, None, None] - int(hours[0])
    x = read_history(pos, c[:, :, None])
    y = z[pos + future, q[:, :, None]]
    return (x, g[c], g[q], m, i, station_history(z, pos, q[:, :, None])), (y - 80) / 45


@t.no_grad()
def evaluate(net, full=False, mode=""):
    errs = []
    for name in layouts:
        if not full and not name.endswith("0.2"):
            continue
        ids = gpu(sp["layouts"][name])
        assert np.isin(sp["layouts"][name], sp["fit"]).all()
        ii = gpu(orig if full else orig[cfg["monitor_indices"]])
        rows = []
        for h in ii.split(6):
            pos = h[:, None, None] - int(hours[0])
            x = read_history(pos, ids[:, None])
            y = gd[pos + future].transpose(1, 3).squeeze(3)
            p = net(
                x,
                g[ids].expand(len(h), -1, -1),
                d.expand(len(h), -1, -1),
                t.ones_like(x[:, :, 0], dtype=t.bool),
                h,
                station_history(gd, pos, gpu(np.arange(len(d)))[:, None]),
                mode,
            )[0]
            rows.append(p * 45 + 80 - y)
        errs.append(t.cat(rows))
    e = t.stack(errs).cpu().numpy()
    assert np.isfinite(e).any()
    return e
