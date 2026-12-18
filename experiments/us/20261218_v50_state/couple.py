"""Follow-up: restore the cross-issue joint update around the transport encoder."""

from state import (
    Model as Core,
    here,
    previous,
    tr,
    ev,
    sp,
    extra,
    t,
    np,
    out,
    sys,
    time,
    hashlib,
    Path,
)
import joint

arms = ["coupled"]


class Model(Core):
    def predict(self, x, g, q, active, i):
        return joint.Candidate.forward(
            self, x, g, q, active, i, x.new_full((*q.shape[:2], 336), float("nan"))
        )

    def __init__(self, arm):
        super().__init__("transport")
        self.kind = "joint"
        template = joint.Model("joint")
        for key in ["prior_head", "inject", "correction", "update"]:
            setattr(self, key, getattr(template, key))
        self.register_buffer("eye16", t.eye(16))

    def encode(self, *args):
        h, last, age = super().encode(*args)
        self.ref_hidden = h
        self.ref_last = last
        self.losses.append(self.aux)
        if self.node_update is not None:
            h = h + self.node_update
        return h, last, age

    def forward(self, x, g, q, active, issue, own=None, intervention=""):
        self.layout = active
        self.losses = []
        result = joint.Model.forward(self, x, g, q, active, issue)
        self.penalty = self.penalty + 0.25 * sum(self.losses)
        return result


def check():
    import state

    t.manual_seed(17)
    net = Model("coupled").cuda()
    args, y = state.obs.batch(*(a[0] for a in tr.schedule(17, 8)))
    p, _, par = net(*args)
    (
        p.square().mean()
        + 0.035 * tr.composite(p, par, y, args[2])
        + 0.35 * net.penalty
    ).backward()
    assert all(t.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
    for v in (
        net.dynamics[-1].weight,
        net.analysis.weight_ih,
        net.update[-1].weight,
        net.inject[-1].weight,
        net.head.params[-1].weight,
    ):
        assert v.grad.abs().sum() > 0
    with t.no_grad():
        old = net.prior
        p2, _, par2 = net(*args[:-1], t.randn_like(args[-1]))
        for a, b in zip((p, *par), (p2, *par2)):
            t.testing.assert_close(a, b)
        x = args[0].clone()
        x[..., -1] += 60
        net(x, *args[1:])
        for a, b in zip(old, net.prior):
            t.testing.assert_close(a, b)
    print("passed coupled", flush=True)


if __name__ == "__main__":
    check()
    if sys.argv[1] == "run":
        tr.Memory = Model
        tr.out = out
        tag = out / "coupled_wrapper"
        sig = hashlib.sha256(
            Path(__file__).read_bytes()
            + (here / "state.py").read_bytes()
            + (previous / "joint.py").read_bytes()
            + (here.parent / "20261216_v45_temporal/encoders.py").read_bytes()
        ).hexdigest()
        if tag.exists():
            assert tag.read_text() == sig
        tag.write_text(sig)
        plans = {s: tr.schedule(s, 26000) for s in [17, 42]}
        for arm in arms:
            for seed in [17, 42]:
                folder = out / f"{arm}_{seed}"
                if not (folder / "done").exists():
                    start = time.monotonic()
                    tr.train(seed, arm, plans[seed])
                    (folder / "seconds").write_text(str(time.monotonic() - start))
                dest = folder / "dense"
                dest.mkdir(exist_ok=True)
                if not (dest / "errors.npz").exists():
                    net = Model(arm).cuda().eval()
                    net.load_state_dict(
                        t.load(
                            folder / "final.pt", map_location="cpu", weights_only=True
                        )
                    )
                    sp["layouts"].update(extra)
                    ev.layouts = list(extra)
                    try:
                        e = ev.assess(net, dest)
                    finally:
                        ev.layouts = tr.layouts
                    assert np.all(
                        np.isfinite(e)
                        == np.isfinite(np.load(folder / "errors.npz")["errors"][0])
                    )
                    np.savez(
                        dest / "tmp.npz", errors=e, origins=tr.orig, layouts=list(extra)
                    )
                    (dest / "tmp.npz").replace(dest / "errors.npz")
                    del net
                t.cuda.empty_cache()
