"""Run with Python -B test_planar.py. Pure synthetic CPU checks."""

import unittest
import numpy as np
import torch as t

import planar
import planar_field as f
import planar_score as score


class Synthetic(unittest.TestCase):
    def test_support(self):
        for template in (0, 7, 21, 80, 81):
            for network in f.NETWORKS:
                a, b = (f.layout(template, network, gap) for gap in f.GAPS)
                np.testing.assert_array_equal(a.xy, b.xy)
                np.testing.assert_array_equal(a.q, b.q)
                np.testing.assert_allclose(np.linalg.norm(a.q[::2]-a.q[1::2], axis=1),
                                           f.DISTANCE)
                np.testing.assert_array_equal(a.mask.sum(1), b.mask.sum(1))
                np.testing.assert_array_equal(a.mask[:, ::-1].argmax(1),
                                              b.mask[:, ::-1].argmax(1))
                shared = a.mask.any(1)
                self.assertEqual(shared.sum(), 12 if network == "thin" else 24)
                for mask, contiguous in ((a.mask, False), (b.mask, True)):
                    for row in mask[shared]:
                        omitted = f.HOURS[(~row) & (f.HOURS <= -3)]
                        self.assertEqual(omitted.size, 4)
                        self.assertTrue((np.diff(omitted) == 1).all() if contiguous
                                        else (np.diff(omitted) > 1).all())
            full = f.layout(template, "even", "dispersed")
            thin = f.layout(template, "thin", "dispersed")
            self.assertFalse((thin.mask & ~full.mask).any())
            np.testing.assert_array_equal(thin.xy, full.xy)
            np.testing.assert_array_equal(full.mask,
                                          f.layout(template, "cluster", "dispersed").mask)

    def test_gaussian(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 5))
        q = rng.normal(size=(7, 5))
        y = rng.normal(size=(5, 3))
        ll, mu, var = f.gaussian_condition(x, y, q)
        c = x @ x.T + np.eye(3) * f.NOISE**2
        cross = q @ x.T
        ref = np.linalg.solve(c, y.T)
        np.testing.assert_allclose(ll, -0.5 * (np.linalg.slogdet(c)[1] + (ref*y.T).sum(0)))
        np.testing.assert_allclose(mu, (cross @ ref).T)
        np.testing.assert_allclose(var, np.diag(q @ q.T - cross @ np.linalg.solve(c, cross.T)))

    def test_oracle(self):
        grid = f.layout(80, "even", "snapshot")
        latent = f.draw(np.random.default_rng(42), 16)
        a = f.observe(grid, latent, 60, 18)
        b = f.observe(grid, latent, 60, 18, True)
        np.testing.assert_array_equal(a.obs, b.obs)
        np.testing.assert_allclose(a.latent[..., 0], b.latent[..., 0], atol=1e-10)
        ma = f.condition(grid, a.obs, a.direction)
        mb = f.condition(grid, b.obs, b.direction)
        np.testing.assert_array_equal(ma.mean, mb.mean)
        np.testing.assert_allclose(ma.direction_prob[:, 0], 0.25)
        np.testing.assert_allclose(ma.direction_prob[:, 1:], 3 / 16)
        np.testing.assert_allclose(ma.mean[..., 0], ma.known_direction[..., 0])
        self.assertTrue((ma.point_variance > 0).all() and (ma.pair_variance > 0).all())
        self.assertTrue(np.min(ma.pair_variance) < np.max(ma.pair_variance))
        with self.assertRaises(ValueError):
            f.condition(grid, np.zeros_like(a.obs), a.direction)

    def test_single_report_posterior(self):
        """One measurement leaves both length scales equally likely."""
        grid = f.layout(81, "even", "snapshot")
        grid.mask[:] = False
        grid.mask[0, -1] = True
        obs = np.full((2,) + grid.mask.shape, np.nan, dtype="f4")
        y = np.array([-31., 15.])
        obs[:, 0, -1] = y + f.MEAN
        post = f.condition(grid, obs, np.array([0, 2]))
        # Compute kernel entries directly from the cosine difference identity.
        diff = grid.q - grid.xy[0]
        var_obs = f.STD**2 + f.NOISE**2
        kernel = lambda d, L: f.STD**2 * np.cos((d / L) @ f.FREQ.T).mean(-1)
        for paired in (False, True):
            means, variances = [], []
            for length in f.SCALES:
                cross = kernel(diff, length)
                prior = f.STD**2
                if paired:
                    cross = cross[::2] - cross[1::2]
                    prior = 2*(prior - kernel(diff[::2] - diff[1::2], length))
                means.append(y[:, None] * cross / var_obs)
                variances.append(prior - cross**2 / var_obs)
            variance = np.mean(variances, axis=0) + np.var(means, axis=0)
            pred = f.pairs(post.mean) if paired else post.mean - f.MEAN
            est = post.pair_variance if paired else post.point_variance
            np.testing.assert_allclose(pred[..., 0], np.mean(means, axis=0), atol=1e-10)
            np.testing.assert_allclose(est[..., 0], variance, atol=1e-10)

    def test_intervention_and_paired_inference(self):
        direction = np.tile(np.arange(1, 5), 4)
        ids = score.donor_ids(direction)
        np.testing.assert_array_equal(np.sort(ids), np.arange(len(ids)))
        np.testing.assert_array_equal(direction[ids], direction)
        self.assertFalse(np.any(ids == np.arange(len(ids))))
        with self.assertRaises(ValueError):
            score.donor_ids(np.array([1, 2, 1]))
        w = score.resample(n=8, draws=256)
        np.testing.assert_allclose(w[:, :8].sum(1), 0.5)
        np.testing.assert_allclose(w[:, 8:].sum(1), 0.5)
        # A negative pooled effect alone does not meet the two-seed rule.
        losses = np.full((2, 2, 2, 2, 16), 12.)
        slopes = np.array([[[-4., -4.], [-2., 1.]], [[1., -2.], [1., -2.]]])
        losses[:, 1] += slopes[..., None] * np.linspace(0.8, 1.2, 16)
        stats = score.primary(losses, w)
        np.testing.assert_allclose([r["delta_mse"] for r in stats], [-3., -1.5, 1., -2., -4., 0.5])
        self.assertEqual([r["support_benefit"] for r in stats], [1, 0, 0, 1, "", ""])

    def test_same_information(self):
        grid = f.layout(80, "even", "contiguous")
        sample = f.observe(grid, f.draw(np.random.default_rng(41), 2), 135, 18)
        obs, xy, q, issue = (t.from_numpy(x) for x in (
            sample.obs, np.stack([grid.xy]*2).astype("f4"),
            np.stack([grid.q]*2).astype("f4"), sample.issue))
        x, g, target, active, _ = planar.expand(obs, xy, q, issue)
        np.testing.assert_array_equal(x.numpy()[:, :24, f.HOURS + 336], sample.obs)
        self.assertEqual(int(x.isfinite().sum()), 2 * grid.mask.sum())
        self.assertEqual(int(active.sum()), 2 * 24)
        t.testing.assert_close(g[:, :24, :2], xy/1000)
        t.testing.assert_close(target[..., :2], q/1000)

    def test_motion_identity(self):
        d = f.AXES[1]
        positions = np.array([[-15., 25.], [100., 45.]])
        moved = f.basis(positions + 36 * d, np.array([3.]), 60, 12, 1)
        start = f.basis(positions, np.array([0.]), 60, 12, 1)
        np.testing.assert_allclose(moved, start)
        np.testing.assert_allclose((start ** 2).sum(-1), f.STD ** 2)

    def test_paired_step(self):
        arrays, ha = planar.dataset("train", 17, "cpu", 72)
        _, hb = planar.dataset("train", 17, "cpu", 72)
        self.assertEqual(ha, hb)
        _, hd = planar.dataset("monitor", 701, "cpu", 72)
        self.assertNotEqual(ha, hd)
        for backbone in planar.BACKBONES:
            initial = []
            for variant in planar.VARIANTS:
                t.manual_seed(17)
                model = planar.make(backbone, variant)
                opt = t.optim.AdamW(model.parameters(), lr=0.0003)
                batch = [u[:4] for u in arrays]
                loss, norm = planar.clipped_step(model, opt, batch)
                initial.append(loss.item())
                self.assertTrue(np.isfinite(norm.item()))
                self.assertGreater(model.history_read.gate.grad.norm().item(), 0)
                opt.step()
                loss, norm = planar.clipped_step(model, opt, batch)
                self.assertGreater(model.history_read.key[0].weight.grad.norm().item(), 0)
                self.assertTrue(np.isfinite(norm.item() + loss.item()))
            self.assertAlmostEqual(*initial, places=5)


if __name__ == "__main__":
    t.set_num_threads(2)
    unittest.main()
