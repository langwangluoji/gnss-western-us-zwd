import numpy as np
from radius import group_mask, removal_masks, LIMIT


def test_discard_is_query_specific_and_controls_stratify():
    d = np.full((7, 32), 100.0)
    d[0, :2] = [12.0, 24.0]
    d[0, 17] = 34.0
    d[2, 4:6] = [39.0, 50.0]
    d[3, :3] = [25, 30, 40]
    d[4, :2] = [12.0, 24.0]
    d[4, 17] = 34.0
    d[6, 19:] = 15.0
    good = np.arange(32) < 17
    masks = removal_masks(d, good, 777)
    np.testing.assert_equal(masks[0], d < LIMIT)
    np.testing.assert_equal(masks[0][:, good].sum(1), masks[1][:, good].sum(1))
    np.testing.assert_equal(masks[0].sum(1), masks[1].sum(1))
    assert masks[1, 2, :].sum() == 1
    assert (masks[0, 0] & masks[1, 0]).sum() == 0
    assert (masks[0, 6] & masks[1, 6]).sum() == 11
    np.testing.assert_equal(masks[:, 0], masks[:, 4])
    counts = np.zeros((2, 7), int)
    for keep, ids, key in group_mask(masks):
        for a, j, k in key:
            counts[a, j] += 1
            assert ids[k] == j
            np.testing.assert_equal(~keep, masks[a, j])
    np.testing.assert_equal(counts, masks.any(-1).astype(int))


def test_order_independent_of_target_evaluations():
    rng = np.random.default_rng(68)
    x = rng.uniform(0.0, 400.0, (11, 50))
    valid = rng.random(50) > 0.3
    z = removal_masks(x, valid, 859)
    np.testing.assert_equal(z[:, ::-1], removal_masks(x[::-1], valid, 859))
