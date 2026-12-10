import torch
import pytest
from gnss_field.ground_field.sobolev import pair_difference_loss


def test_signed_pair_residual_and_missing_labels():
    p = torch.tensor([[[1., 2.], [3., 9.], [100., 100.]]], requires_grad=True)
    y = torch.tensor([[[0., 0.], [0., float('nan')], [0., 0.]]])
    geo = torch.tensor([[[0., 0.], [.05, 0.], [1., 0.]]])
    loss = pair_difference_loss(p, y, torch.isfinite(y), geo)
    assert loss.item() == 4.
    loss.backward()
    assert torch.isfinite(p.grad).all()
    assert p.grad[0, 2].abs().sum() == 0


def test_common_offset_permutation_and_empty_edges():
    y = torch.randn(1, 4, 7)
    geo = torch.tensor([[[0., 0.], [.05, 0.], [.1, 0.], [.2, 0.]]])
    mask = torch.ones_like(y, dtype=torch.bool)
    p = (y + 2).requires_grad_()
    assert pair_difference_loss(p, y, mask, geo) < 1e-12
    p = torch.randn_like(y, requires_grad=True)
    order = [2, 0, 3, 1]
    a = pair_difference_loss(p, y, mask, geo)
    b = pair_difference_loss(p[:, order], y[:, order], mask[:, order], geo[:, order])
    torch.testing.assert_close(a, b)
    zero = pair_difference_loss(p, y, mask & False, geo)
    zero.backward()
    assert zero == 0 and torch.isfinite(p.grad).all()


def test_pilot_receipt_rejects_changed_contract(tmp_path):
    from research.ground_field_v2.sobolev_trial import validate_existing_contract
    path = tmp_path / 'activation.json'
    path.write_text('{"seed": 17}')
    validate_existing_contract(path, {'seed': 17})
    with pytest.raises(ValueError, match='contract'):
        validate_existing_contract(path, {'seed': 42})
    assert path.read_text() == '{"seed": 17}'


def test_mean_objective_opt_in():
    from gnss_field.ground_field.sobolev import mean_objective
    p = torch.tensor([[[1.], [3.]]])
    y = torch.zeros_like(p)
    mask = torch.ones_like(p, dtype=torch.bool)
    geo = torch.tensor([[[0., 0.], [.05, 0.]]])
    assert mean_objective(p,y,mask,geo) == 5
    assert mean_objective(p,y,mask,geo,.25) == 6
