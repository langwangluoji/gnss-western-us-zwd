import torch
from gnss_field.ground_field.v26 import trends, mixed_objective, mean_objective


def test_trends_mask_and_lags():
    t = torch.ones(1, 2, 72, 10)
    t[..., 0] = torch.arange(72)
    t[:, 0, -4, 1] = 0
    t[:, 0, -25, 1] = 2/3
    keep = torch.tensor([[True,False]])
    before = trends(t, keep)
    t[:, 0, -4, 0] = float('nan')
    t[:, 1] = float('nan')
    torch.testing.assert_close(trends(t, keep), before)
    torch.testing.assert_close(before[0,0], torch.tensor([1,0,6,12,24,1,0,1,1,2/3]))
    assert not before[0,1].any()


def test_mixed_two_stations_and_missing_endpoint():
    p = torch.zeros(1,2,7)
    p[0,:,6] = torch.tensor([3.,1.])
    p.requires_grad_()
    g = torch.zeros(1,2,8)
    g[0,1,0] = .02
    y = torch.zeros_like(p)
    mask = torch.ones_like(y,dtype=torch.bool)
    def extra():
        return mixed_objective(p,y,mask,g)-mean_objective(p,y,mask,g,.25)
    torch.testing.assert_close(extra(),torch.tensor(.05*10/12+.1*4))
    y[0,1,6] = float('nan')
    torch.testing.assert_close(extra(),torch.tensor(.05*9/11))
    mask.zero_()
    loss = mixed_objective(p,y,mask,g)
    loss.backward()
    assert loss.item()==0 and torch.isfinite(p.grad).all()
