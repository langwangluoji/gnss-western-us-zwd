import unittest
import numpy as np
import torch as t
from line_model import LagBank,SCENES,simulate,oracle,VAR


class TestLine(unittest.TestCase):
    def test_oracle(self):
        for scene in SCENES:
            x,y,sign = simulate(np.random.default_rng(880),30000,scene)
            mu,v,p = oracle(x)
            m,_,_ = oracle(x,sign)
            self.assertLess(abs(((mu-y)**2-v).mean()),.018)
            self.assertLess(abs(((m-mu)*(m-y)).mean()),.012)
            if scene=="cue_off":
                np.testing.assert_allclose(p,.5)
            if scene=="east":
                np.testing.assert_allclose(v,1-1/VAR)
                np.testing.assert_allclose(mu,x[:,0,:4]/VAR,atol=1.e-6)
            if scene=="empty":
                np.testing.assert_allclose(mu,0)
                np.testing.assert_allclose(v,1)
            if scene=="hidden":
                self.assertGreater(((p[:,0]>.5)==(sign>0)).mean(),.80)

    def test_bank(self):
        t.set_num_threads(1)
        x,_,_ = simulate(np.random.default_rng(777),128,"hidden")
        for a in "ABCD":
            for k in (1,4):
                net = LagBank(a,k)
                u = t.from_numpy(x)
                y = net(u)
                t.testing.assert_close(net(u,"split4"),y)
                y.sum().backward()
                self.assertTrue(all(p.grad is not None and t.isfinite(p.grad).all()
                                    for p in net.parameters() if p.requires_grad))
                t.testing.assert_close(net(t.zeros_like(u)),t.zeros_like(y))
                if a in "AB":
                    east = simulate(np.random.default_rng(333),128,"east")[0]
                    x0=t.from_numpy(east)
                    x1=x0.clone()
                    x1[:,:,:4]*=3
                    t.testing.assert_close(net(x1),3*net(x0))

    def test_geometry(self):
        for scene in ("block","scattered"):
            x,y,d=simulate(np.random.default_rng(239),512,scene,0.)
            assert np.all(x[:,:,4:8].sum(-1)==2)
            for i in range(512):
                z=x[i,int(d[i]<0)]
                y0=y[i] if d[i]>0 else y[i,::-1]
                np.testing.assert_allclose(z[:4],y0*z[4:8])


if __name__=="__main__":
    unittest.main()
