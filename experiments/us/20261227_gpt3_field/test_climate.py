"""Synthetic tests, no private station data or GPU needed."""
import numpy as np
import torch as t
from climate import Calendar, number, START, transport, Seasonal
from reuse import original


def test_calendars():
    times = np.array(["2016-01-01","2016-02-29","2016-12-31","2017-01-01","2019-12-31"],
                     dtype="datetime64[h]").astype(np.int64)
    assert times[0]==START
    np.testing.assert_array_equal(number(times),[0,59,365,0,364])


def test_mapping_and_age():
    pos=t.tensor([[2.,0.,2.],[2.,0.,1.],[0.,0.,0.]])
    field=t.tensor([[1.,2.,3.],[4.,5.,6.]])
    c=Calendar(pos,field,np.arange(2),"cpu")
    t.testing.assert_close(c(pos,START+1-t.tensor([1,0,1])),t.tensor([1.,5.,3.]))
    assert c(pos+1,t.tensor([START])).isnan().all()
    assert c(pos,t.tensor([START-1])).isnan().all()


def test_limits():
    bq=t.tensor([[82.]])
    br=t.tensor([[[50.,50.]]])
    z=br+10.
    L=t.tensor([[[1.4,1.]]])
    old=(z*L-80)/45
    assert t.equal(transport(old,L,br,bq,0.),old)
    t.testing.assert_close(transport(old,L,br,bq,1.)*45+80,82+(z-br)*L)
    a=t.tensor(0.,requires_grad=True)
    transport(old,L,br,bq,a).sum().backward()
    assert a.grad>0


def test_mask_and_grad():
    t.set_num_threads(1)
    t.manual_seed(17)
    pos=t.randn(75,8)*.1
    c=Calendar(pos,t.rand(1,75)*60+50,np.zeros(500,dtype=np.int64),"cpu")
    g,q=pos[None,:70],pos[None,70:]
    x=t.rand(1,70,337)*90+35
    x[:,:4,-5:]=t.nan
    active=t.arange(70)[None]<66
    h=t.tensor([START+450])
    net=Seasonal(c)
    old=original.Experiment("111")
    assert net.strength.item()==0
    old.load_state_dict({k:v for k,v in net.state_dict().items() if k!="strength"})
    p=net(x,g,q,active,h)[0]
    t.testing.assert_close(p,old(x,g,q,active,h)[0],atol=0,rtol=0)
    p.square().mean().backward()
    assert net.strength.grad.isfinite() and net.strength.grad!=0
    with t.no_grad():
        net.strength.fill_(1.)
        v=net(x,g,q,active,h)[0]
        x[:,66:]=500
        t.testing.assert_close(v,net(x,g,q,active,h,t.randn(1,5,168))[0],atol=0,rtol=0)
        assert not t.equal(v,p)
