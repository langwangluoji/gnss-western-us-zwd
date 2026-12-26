"""Replicated pair errors and the conditional graph interaction."""
import numpy as np
import pandas as pd
from review_replication import local_score, compare
from replicate_capacity import active


def test_difference_invariance():
    y = np.array([[0.,1.,2.],[3.,7.,np.nan],[0.,1.,4.]])
    e = -0.5 * y
    i,j=np.triu_indices(3,1)
    n,rmse,ratio = local_score(y,e,i,j)
    assert n==7
    np.testing.assert_allclose(rmse, 0.5*np.sqrt((1+4+1+16+1+16+9)/7))
    np.testing.assert_allclose(ratio,0.25)
    n2,r2,v2=local_score(y+np.arange(3)[:,None],e+5,j,i)
    np.testing.assert_allclose([n2,r2,v2],[n,rmse,ratio])


def test_fixed_height_interaction():
    p=active()
    rows=[]
    weights={"111":1,"011":2,"101":4,"001":8,"110":4,"000":6,"attention":3}
    for tag in p.arch:
        for u,o in p.cells:
            for layout in range(3):
                v=weights[tag]+u+o+layout
                rows.append(dict(tag=tag,init=u,order=o,layout=layout,now=v,future=v,pair25=v,pair150=v))
    out=compare(pd.DataFrame(rows))
    assert (out.loc[out.contrast=="GQ_given_H","now"]==3).all()
    assert (out.loc[out.contrast=="111-attention","pair25"]==-2).all()
