"""Secondary numerical diagnostic. Recompute prior111 alone at 223 query locations."""
from score_update import panels, SEEDS, OUT, build, t, np, pd, macro, LEADS, table


@t.inference_mode()
def compare():
    t.backends.cuda.matmul.allow_tf32 = True
    t.set_num_threads(1)
    archived = pd.read_csv(OUT/"update_members.csv").query("model=='prior111'").set_index(["seed","layout"])
    rows = []
    for seed in SEEDS:
        net = build("111",seed)
        for layout,ts,x,g,q,y in panels():
            g,q = [t.as_tensor(a,device="cuda",dtype=t.float32).expand(6,-1,-1) for a in (g,q)]
            active = t.ones(g.shape[:2],dtype=t.bool,device="cuda")
            values = []
            for issue,a in zip(ts.reshape(-1,6),np.split(x,30),strict=True):
                old = t.as_tensor(a,device="cuda",dtype=t.float32)
                old = t.nn.functional.pad(old[...,:-1],(1,0),value=t.nan)
                p = net(old,g,q,active,t.as_tensor(issue,device="cuda")-1)[0]
                values.append((p[...,1:]*45+80).cpu().numpy())
            old = archived.loc[(seed,layout),LEADS].to_numpy(float)
            diff = macro(np.concatenate(values)-y)-old
            rows.append(dict(seed=seed,layout=layout,**dict(zip(LEADS,diff))))
    result = pd.DataFrame(rows)
    table(OUT/"prior_223_minus_405.csv", result)
    print(result.to_string(index=False))


if __name__=="__main__":
    compare()
