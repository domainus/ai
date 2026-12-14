"""Independent public readback for 38C. No rerun of the selection experiment."""

import json

import numpy as np

from . import carry_check, refit_trial as trial

q, r = trial.q, trial.r


def orders(raw):
    return {k: np.frombuffer(bytes.fromhex(z["order"]), dtype="u1").reshape(-1,8)
            for k,z in raw["actions"].items()}


def verify(data):
    assert data["code"]==trial.code()
    modes=data["modes"]
    assert set(modes)==set(q.t.MODES)
    role=np.argsort(r.task.storage())//r.task.enc.ALIASES
    for mode,eps in q.t.MODES.items():
        v=modes[mode]
        assert trial.pool(v["records"])==v["rates"]
        assert set(map(int,v["records"]))==set(trial.SIZES)
        for b in trial.SIZES:
            rows=v["records"][str(b)]
            assert len(rows)==trial.BLOCKS
            for rep,z in enumerate(rows):
                key=(trial.FIT,b,rep)
                s,target=r.school(key,[5,6],8,b)
                bits=r.answers(target,key,eps)[1]
                assert q.pack(bits)==z["replies"]
                h=orders(z)
                assert set(h)=={"start","fixed","refit","stable"}
                assert all((np.sort(o)==np.arange(8)).all() for o in h.values())
                assert all(np.isin((o!=h["start"]).sum(1),[0,2]).all() for o in h.values())
                for family in ("old","random","truth"):
                    if family in z:
                        a=z[family]
                        assert a["min_slack"]>=-1.e-7 and a["new"]==a["old"]+a["miss"]
                        assert 0<=a["dual"]<=a["locked"]<=b
                if eps==0:
                    for k,o in h.items():
                        count=(role[s.x]==np.take_along_axis(role[s.a],o,1)).sum()
                        assert z["actions"][k]["correct"]==2*count
        for table in v["deploy"].values():
            for z in table.values():
                carry_check.verify_row(z,False)
    assert data["gates"]==trial.screen(data["model"],modes)


def full_swap(x,y,order,lam):
    """Direct positive-definite factorization for every swap of one company."""
    b,n,_,d=x.shape
    def loss(o):
        old=y[np.arange(b)[:,None],o]
        val=0.
        for view in (x+old,x-old):
            a=view.reshape(-1,d)
            g=a.T@a/2+lam*np.eye(d)
            val+=2*np.log(np.linalg.cholesky(g).diagonal()).sum()
        return val
    base=loss(order)
    best=0.
    winner=order.copy()
    for i,j in zip(*np.triu_indices(n,1)):
        alt=order.copy()
        alt[0,i],alt[0,j]=order[0,j],order[0,i]
        change=loss(alt)-base
        if change<best:
            best,winner=change,alt
    return winner[0]


def spot(data):
    v=q.lesson_rule.load().x.astype(float)
    for mode,eps in q.t.MODES.items():
        for b in trial.SIZES:
            row=data["modes"][mode]["records"][str(b)][0]
            x,y,book=trial.a.sample(v,(trial.FIT,b,0),b,[5,6],eps)
            h=orders(row)
            for k,lam in (("refit",trial.RIDGE),("stable",.5)):
                assert np.array_equal(full_swap(x,y,h["start"],lam),h[k][0])
            for k,o in h.items():
                assert (o[...,None]==trial.a.actual(book)).sum()==row["actions"][k]["correct"]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    record=json.loads(trial.NAME.read_bytes())
    json.dumps(record,allow_nan=False)
    verify(record)
    spot(record)
    print("probe bits, edit shapes, clean counts, 28 full swap menus, deployment and gates agree")
