"""Rebuild public programs, lessons and calibration. Independently verify collision bits."""

import json

import numpy as np

from . import cascade_trial as u, glossary_check as previous
from .scope_validate import unpack

c,s,e,f,q = u.c,u.s,u.e,u.fit,u.q


def probes(logs,rooms,eps):
    for log in logs.values():
        for j,((m,y),book) in enumerate(zip(rooms,log["books"],strict=True)):
            i = np.array(book["indices"])
            assert i.dtype.kind in "iu" and i.shape==(f.WIDTH*f.STEPS,)
            assert len(np.unique(i))==len(i) and i.min()>=0 and i.max()<len(m.left)
            a,b = m.left[i],m.right[i]
            s.sql_check(y,a,b)
            flips = [np.random.default_rng(s.task.seed("cascade-flip",u.SOURCE,j,g))
                     .random(f.WIDTH)<eps for g in range(f.STEPS)]
            np.testing.assert_array_equal(unpack(book,"truth"),y[a]==y[b])
            np.testing.assert_array_equal(unpack(book,"bits"),(y[a]==y[b])^np.concatenate(flips))


def verify(item,inputs,source,reset,cases,cal):
    assert item["keys"]==u.KEYS and item["code"]==u.code()
    eps = s.EPS[item["mode"]]
    programs,logs = f.train(source,u.SOURCE,eps)
    assert item["logs"]==logs
    probes(logs,source,eps)
    scores = item["scores"]
    assert set(item["books"])==set(scores)=={"0","1"}
    for j,(m,y) in enumerate(reset):
        books = item["books"][str(j)]
        rows = scores[str(j)]
        assert set(books)==set(programs) and set(rows)==set(programs)|{"extra"}
        for name,program in programs.items():
            model,i,z = u.transmit(m,program)
            assert len(np.unique(i))==c.LESSONS
            assert books[name]==u.lesson(m,y,model,i,z)
            v = (e.normalized(inputs[0],model.context),e.normalized(inputs[1],model.terms))
            w = e.calibrate(cal,model,v)
            for k in (["g0","extra"] if name=="g0" else [name]):
                np.testing.assert_allclose(rows[k]["calibration"],w,atol=1.e-10,rtol=0.)
                previous.deployment(rows[k],str(j)+k,model,inputs,k=="extra",cases)
    assert item["result"]==u.judge(scores,item["books"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    inputs = u.t.inputs()
    ensure = [u.group(inputs,[0,1],u.SOURCE),u.group(inputs,[5,6],u.RESET),
              e.panel(inputs[0],u.DEPLOY,q.VENDORS,7,64),e.panel(inputs[0],u.CAL,e.N_CAL,4,1)]
    for mode in s.EPS:
        item = json.loads(u.path(mode).read_bytes())
        assert item["mode"]==mode
        verify(item,inputs,*ensure)
        print(mode,item["result"]["gates"])
