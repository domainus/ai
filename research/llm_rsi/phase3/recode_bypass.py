"""Public red-team challenge. Fit a codebook from service checks alone."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import crew, recoding as r, recoding_compiler as c, recode_learn as l
from . import recode_transfer as t, gradient_trial as gt
from .domain import seed, HERE
from .market_trial import save
from .pilot import digest


def bypass(audit, parent=False):
    """Each peer with <= 1 error casts one vote. Ties use catalog order."""
    names, tab, _ = c.catalog()
    if parent:
        names = r.BASE+names
        tab = np.vstack([*(r.table(x) for x in r.BASE),tab])
    n = len(audit.reports)
    hist = c.histogram(audit.examples.swapaxes(1,2).reshape(-1,r.CHECKS),
                       np.repeat(audit.reports,r.FIELDS,0))
    count = np.zeros(len(names),int)
    for i in range(0,n,8):
        rows = hist[i*r.FIELDS:(i+8)*r.FIELDS]
        scores = abs(rows@tab.T).reshape(-1,r.FIELDS,len(names)).max(1)
        top = scores.argmax(1)
        np.add.at(count,top[scores.max(1)>=r.CHECKS-2],1)
    if parent:
        count[:len(r.BASE)] = 0
    best = np.argsort(-count,kind="stable")[:l.K]
    return tuple(names[k] for k in best), count[best].tolist()


def found(truth,book):
    return sum(any((r.table(a)==r.table(b)).all() for b in book) for a in truth)


def main():
    key = l.KEY
    language = r.targets(key)
    fit = l.exercise(key)[0]
    tic = perf_counter()
    book, votes = bypass(fit.audit,True)
    old = dict(book=book, votes=votes, exact=found(language,book), seconds=perf_counter()-tic)
    print("fit",old,flush=True)
    original = json.loads((HERE/f"recode-children-{key}.json").read_text())
    jobs, cases = [], []
    for i, target in enumerate(original["programs"]["true"]):
        s = seed(key,"challenge",i)
        depth = t.cv.DEPTHS[i%3]
        _,audit,_,_ = t.lesson(s,depth,tuple(target))
        book, votes = bypass(audit)
        noisy = r.teaching(seed(key,"extra",i),tuple(target),3*t.EXAMPLES,r.BASE+language)[0]
        many = c.compile_all(noisy.word,c.teach(noisy,r.BASE))
        job,stats = t.job(s,depth,dict(true=tuple(target),direct=book,more=many))
        k, u, students, levels, _ = job
        students = {a:students[a] for a in ("direct","more")}
        jobs.append((k,u,students,levels,{}))
        cases.append(dict(book=book,votes=votes,found=found(target,book),more=many,
                          exact=int((c.fidelity(target,many)==1).sum()),diagnostics=stats))
    built = perf_counter()-tic
    crew.kernel()
    with ThreadPoolExecutor(5) as pool:
        scores = gt.solve(pool,jobs,t.RUNGS)
    save(HERE/f"recode-bypass-{key}.json",dict(parent=digest(original),fit=old,cases=cases,
         scores=scores,code=sha256((HERE/"recode_bypass.py").read_bytes()).hexdigest(),
         before_assignments=built,seconds=perf_counter()-tic))
    print([sum(row[k] for row in cases) for k in ("found","exact")])
    for name,result in scores.items():
        print(name,result["work"],result["passes"])


if __name__=="__main__":
    main()
