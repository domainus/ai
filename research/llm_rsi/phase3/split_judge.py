"""Choose a new graph verifier by predicting a view it did not see."""
from dataclasses import dataclass

import numpy as np
import torch as T

from . import split_graph as s, twins as t
from .domain import seed
from .patches import Author

P = .75
STEPS, FIT, WORLDS, LR = 6,4,4,.05
DEFAULT = "E4"*3
NONE = "uniform"


class AuthorTests(Author):
    grammar = (t.LEVELS,t.GAIN)*3+("|"," ")
    distinct = ()
    window = 512

    def propose(self,key,g):
        ideas = ("Make diffuse forecasts when scores are weak.",
                 "Let compatible choices correct moderately noisy scores.",
                 "Preserve uncertainty. A severe wrong forecast is expensive.",
                 "Use neighbors to screen surprisingly high scores.",
                 "Consider sharper scores if calibration is now strong.",
                 "Try a final refinement with high precision.")
        text = f"""Design a probabilistic grader for other algorithms. A puzzle has 16 sites with 16 options at each. Each pair of sites has a compatibility matrix with link probability .75 and a guaranteed link joining the two intended options. Scores estimate which option is intended. The grader predicts pairs of intended options to teach later revisions. Score quality varies. The first step starts at softmax(beta times score). At each of THREE steps, replace all distributions by softmax(beta times score + gain times total probability of compatible neighbors divided by .75). Your forecast of a pair is the product of the two final probabilities. Aim for minimum squared error.
Write three pairs of a letter and a digit. A=0 B=.2 C=.4 D=.65 E=1 F=1.5 G=2.25 H=3 for beta. Digits 1 to 9 set gain to digit/4. {ideas[g]} End with |."""
        return self.draw(key,g,text)[1]


def offer(key,g,trace):
    model = [row[:6] for row in trace["raw"]]
    if len(model)!=6 or any(row[6:]!="| " for row in trace["raw"]):
        raise ValueError("proposal count")
    rng = np.random.default_rng(seed(key,"split-random",g))
    return dict(model=model,random=["".join(rng.choice(list(d)) for d in
                                           AuthorTests.grammar[:6]) for _ in model])


@dataclass
class Data:
    lesson: s.Lesson
    judge: T.Tensor
    truth: T.Tensor
    ideal: T.Tensor


def school(key,p=P):
    js = [t.law((key,i)) for i in range(WORLDS)]
    rows,truths = zip(*(s.episode((key,i),j) for i,j in enumerate(js)))
    x,v = s.present(rows,p)
    return Data(x,v,T.from_numpy(np.stack(truths)),T.from_numpy(np.stack(js)))


def reference(key,drill,mode):
    """Separate transfer check. One fresh probe board per calibration board."""
    # This score is linear in the predicted skew map.
    degree = []
    for i,j in enumerate(drill.ideal.numpy()):
        row,_ = s.episode((key,"jury",i),j)
        x,z,a,_ = row
        d = a.sum(-1).reshape(len(a),s.K,s.M)
        v = ((d-d.mean(-1,keepdims=True)).reshape(len(a),1,-1)@z)[:,0]
        degree.append(x.T@v)
    if mode=="strong":
        return drill.ideal
    if mode!="blind":
        raise ValueError("unknown grading")
    return T.from_numpy(np.stack(degree))


def posterior(lesson,matrix,code):
    h = s.scores(lesson,matrix)
    if code==NONE:
        return T.full_like(h,1./s.M)
    if len(code)!=6:
        raise ValueError("grader")
    abc = t.parse(code+"A1")[:3]
    q = (abc[0][0]*h).softmax(-1)
    for b,g in abc:
        q = (b*h+(g/lesson.p)*s.vote(lesson.solve,q)).softmax(-1)
    return q


def quality(lesson,q,judge,labels=None):
    """Negative Brier loss up to a constant, averaged over ordered site pairs."""
    if labels is not None:
        hot = T.nn.functional.one_hot(labels,s.M).to(q.dtype)
        u = (q*hot).sum(-1)
        hit = u*(u.sum(-1,keepdim=True)-u)
    else:
        p = t.P/lesson.p
        hit = ((q*s.vote(judge,q)).sum(-1)-(s.K-1)*p)/(1.-p)
    m = q.square().sum(-1)
    penalty = m*(m.sum(-1,keepdim=True)-m)
    return (2*hit-penalty).mean()/(s.K-1)


def select(cal,teacher,codes,mode):
    with T.no_grad():
        matrix = s.program(cal.lesson,teacher)
        labels = cal.truth if mode=="strong" else None
        score = {}
        for code in dict.fromkeys(codes):
            q = posterior(cal.lesson,matrix,code)
            score[code] = float(quality(cal.lesson,q,cal.judge,labels))
    return max(score,key=score.get),score


def target(fit,teacher,code,mode):
    if mode=="direct":
        return fit.ideal
    with T.no_grad():
        matrix = s.program(fit.lesson,teacher)
        q = posterior(fit.lesson,matrix,code)
        labels = fit.truth if mode=="strong" else None
        return s.matrix_target(fit.lesson,q,fit.judge,labels)
