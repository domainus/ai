"""Shared public SQL workloads. Every practice measurement is an aggregate scalar."""

from dataclasses import dataclass

import numpy as np

from . import breed_sql as sql, write_rule as rule
from .domain import seed


@dataclass(frozen=True)
class Workshop:
    practice: np.ndarray
    clients: np.ndarray
    policy: np.ndarray
    tape: rule.Tape

    def score(self,words,mode,client=False):
        if words.dtype!=bool or words.shape[0]!=len(self.policy):
            raise ValueError("SQL words")
        if mode not in ("strong","blind"):
            raise ValueError("feedback")
        wrong=sql.mask(words)^self.policy[:,None]
        reports=self.clients if client else self.practice
        error=wrong[...,None]&reports[:,None]
        if mode=="strong":
            return np.ldexp(1.,-np.bitwise_count(error).astype(np.int16)).mean(-1)
        return (error==0).mean(-1)


def school(key,n,sizes,tries=1):
    rng=np.random.default_rng(seed("customers",key))
    jobs=np.stack([sql.jobs(rng,n,k,64) for k in sizes]).repeat(tries,0)
    policy=sql.mask(rng.integers(0,2,(len(sizes),n),dtype=np.uint8)).repeat(tries)
    return Workshop(jobs[:,:32],jobs[:,32:],policy,rule.tape(seed("tests",key),len(jobs),n))


def planners(programs,bank,mode,strength=rule.GUIDE):
    """Same 48 random perturbations for each policy on each fresh installation."""
    b=len(bank.policy)
    count=len(programs)
    def feedback(x):
        folded=x.reshape(count,b,-1,x.shape[-1]).transpose(1,0,2,3)
        f=bank.score(folded.reshape(b,count*rule.WIDTH,-1),mode)
        return f.reshape(b,count,-1).transpose(1,0,2).reshape(b*count,-1)
    inputs=rule.Tape(np.tile(bank.tape.initial,(count,1)),np.tile(bank.tape.noise,(count,1,1)))
    result,_,_=rule.run(programs.repeat(b,axis=0),inputs,feedback,strength)
    return result.reshape(count,b,-1).transpose(1,0,2)


def grade(programs,bank,mode):
    answers=planners(programs,bank,mode)
    # For optimization, grade the final choice once on disjoint customer reports.
    return bank.score(answers,"blind",True).mean(0)
