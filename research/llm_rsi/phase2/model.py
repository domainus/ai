"""Causal policy and learned judges. No evaluator, arithmetic features or solution tables."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from .syntax import ACTIONS, CARD, CONTEXT, DIGIT, GO, NUMBERS, PAD, PREFIX, SLOTS, STEPS, TARGET, VOCAB


@dataclass(frozen=True)
class Shape:
    layers: int = 8
    width: int = 768
    heads: int = 12
    outputs: int = ACTIONS

    def __post_init__(self):
        if self.layers <= 0 or self.width <= 0 or self.heads <= 0 or self.width % self.heads:
            raise ValueError("invalid attention shape")
        if self.outputs not in (4, ACTIONS):
            raise ValueError("unknown readout")

    def flops(self, tokens=CONTEXT):
        """Nominal causal GEMMs. One multiply-add counts twice."""
        d = self.width
        return self.layers*(24*tokens*d*d+2*tokens*(tokens+1)*d)+2*tokens*d*self.outputs


class Block(nn.Module):
    def __init__(self, shape):
        super().__init__()
        d = shape.width
        self.heads = shape.heads
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d, bias=False),
                                nn.GELU(approximate="tanh"), nn.Linear(4*d, d, bias=False))

    def forward(self, x, past=None):
        b, t, d = x.shape
        qkv = self.qkv(self.ln(x)).view(b, t, 3, self.heads, d//self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        if past is not None:
            if t != 1:
                raise ValueError("incremental decode consumes one token")
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x+self.ff(x), (k, v)


class Transformer(nn.Module):
    def __init__(self, shape=Shape()):
        super().__init__()
        self.shape = shape
        self.token = nn.Embedding(VOCAB, shape.width)
        self.position = nn.Embedding(CONTEXT, shape.width)
        self.blocks = nn.ModuleList(Block(shape) for _ in range(shape.layers))
        self.final = nn.LayerNorm(shape.width)
        self.readout = nn.Linear(shape.width, shape.outputs, bias=False)
        for name, p in self.named_parameters():
            if p.ndim == 2:
                std = .02/sqrt(2*shape.layers) if name.endswith(("proj.weight", "ff.3.weight")) else .02
                nn.init.normal_(p, std=std)

    def forward(self, tokens, past=None, *, cache=False, features=False):
        offset = 0 if past is None else past[0][0].shape[2]
        t = tokens.shape[1]
        if offset+t > CONTEXT or (past is not None and len(past) != len(self.blocks)):
            raise ValueError("context or cache length")
        x = self.token(tokens)+self.position.weight[offset:offset+t]
        new = []
        for j, layer in enumerate(self.blocks):
            x, kv = layer(x, None if past is None else past[j])
            if cache:
                new.append(kv)
        h = self.final(x)
        logits = self.readout(h).float()
        if cache:
            return logits, new
        return (logits, h) if features else logits


def prompt(tasks):
    y, cards = tasks[:, 0], tasks[:, 1:]
    digits = torch.stack((y//100, y//10 % 10, y % 10), dim=1) + DIGIT
    marker = torch.ones_like(tasks[:, :1])
    return torch.cat((marker*TARGET, digits, marker*NUMBERS,
                      torch.where(cards > 0, cards+CARD, PAD), marker*GO), dim=1)


def sizes(tasks):
    return (tasks[:, 1:] > 0).sum(dim=1)


def legal(tasks, programs):
    """Only the unused positions and stack height enter the grammar mask."""
    n = sizes(tasks)
    t = torch.arange(STEPS, device=tasks.device)
    card = torch.arange(SLOTS, device=tasks.device)
    before = F.pad(programs[:, :-1], (1, 0), value=PAD)
    used = (before[:, :, None] == card).cumsum(1)
    free = (used == 0) & (card < n[:, None, None])
    depth = 2*used.sum(-1)-t
    active = t < 2*n[:, None]-1
    # The first slot is a dummy on padding. No padded event enters a loss or rate.
    mask = torch.cat((free, (depth >= 2).unsqueeze(-1).expand(-1, -1, 4)), dim=-1)
    mask[:, :, 0] |= ~active
    return mask, active


def policy_tokens(tasks, programs):
    return torch.cat((prompt(tasks), programs[:, :-1]), 1)


def policy_loss(net, tasks, programs):
    mask, active = legal(tasks, programs)
    logits = net(policy_tokens(tasks, programs))[:, PREFIX-1:]
    score = logits.masked_fill(~mask, -torch.inf)
    labels = torch.where(active, programs, -100)
    return F.cross_entropy(score.reshape(-1, ACTIONS), labels.flatten())


def judge_logits(net, tasks, programs):
    tokens = torch.cat((prompt(tasks)[:, :-1], programs), dim=1)
    output = net(tokens)
    idx = PREFIX-1 + (2*sizes(tasks)-2)
    return output[torch.arange(len(tasks), device=tasks.device), idx]


def judge_loss(net, tasks, programs, labels):
    return F.cross_entropy(judge_logits(net, tasks, programs), labels)


@torch.no_grad()
def draw(net, tasks, digits, temperature=1.0):
    """Inverse CDF with recorded external digits. The full causal prefix is billed per draw."""
    if (digits.shape != (len(tasks), STEPS) or digits.dtype != torch.float64
            or not isfinite(temperature) or temperature <= 0 or not ((digits >= 0) & (digits < 1)).all()):
        raise ValueError("uniform variates and temperature")
    n = sizes(tasks)
    cards = torch.arange(SLOTS, device=tasks.device)
    available = cards < n[:, None]
    depth = torch.zeros_like(n)
    tok = prompt(tasks)
    past, programs, logits, chosen = None, [], [], []
    for j in range(STEPS):
        raw, past = net(tok, past=past, cache=True)
        raw = raw[:, -1]
        logits.append(raw)
        active = j < 2*n-1
        mask = torch.cat((available, (depth >= 2)[:, None].expand(-1, 4)), dim=1)
        mask[:, 0] |= ~active
        scores = (raw.double()/temperature).masked_fill(~mask, -torch.inf)
        weights = torch.exp(scores-scores.amax(1, keepdim=True))
        cdf = weights.cumsum(1)
        cdf = cdf / cdf[:, -1:]
        picked = (cdf <= digits[:, j:j+1]).sum(1)
        logp = scores.gather(1, picked[:, None])[:, 0]-torch.logsumexp(scores, 1)
        chosen.append(torch.where(active, logp, 0.0))
        picked = torch.where(active, picked, PAD)
        programs.append(picked)
        available &= picked[:, None] != cards
        depth += torch.where(active, 2*(picked < SLOTS).long()-1, 0)
        tok = picked[:, None]
    return torch.stack(programs, 1), torch.stack(logits, 1), torch.stack(chosen, 1)
