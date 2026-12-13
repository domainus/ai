"""Qwen writes three circuit sketches for each batch row, with paired sampling."""
from time import perf_counter

import numpy as np

from . import recoding as r
from .domain import seed
from .patches import Author
from .proposer import TEMP
from .recoding_compiler import FORMS

SYMBOLS = "ABCDEFGHI"
ORDERS = np.array([int(x).bit_count() for x in r.WORDS])
WALSH = 1-2*(ORDERS[np.bitwise_and.outer(r.WORDS,r.WORDS)] % 2)


def request(words, labels, previous):
    """Exact unsigned training correlations, without any jury or target labels."""
    strengths = abs(WALSH[:, words]@labels)
    peaks = [int(strengths[ORDERS == k].max()) for k in range(1,6)]
    return f"""Propose circuit programs to recover a missing transformation of a sign. Each circuit applies one 3-input gate, then another to that result and two new inputs. Use 5 distinct flags from 8. The compiler will search all choices of flags and keep the best fit.
Gates: X multiplies 3 signs. M majority. S reads input 2 for positive input 1 and input 3 otherwise.
Templates, inner then outer: A XX, B XM, C XS, D MX, E MM, F MS, G SX, H SM, I SS.
Tests from our current decoder gave {int(abs(labels).sum())} signed examples with some error. Peak absolute sum of label times product of k flags, for k=1 through 5: {peaks}. XX has all signal at k=5. M gives singles and triples. S gives singles and pairs. Compositions containing S may have even and odd orders.
Last sketches tried on this slot: {previous or "none"}.
Choose the three most promising distinct templates. Reply with their three letters only."""


class Writer(Author):
    grammar = (SYMBOLS,)*3
    window = 320

    def proposals(self, key, g, prompts):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        begin = perf_counter()
        if len(prompts) != self.batch:
            raise ValueError("incomplete draft batch")
        prefixes = []
        lengths = []
        for text in prompts:
            chat = self.tokenizer.apply_chat_template(
                [{"role":"user", "content":text}], tokenize=False, add_generation_prompt=True)
            ids = self.tokenizer.encode(chat, add_special_tokens=False)
            if len(ids) > self.window:
                raise ValueError(f"oversize {len(ids)}")
            lengths.append(len(ids))
            prefixes.append([self.ids[" "]]*(self.window-len(ids))+ids)
        tokens = mx.array(prefixes)
        cache = make_prompt_cache(self.model)
        allowed = mx.array([self.ids[c] for c in SYMBOLS])
        rng = np.random.default_rng(seed(key, "forms", g))
        exclude = np.zeros((self.batch,len(SYMBOLS)), dtype=bool)
        ix = np.arange(self.batch)
        logp, raw = [], [""]*self.batch
        for _ in self.grammar:
            result = self.model(tokens, cache=cache)
            scores = np.array(result[:, -1, allowed].astype(mx.float32), dtype=float)
            scores[exclude] = -np.inf
            weights = np.exp((scores-scores.max(axis=1,keepdims=True))/TEMP)
            p = weights/weights.sum(axis=1,keepdims=True)
            if not np.isfinite(p).all():
                raise ArithmeticError("invalid probabilities")
            cdf = p.cumsum(axis=1)
            cdf[:, -1] = 1
            pick = (cdf <= rng.random((self.batch, 1))).sum(axis=1)
            exclude[ix, pick] = True
            raw = [w+SYMBOLS[d] for w,d in zip(raw,pick,strict=True)]
            tokens = allowed[mx.array(pick)][:, None]
            logp.append(np.log(p[ix,pick]).round(6).tolist())
        return dict(raw=raw, lengths=lengths, logp=logp, seconds=perf_counter()-begin)


def sketches(raw):
    if any(len(w)!=3 or len(set(w))!=3 for w in raw):
        raise ValueError("invalid sketch")
    return [tuple(FORMS[SYMBOLS.index(c)] for c in w) for w in raw]
