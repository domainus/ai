"""Model-generated scores and test selectors with a fixed token budget."""

from hashlib import sha256
import time

import numpy as np

from .domain import FEATURES, GATES, HERE, seed

MODEL = HERE/"artifacts/Qwen3-4B-Instruct-2507-4bit"
TEST_FEATURES = "FUSHDCN"
BATCH = 6
PROMPT = 512
TEMP = 1.35
SIGN = "+-"
DIGIT = "123456789"
GRAMMAR = ((SIGN, DIGIT, FEATURES, GATES, " ")*6 + ("|",)
           + (SIGN, DIGIT, TEST_FEATURES, " ")*3)


def prompt(solver, tester, diagnostic):
    return f"""Design a better local search for graph 3-coloring, and improve the test suite that decides which search wins next time. Goal: solve many graphs per fixed step budget. Escape cycles and local minima without losing good moves.
S chooses one new color for a conflicting vertex by MAXIMIZING 8*gain plus six signed digit*feature terms, each added only under its gate.
Features: O=constant, G=gain (current minus new conflicts), B=current conflicts here, F=new conflicts here, D=degree, A=age since moved, V=times moved, T=tabu return to a recently left color, R=immediate reversal, W=gain on frequently conflicting edges, N=random -4 to 4, X=new record.
Gates: A=always S=stuck P=progress M=gain<=0 G=gain>0 H=multiple local conflicts L=last few conflicts C=recent move.
V selects half the graphs for future testing by MAXIMIZING three signed digit*feature terms. Seek tests predictive of full-suite wins. F=near 1/3 solved U=unsolved S=solved H=residual clashes D=density C=disagreement among proposals N=size.
S now: {' '.join(solver)}
V now: {' '.join(tester)}
Selected cases by size (size:hits/attempts): {diagnostic}
Propose a revised S then a revised V. Use each feature at most once per program. Use exactly six terms (+ or -, digit, feature, gate) then | then three terms (+ or -, digit, feature)."""


class Proposer:
    grammar = GRAMMAR
    distinct = (FEATURES, TEST_FEATURES)
    batch = BATCH
    window = PROMPT

    def __init__(self):
        import mlx.core as mx
        import mlx_lm
        start = time.perf_counter()
        self.model, self.tokenizer = mlx_lm.load(str(MODEL))
        mx.eval(self.model.parameters())
        self.ids = {}
        for char in set("".join(self.grammar)):
            token, = self.tokenizer.encode(char, add_special_tokens=False)
            self.ids[char] = token
        self.setup = dict(mlx=mx.__version__, mlx_lm=mlx_lm.__version__,
                          load_s=time.perf_counter()-start)

    def draw(self, key, g, text):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        start = time.perf_counter()
        chat = self.tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                                   tokenize=False, add_generation_prompt=True)
        prefix = self.tokenizer.encode(chat, add_special_tokens=False)
        if len(prefix) > self.window:
            raise ValueError(f"oversized prompt {len(prefix)}")
        padded = [self.ids[" "]]*(self.window-len(prefix)) + prefix
        tokens = mx.array([padded]*self.batch)
        cache = make_prompt_cache(self.model)
        rng = np.random.default_rng(seed("draw", key, g))
        outputs, logps = [""]*self.batch, [[] for _ in range(self.batch)]
        used = {a: np.zeros((self.batch, len(a)), bool) for a in self.distinct}
        for alphabet in self.grammar:
            logits = self.model(tokens, cache=cache)[:, -1, :]
            valid = mx.array([self.ids[c] for c in alphabet])
            scores = np.asarray(logits[:, valid].astype(mx.float32)).astype(float)
            if alphabet in used:
                scores[used[alphabet]] = -np.inf
            weights = np.exp((scores-scores.max(axis=1, keepdims=True))/TEMP)
            probs = weights/weights.sum(axis=1, keepdims=True)
            if not np.isfinite(probs).all():
                raise ArithmeticError("invalid generator probabilities")
            draws = rng.random((self.batch, 1))
            cdf = probs.cumsum(1)
            cdf[:, -1] = 1
            indexes = (cdf <= draws).sum(1)
            if alphabet in used:
                used[alphabet][np.arange(self.batch), indexes] = True
            chars = [alphabet[j] for j in indexes]
            for i, char in enumerate(chars):
                outputs[i] += char
                if len(alphabet) > 1:
                    logps[i].append(round(float(np.log(probs[i, indexes[i]])), 6))
            tokens = mx.array([[self.ids[c]] for c in chars])
        proposals = [(tuple(s.split()), tuple(v.split())) for s, v in
                     (out.split("|") for out in outputs)]
        return proposals, dict(raw=outputs, logp=logps, unpadded=len(prefix),
                               input_sha256=sha256(bytes(chat, "utf-8")).hexdigest(),
                               seconds=time.perf_counter()-start)
