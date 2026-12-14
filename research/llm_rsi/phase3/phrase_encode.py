"""39. Fixed word view for testing how the teacher generates SQL probes."""

from hashlib import sha256
import json
import re
from time import perf_counter

import numpy as np

from . import scope_task as t

enc = t.enc
PROMPT = "Database field: {}\nAnother name for this is"
LAYER = 30
PATH = enc.HERE/"artifacts"/"phrase"/"terms.npy"
RECEIPT = enc.HERE/"phrase-encoding-9147.json"


def words():
    # Numeric IDs and grammar labels never enter the prompt.
    rows = [re.findall("[a-z]+", s.lower()) for s in enc.names()]
    tokens = sorted(set().union(*rows))
    j = {w:i for i,w in enumerate(tokens)}
    x = np.zeros((len(rows),len(tokens)), np.uint8)
    for row, bow in zip(x,rows,strict=True):
        row[[j[w] for w in bow]] = 1
    return tokens, x[np.argsort(t.storage())]


def digest(tokens):
    return sha256("\n".join(tokens).encode()).hexdigest()


def kernel(hidden, source):
    """Centered final-token features. The input is the set of word types."""
    h = hidden.astype(float) - hidden[source].astype(float).mean(0)
    norm = np.linalg.norm(h,axis=1,keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ArithmeticError("degenerate context")
    h /= norm
    return h @ h.T


def load():
    rec = json.loads(RECEIPT.read_bytes())
    tokens, x = words()
    if (rec["words"] != digest(tokens) or rec["features"] != enc.digest(PATH)
            or rec["layer"] != LAYER or rec["prompt"] != PROMPT
            or rec["code"] != enc.digest(enc.HERE/"phrase_encode.py")):
        raise ValueError("word feature receipt")
    n = enc.ALIASES
    source = t.storage()[(t.split()[:4].reshape(-1,1)*n+np.arange(n)).ravel()]
    frequency = x[source].sum(0)
    h = kernel(np.load(PATH, allow_pickle=False), frequency>0)
    idf = np.log(len(source)/(1+frequency))
    return x.astype(float), h, idf


def batch(lm, lines):
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    length = np.array(list(map(len, lines)), np.int32)
    ids = np.zeros((len(length),length.max()),np.int32)
    for i,row in enumerate(lines):
        ids[i,:len(row)] = row
    state = lm.embed_tokens(mx.array(ids))
    mask = create_attention_mask(state)
    for layer in lm.layers[:LAYER]:
        state = layer(state,mask,None)
    last = state[mx.arange(len(lines)),mx.array(length)-1]
    return np.asarray(last.astype(mx.float32)), ids.size


def main():
    import mlx.core as mx
    import mlx_lm

    if RECEIPT.exists() or PATH.exists():
        raise FileExistsError("completed word cache")
    start = perf_counter()
    weights = enc.start([])["weights"]
    generator, tokenizer = mlx_lm.load(str(enc.MODEL))
    mx.eval(generator.parameters())
    tokens, x = words()
    lines = [tokenizer.encode(PROMPT.format(w),add_special_tokens=False) for w in tokens]
    vectors, count = [], 0
    for i in range(0,len(lines),enc.BATCH):
        sub = lines[i:i+enc.BATCH]
        h, padded = batch(generator.model,sub)
        if not i:
            extra = padded
            if not np.array_equal(h,batch(generator.model,sub)[0]):
                raise ArithmeticError("unstable forward")
        vectors.append(h)
        count += padded
    out = np.concatenate(vectors)
    kernel(out,np.ones(len(out),bool))
    PATH.parent.mkdir(parents=True,exist_ok=True)
    with PATH.open("xb") as f:
        np.save(f,out)
    rec = dict(model=weights,mlx=mx.__version__,mlx_lm=mlx_lm.__version__,
               code=enc.digest(enc.HERE/"phrase_encode.py"),words=digest(tokens),
               features=enc.digest(PATH),prompt=PROMPT,layer=LAYER,shape=list(out.shape),
               distinct=len(tokens),tokens=sum(map(len,lines)),padded=count,
               extra_repeat=int(extra),seconds=perf_counter()-start)
    with RECEIPT.open("x") as f:
        print(json.dumps(rec,sort_keys=True,allow_nan=False),file=f)
    print(rec)


if __name__ == "__main__":
    main()
