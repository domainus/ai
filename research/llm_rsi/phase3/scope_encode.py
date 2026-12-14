"""Extract frozen Qwen features from public column descriptors alone."""

from hashlib import file_digest,sha256
import json
from time import perf_counter

import numpy as np

from .domain import HERE,seed
from .offspring import start
from .proposer import MODEL
from .scope_names import ACTION,ENTITY,OFFICES,NAMES,descriptor


KEY=9110
STORE=HERE/"artifacts"/"scope"
RECEIPT=HERE/f"scope-encoding-{KEY}.json"
LAYERS=(0,6,12,18,24,30,36)
ALIASES=16
ROLES=len(ENTITY)*len(ACTION)
BATCH=64


def names():
    words=[]
    for a in range(len(ENTITY)):
        for b in range(len(ACTION)):
            rng=np.random.default_rng(seed(KEY,a,b))
            for pair in rng.choice(36,ALIASES,replace=False):
                words.append(descriptor(a,b,*divmod(pair,6),rng.integers(len(OFFICES)),
                                        rng.integers(len(NAMES)),rng.integers(6)))
    if len(set(words))!=len(words):
        raise ArithmeticError("duplicate alias")
    return words


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def features(lm,ids,lens):
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    h=lm.embed_tokens(mx.array(ids))
    mask=create_attention_mask(h)
    idx=mx.arange(len(ids))
    lengths=mx.array(lens)
    keep=mx.arange(ids.shape[1])[None,:]<lengths[:,None]-1
    rows=[]
    for j in range(37):
        if j:
            h=lm.layers[j-1](h,mask,None)
        if j in LAYERS:
            y=h.astype(mx.float32)
            # RMS normalize without a vocabulary projection.
            y=y*mx.rsqrt((y*y).mean(-1,keepdims=True)+1.e-6)
            rows.extend([(y*keep[...,None]).sum(1)/(lengths[:,None]-1),y[idx,lengths-1]])
        if j%6==0:
            mx.eval(h,*rows)
    return np.asarray(mx.stack(rows,axis=1).astype(mx.float16))


def encode():
    import mlx.core as mx
    import mlx_lm
    if RECEIPT.exists():
        raise FileExistsError(RECEIPT)
    stamp=perf_counter()
    source=start([])
    gen,tok=mlx_lm.load(str(MODEL))
    mx.eval(gen.parameters())
    labels=names()
    marker,=tok.encode("\n",add_special_tokens=False)
    inputs=[[*tok.encode(x,add_special_tokens=False),marker] for x in labels]
    ids=np.zeros((len(inputs),max(map(len,inputs))),np.int32)
    lens=np.array(list(map(len,inputs)),np.int32)
    for i,row in enumerate(inputs):
        if tok.decode(row)!=labels[i]+"\n" or tok.decode([row[-1]])!="\n":
            raise ValueError("marker not isolated")
        ids[i,:len(row)]=row
    order=np.argsort(lens,kind="stable")
    STORE.mkdir()
    np.save(STORE/"ids.npy",ids)
    out=np.lib.format.open_memmap(STORE/"qwen.npy",mode="w+",dtype=np.float16,
                                  shape=(len(labels),len(LAYERS)*2,2560))
    padded=0
    for i in range(0,len(order),BATCH):
        j=order[i:i+BATCH]
        batch=ids[j,:lens[j].max()]
        raw=features(gen.model,batch,lens[j])
        if not i and not np.array_equal(raw,features(gen.model,batch,lens[j])):
            raise ArithmeticError("feature repeat")
        padded+=batch.size
        if not np.isfinite(raw).all():
            raise ArithmeticError("nonfinite")
        out[j]=raw
        if i%(BATCH*12)==0:
            print(i,batch.shape,round(perf_counter()-stamp,2),flush=True)
    out.flush()
    return dict(key=KEY,mlx=mx.__version__,mlx_lm=mlx_lm.__version__,model=source["weights"],
                hashes={f:source["sources"][f] for f in ["scope_encode.py","scope_names.py","domain.py","proposer.py","offspring.py"]},
                artifacts={f:digest(STORE/f) for f in ["ids.npy","qwen.npy"]},layers=LAYERS,
                labels=sha256(json.dumps(labels).encode()).hexdigest(),shape=list(out.shape),tokens=int(lens.sum()),
                padded=padded,extra_repeat=BATCH*int(lens[order[BATCH-1]]),seconds=perf_counter()-stamp)


if __name__=="__main__":
    out=encode()
    print(out,flush=True)
    with RECEIPT.open("x") as f:
        print(json.dumps(out,sort_keys=True,allow_nan=False),file=f)
