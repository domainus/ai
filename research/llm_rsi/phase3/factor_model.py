"""Qwen3 compiler decisions. Cache only the frozen input to the final down projection."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from .domain import HERE
from .factor_search import CONTEXT
from .proposer import MODEL

CACHE = HERE/"artifacts"/"factoring"
FORMAT = """I need many three-term sums, using as few additions as possible.
Reuse an intermediate pair across rows. Consider the row a+b+c.
Unfinished rows containing each pair (including this row, counts capped at 8):
a+b: {}
a+c: {}
b+c: {}
Should I prioritize making a+b now? Consider both reuse and the two alternatives. Respond Yes or No."""


def extract(contexts=CONTEXT, chunk=16, *, template=FORMAT):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    from mlx_lm.models.base import create_attention_mask

    started = perf_counter()
    model, tok = mlx_lm.load(str(MODEL))
    mx.eval(model.parameters())
    backbone = model.model
    last = backbone.layers[-1]
    ids, prompts = [], []
    for answer in ("Yes", "No"):
        idx, = tok.encode(answer, add_special_tokens=False)
        ids.append(idx)
    if not model.args.tie_word_embeddings:
        raise ValueError("expected tied embeddings")
    emb = backbone.embed_tokens(mx.array(ids))
    for ctx in contexts:
        line = template.format(*ctx)
        role = [{"role":"user","content":line}]
        prompt = tok.apply_chat_template(role, tokenize=False,add_generation_prompt=True)
        prompts.append(tok.encode(prompt,add_special_tokens=False))
    tokens = np.array(prompts,dtype=np.int32)
    core, feature, predicted, original = [], [], [], []
    for start in range(0,len(contexts),chunk):
        block = mx.array(tokens[start:start+chunk])
        h = backbone.embed_tokens(block)
        mask = create_attention_mask(h)
        for layer in backbone.layers[:-1]:
            h = layer(h,mask)
        z = h+last.self_attn(last.input_layernorm(h),mask)
        x = last.post_attention_layernorm(z)
        v = nn.silu(last.mlp.gate_proj(x))*last.mlp.up_proj(x)
        residual = (z+last.mlp.down_proj(v))[:,-1,:]
        mx.eval(residual,v)
        core.append(np.asarray(residual.astype(mx.float32)))
        feature.append(np.asarray(v[:,-1,:].astype(mx.float32)))
        decoded = backbone.embed_tokens.as_linear(backbone.norm(residual))
        predicted.append(np.asarray(decoded[:,mx.array(ids)].astype(mx.float32)))
        if start == 0:
            check = model(block)[:,-1,mx.array(ids)]
            original = np.asarray(check.astype(mx.float32))
    cfg = dict(mlx=mx.__version__,mlx_lm=mlx_lm.__version__,model=MODEL.name,
               n=len(contexts),tokens=tokens.size,chunk=chunk,ids=ids,
               input_sha256=sha256(tokens.tobytes()).hexdigest(),
               direct_max=float(abs(original-predicted[0]).max()))
    numbers = dict(core=np.concatenate(core),feature=np.concatenate(feature),
                   logits=np.concatenate(predicted),weight=np.asarray(emb.astype(mx.float32)),
                   norm=np.asarray(backbone.norm.weight.astype(mx.float32)),
                   eps=np.array(model.args.rms_norm_eps),contexts=np.array(contexts))
    cfg["seconds"] = perf_counter()-started
    return numbers, cfg


def save():
    numbers, meta = extract()
    CACHE.mkdir(exist_ok=True)
    print(meta)
    print(numbers["logits"][:5])
    with (CACHE/"last.npz").open("xb") as f:
        np.savez(f,**numbers)
    with (CACHE/"receipt.json").open("x") as f:
        print(json.dumps(meta,sort_keys=True),file=f)


if __name__=="__main__":
    save()
