"""Independently rebuild the six retention veto inputs from saved samples and spectra."""

import numpy as np

from ..prepare import require

WEIGHTS = ("embedding.weight", *(f"blocks.{i}.{name}.weight" for i in range(2)
                                for name in ("down", "gate", "out", "qkv", "up")))


def rank(s):
    require(s.ndim == 1 and np.isfinite(s).all() and np.all(s[:-1] >= s[1:]) and np.all(s >= 0),
            "invalid spectrum")
    v = s[s > 0].astype(float)
    return float(np.exp(np.log(v.sum())-(v @ np.log(v))/v.sum())) if len(v) else 0.


def verify_weights(data, checkpoint):
    """Check the singular values independently against the frozen raw weight matrices."""
    for name in WEIGHTS:
        matrix = np.asarray(checkpoint[name], dtype=float)
        s = np.linalg.svd(matrix.T, compute_uv=False)
        require(np.allclose(data["s_"+name], s, rtol=1e-11, atol=1e-12), "checkpoint spectrum")


def verify(row, data):
    def main(key):
        value = data[key]
        return value if row["g"] else value[:, :, 0]

    valid, tokens = main("valid"), main("tokens")
    lengths = np.repeat([6, 8, 10], 21)
    mask = np.arange(10) < lengths[:, None]
    require(valid.dtype == bool and valid.shape == (63, 128) and tokens.shape == (63, 128, 10)
            and tokens.dtype == np.uint8 and (tokens < 16).all(), "retention samples")
    unique = []
    for seq, passed, n in zip(tokens, valid, lengths, strict=True):
        keep = seq[passed, :n]
        unique.append(len(np.unique(keep, axis=0))/len(keep) if len(keep) else 0.)
    a = data["aliases"]
    q = a/a.sum(-1, keepdims=True)
    require(np.all((q[mask] > 0) & (q[mask] < 1)), "invalid conditional aliases")
    ent = -(q*np.log(2*q)).sum(-1)
    collision = 1/(2*np.square(q).sum(-1))
    fields = {
        "unique": np.array(unique),
        "alias_diversity": np.exp(np.where(mask, ent, 0.).sum(-1)),
        "collision_fraction": np.where(mask, collision, 1.).prod(-1),
        "mean_token_entropy": (main("entropy").mean(axis=1)*mask).sum(-1)/lengths,
        "path_kl": (main("kl").mean(axis=1)*mask).sum(-1),
    }
    for name, values in fields.items():
        original = data[name]
        require(np.allclose(original, values, rtol=1e-12, atol=1e-13) and
                row["rungs"]["all"][name] == float(original.mean()), "retention "+name)
    spectra = row["ranks"]
    require(set(spectra["weights"]) == set(WEIGHTS), "weight set")
    for key in WEIGHTS:
        require(abs(rank(data["s_"+key])-spectra["weights"][key]) < 1e-11, "weight rank")
    activation = data["activations"][mask].astype(float)
    values = data["s_activations_all"]
    require(np.allclose(np.linalg.svd(activation.T, compute_uv=False), values, rtol=1e-11, atol=1e-12)
            and abs(rank(values)-spectra["activations"]["all"]) < 1e-11, "activation rank")
