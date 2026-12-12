"""Check each teacher input, objective and output derivative during the optimizer refit."""

import numpy as np

from ..policy import Meter
from ..prepare import require


def distribution(raw):
    x = raw.astype(float)
    p = np.exp(x-x.max(-1, keepdims=True))
    return p/p.sum(-1, keepdims=True)


def analytic(p, q, target, lengths, admitted):
    """Closed logit derivatives. Each semantic class contains two surface aliases."""
    active = np.arange(target.shape[1]) < lengths[:, None]
    n = active.sum()
    valid = np.indices(target.shape)
    pick = valid[0], valid[1], target
    grad = p.copy()
    grad[pick] -= 1
    loss = -np.log(p[pick])
    if q is not None:
        m = len(admitted)
        # Only anchors receive surface CE. All active positions have reference KL.
        grad[:m] = 0
        loss[:m] = 0
        grad += .5*(p-q)
        loss += .5*(q*np.log(q/p)).sum(-1)
        student = p[:m, 0, :8]+p[:m, 0, 8:]
        old = q[:m, 0, :8]+q[:m, 0, 8:]
        prob = student[np.arange(m), target[:m, 0] % 8]
        loss[:m, 0] = (.5*(old*np.log(old/student)).sum(-1)-admitted*np.log(prob))
        correct = np.arange(8) == target[:m, 0, None] % 8
        change = .5*(student-old)+admitted[:, None]*(student-correct)
        grad[:m, 0] = p[:m, 0]*np.tile(change/student, (1, 2))
    return loss[active].mean(), grad*active[..., None]/n


class CheckMeter(Meter):
    def __init__(self, data, projected):
        super().__init__()
        self.data = data
        self.projected = projected
        self.checked = 0
        self.context = None

    def batch(self):
        data, step = self.data, self.checked
        if "selected" not in data:
            return (*(data[k][step] for k in ("ops", "lengths", "starts", "target")), None)
        a = 50*step
        b = 15*step-(min(step, 10) if self.projected else 0)
        end = b+15-int(self.projected and step < 10)
        i, j = slice(a, a+50), slice(b, end)
        winners = data["tokens"][np.arange(a, a+50), data["selected"][i]]
        ops, lengths, starts = (np.concatenate((data[k][i], data["anchor_"+k][j]))
                                for k in ("ops", "lengths", "starts"))
        return ops, lengths, starts, np.vstack((winners, data["anchor_target"][j])), data["scores"][i].any(-1)

    def call(self, net, inputs):
        out = super().call(net, inputs)
        if self.checked == len(self.data["losses"]):
            require(self.projected and len(inputs) == 40 and not out.requires_grad, "extra optimizer call")
            return out
        if out.requires_grad:
            ops, lengths, starts, target, admitted = self.batch()
            history = np.column_stack((starts, target[:, :-1] % 8))
            self.context = 8*ops+history
            require(np.array_equal(self.context, inputs.numpy()), "teacher input")
            self.prob = distribution(out.detach().numpy())
            self.prior = None

            def verify(gradient):
                require((self.prior is not None) == (admitted is not None), "reference pairing")
                value, expected = analytic(self.prob, self.prior, target, lengths, admitted)
                require(abs(value-self.data["losses"][self.checked]) < 5e-6, "independent refit loss")
                require(np.max(np.abs(gradient.numpy()-expected)) < 1e-8, "independent logit derivative")
                self.checked += 1

            out.register_hook(verify)
        else:
            require(self.prior is None and np.array_equal(self.context, inputs.numpy()), "reference input")
            self.prior = distribution(out.numpy())
        return out
