"""One pair teaches a student. The student's measured response teaches the funding policy."""
import numpy as np

from . import experience as e

INITIAL = np.eye(33)[0]*.12
LABELS = {"strong": 18, "noisy": 6}
CONTROLS = ("self", "static", "first", "flat", "wide", "gap", "source")
WIDTH, GROUP, STEPS, SCALE = 36, 6, 6, 210
I, J = np.triu_indices(WIDTH, 1)


def features(row):
    return np.asarray(row["scores"], dtype=np.int64).reshape(33, WIDTH).T[row["order"]]


def application(rows):
    return np.stack([features(row) for row in rows])


def choose(weights, bank):
    # weights has one row per teacher. Each acts on every menu, first tie wins.
    return np.einsum("rc,mnc->rmn", weights, bank).argmax(-1)


def with_anchor(direction):
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    return direction/norm.clip(min=1) + np.eye(33)[0]


class Block:
    """Six menus. No long labels available when determining which rows to buy."""

    def __init__(self, records):
        if len(records) != GROUP:
            raise ValueError("need six menus")
        self.x = application(records)
        self.flat = np.array([row["flat"] for row in records])
        self.rows = np.arange(GROUP)
        self.other = np.array([self.rows[self.rows != m] for m in self.rows])
        self.d = self.x[:, I]-self.x[:, J]
        # Counterfactual choices of every student on every other menu in this block.
        val = np.einsum("mpc,mknc->mpkn", self.d, self.x[self.other], optimize=False)
        self.hi, self.lo = val.argmax(-1), val.argmin(-1)
        queries = self.other[:, None, :]
        self.h = (self.x[queries, self.hi]-self.x[queries, self.lo]).sum(2)

    def fund(self, teacher, arm="self"):
        if arm == "flat":
            return self.flat.copy()
        if arm == "wide":
            return np.square(self.d).sum(-1).argmax(-1)
        if np.ndim(teacher) == 1:
            teacher = np.broadcast_to(teacher, (GROUP, 33))
        teacher = np.asarray(teacher, dtype=float)
        if teacher.shape != (GROUP, 33) or not np.isfinite(teacher).all():
            raise ValueError("teacher shape")
        # Both factors have a common positive normalization over pairs. Use sums.
        def margin(x):
            return np.einsum("mkc,mc->mk", x, teacher)
        source = margin(self.d)
        score = abs(source) if arm == "gap" else source*margin(self.h)
        return score.argmax(-1)

    def teach(self, funded, scores):
        y = scores[self.rows, I[funded]]-scores[self.rows, J[funded]]
        student = np.sign(y)[:, None]*self.d[self.rows, funded]
        return student, y

    def observe(self, funded, source, responses):
        _, y = self.teach(funded, source)
        high = self.hi[self.rows, funded]
        low = self.lo[self.rows, funded]
        across = self.other
        gain = responses[across, high]-responses[across, low]
        contrast = self.x[across, high]-self.x[across, low]
        d = self.d[self.rows, funded]
        row = dict(pairs=funded.tolist(), y=y.tolist(), effect=gain.tolist(),
                   signed=int((np.sign(y)[:, None]*gain).sum()))
        x = np.concatenate([d[:, None], contrast], axis=1)
        return row, x, np.column_stack((y, gain))


def labels(rows, name, cases):
    paired = np.array([np.asarray(row[name], dtype=np.int64)[row["order"]] for row in rows])
    if paired.shape != (len(rows), WIDTH, 18) or not np.isin(paired, [0, 1]).all():
        raise ValueError("jury")
    return paired[:, :, :cases].sum(-1)


def fit(features, grades, cases):
    x, y = np.vstack(features).reshape(-1, 33)/SCALE, np.vstack(grades).ravel()/cases
    return np.linalg.solve(x.T@x+5*np.eye(33), x.T@y+5*INITIAL)


def train(rows):
    if len(rows) != GROUP*STEPS:
        raise ValueError("practice length")
    paths = {name: {arm: [] for arm in CONTROLS} for name in LABELS}
    memory = {(k, a): ([], []) for k in LABELS for a in CONTROLS}
    for g in range(STEPS):
        menu = rows[GROUP*g:GROUP*(g+1)]
        block = Block(menu)
        orders = {}
        for regime, history in paths.items():
            for arm, path in history.items():
                source = {"first": path[:1], "static": []}.get(arm, path)
                policy = source[-1]["rule"] if source else INITIAL
                orders[regime, arm] = block.fund(policy, arm)
        for regime, count in LABELS.items():
            train_y = labels(menu, "source", count)
            response_y = labels(menu, "effect", count)
            for arm, path in paths[regime].items():
                choice = orders[regime, arm]
                row, x, y = block.observe(choice, train_y, response_y)
                cols = 1 if arm == "source" else GROUP
                design, grades = memory[regime, arm]
                design.append(x[:, :cols])
                grades.append(y[:, :cols])
                path.append(dict(**row, rule=fit(design, grades, count).tolist()))
    return paths
