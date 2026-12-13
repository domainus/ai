"""The intervention changes which verifier makes tomorrow's labels."""
from .domain import seed
from .link_model import initial, synthetic
from .link_teacher import ARMS, BATCH, MODES, Student, compare, name, program, teach


def checkpoint(w, bank):
    value = w.detach().clone()
    identity = name(value)
    bank[identity] = value
    return identity


def train(key, traces):
    bank, log = {}, []
    base = checkpoint(initial(), bank)
    students = {m+"/"+a:Student() for m in MODES for a in ARMS}
    paths = {k:[base] for k in students}
    for g in range(1, 7):
        actors = {}
        for label in paths:
            mode, arm = label.split("/")
            index = 0 if arm == "static" else min(1, g-1) if arm == "first" else -1
            actors[label] = bank[paths[label][index]], mode, arm
        labels = teach(key, g, program(traces[g-1]), actors, students)
        # Students keep training. Only a validated snapshot may teach or deploy.
        exam, (u, _) = synthetic(seed(key, "selection", g), .85, BATCH)
        contest = {}
        for label, (teacher, mode, _) in actors.items():
            path = paths[label]
            candidate = checkpoint(students[label].w, bank)
            before, after = compare(exam, bank[path[-1]], bank[candidate],
                                    u if mode == "ceiling" else None)
            path.append(candidate if after > before else path[-1])
            contest[label] = dict(actor=name(teacher), proposed=candidate, kept=path[-1],
                                  before=before, after=after)
        log.append(dict(contest=contest, labels=labels))
    return bank, paths, log


def reset(key, bank, paths, trace):
    """No optimizer state, network weights, probes or labels pass to descendants."""
    actors, labels = {}, {}
    for label, path in paths.items():
        mode, arm = label.split("/")
        for g, parent in enumerate(path):
            if arm != "self" and g < 6:
                continue
            tag = mode+"/"+(f"G{g}" if arm == "self" else arm)
            labels["direct/"+tag] = parent
            actors[tag] = bank[parent], mode, "self"
    blank = {k: Student() for k in actors}
    log = teach(key, 0, program(trace), actors, blank)
    for tag, s in blank.items():
        labels["rebuild/"+tag] = checkpoint(s.w, bank)
    return labels, log


def lock(key, traces):
    bank, paths, history = train(key, traces)
    labels, log = reset(key, bank, paths, traces[-1])
    for phase in ("direct", "rebuild"):
        for mode in MODES:
            prefix = phase+"/"+mode+"/"
            labels[prefix+"extra"] = labels[prefix+"G0"]+"+"
    record = dict(labels=labels, history=history, reset=log, paths=paths,
                  registry={n:w.tolist() for n, w in bank.items()})
    return record, {k:bank[k.rstrip("+")] for k in sorted(set(labels.values()))}
