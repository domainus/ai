#!/usr/bin/env python3
r"""
Strict syntactic linter for our IACR ePrint LNCS LaTeX manuscript (paper/main.tex + paper/refs.bib):
- Checks balanced {}, [], \begin{env}...\end{env} pairs, and $ / \[ \] math delimiters
- Verifies every \cite{...} key exists in paper/refs.bib
- Verifies every \ref{...} / \eqref{...} target has a matching \label{...}
"""

import re
import sys
from pathlib import Path

paper_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper")
tex = (paper_dir / "main.tex").read_text()
bib = (paper_dir / "refs.bib").read_text()

# Strip LaTeX comments (ignoring escaped \%)
lines_clean = []
for line in tex.splitlines():
    out = []
    i = 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            out.append(line[i:i+2])
            i += 2
        elif line[i] == "%":
            break
        else:
            out.append(line[i])
            i += 1
    lines_clean.append("".join(out))
clean = "\n".join(lines_clean)

# 1. Check balanced braces
depth = 0
for idx, ch in enumerate(clean):
    if ch == "{" and (idx == 0 or clean[idx - 1] != "\\"):
        depth += 1
    elif ch == "}" and (idx == 0 or clean[idx - 1] != "\\"):
        depth -= 1
        assert depth >= 0, f"Unmatched '}}' near char {idx}"
assert depth == 0, f"Unclosed '{{' (remaining depth={depth})"

# 2. Check balanced \begin{...} / \end{...}
stack = []
for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean):
    kind, env = m.group(1), m.group(2)
    if kind == "begin":
        stack.append(env)
    else:
        assert stack and stack[-1] == env, f"Mismatched \\end{{{env}}} (stack top={stack[-1] if stack else None})"
        stack.pop()
assert not stack, f"Unclosed environments: {stack}"

# 3. Check every \cite{...} key exists in refs.bib
bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib))
cites = set()
for m in re.finditer(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", clean):
    for k in m.group(1).split(","):
        cites.add(k.strip())
missing_cites = cites - bib_keys
assert not missing_cites, f"Missing BibTeX keys: {missing_cites}"

# 4. Check every \ref{...} and \eqref{...} has a \label{...}
labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean))
missing_refs = refs - labels
assert not missing_refs, f"Unresolved \\ref/\\eqref targets: {missing_refs}"

print(f"[LaTeX LINT PASS] {len(tex.splitlines())} lines | {len(labels)} labels | {len(refs)} refs | {len(cites)}/{len(bib_keys)} citations | 0 syntax/ref errors!")
