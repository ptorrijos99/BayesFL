"""Convert a BIF file to XBIF when the usual readers fail on it (bnrep_forest: node names with dots).

    python bif_to_xbif.py IN.bif OUT.xbif

Handles the BIF that bnlearn's write.bif produces: ``variable`` blocks with ``type discrete [ r ] { ... }``
and ``probability ( X | P1, P2 )`` blocks with either a ``table`` line or one ``(s1, s2) p1, ...;`` line per
parent configuration. Rows are written with the first parent most significant, as ``load_xbif`` expects.
"""
import itertools
import re
import sys
from xml.sax.saxutils import escape

VAR = re.compile(r"variable\s+(\S+)\s*\{\s*type\s+discrete\s*\[\s*\d+\s*\]\s*\{([^}]*)\}\s*;\s*\}", re.S)
PROB = re.compile(r"probability\s*\(\s*([^|)]+?)\s*(?:\|\s*([^)]*))?\)\s*\{(.*?)\}", re.S)
ROW = re.compile(r"\(([^)]*)\)\s*([^;]*);")


def nums(s):
    return [float(t) for t in re.split(r"[,\s]+", s.strip()) if t]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    text = open(src).read()
    states = {m.group(1): [s.strip() for s in m.group(2).split(",")] for m in VAR.finditer(text)}
    order = [m.group(1) for m in VAR.finditer(text)]
    defs = {}
    for m in PROB.finditer(text):
        child = m.group(1).strip()
        parents = [p.strip() for p in m.group(2).split(",")] if m.group(2) else []
        body = m.group(3)
        if not parents:
            rows = [nums(re.search(r"table\s+([^;]*);", body).group(1))]
        else:
            got = {}
            for r in ROW.finditer(body):
                key = tuple(s.strip() for s in r.group(1).split(","))
                got[key] = nums(r.group(2))
            rows = [got[combo] for combo in itertools.product(*(states[p] for p in parents))]
        for row in rows:
            assert len(row) == len(states[child]) and abs(sum(row) - 1) < 1e-6, (child, row)
        defs[child] = (parents, rows)
    assert set(defs) == set(order), set(order) ^ set(defs)
    out = ["<?xml version='1.0' encoding='utf-8'?>", '<BIF VERSION="0.3">', "  <NETWORK>", "    <NAME>unknown</NAME>"]
    for v in order:
        out.append('    <VARIABLE TYPE="nature">')
        out.append(f"      <NAME>{escape(v)}</NAME>")
        out += [f"      <OUTCOME>{escape(s)}</OUTCOME>" for s in states[v]]
        out.append("    </VARIABLE>")
    for v in order:
        parents, rows = defs[v]
        out.append("    <DEFINITION>")
        out.append(f"      <FOR>{escape(v)}</FOR>")
        out += [f"      <GIVEN>{escape(p)}</GIVEN>" for p in parents]
        out.append("      <TABLE>" + " ".join(repr(x) for row in rows for x in row) + "</TABLE>")
        out.append("    </DEFINITION>")
    out += ["  </NETWORK>", "</BIF>"]
    open(dst, "w").write("\n".join(out) + "\n")
    print(f"{dst}: {len(order)} variables, {sum(len(p) for p, _ in defs.values())} arcs")


if __name__ == "__main__":
    main()
