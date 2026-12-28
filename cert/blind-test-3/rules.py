#!/usr/bin/env python3
"""The two rules for the saved runs of the plain script; score.py calls apply() and key().
Rule 1: a question whose answers are mostly empty (more than half) gives no verdict in that run. Rule 2: a question accuses a server only if it fails in all three runs.
Question = endpoint, way of asking (alone / together), field, probe; the word that a run draws ("+100 forces dog") is no part of it."""
RUNS = ("1", "2", "3"); RULES = ("none", "rule 1", "rule 2", "both")
def name(p): return p.split(" gives")[0].split(" forces")[0] if p.startswith(("+100", "one-token")) else p
def frac(x): a, b = map(int, x.split("/")); return b > 0 and a > b / 2
def key(r): return r["endpoint"], r["mode"], r["field"], name(r["probe"])
def apply(L, rule):
    """L: failing lines of one stack with 'run', 'key', 'empty_mostly' -> the lines that still accuse"""
    if rule in ("rule 1", "both"): L = [l for l in L if not l["empty_mostly"]]
    if rule in ("rule 2", "both"): S = [{l["key"] for l in L if l["run"] == r} for r in RUNS]; L = [l for l in L if all(l["key"] in s for s in S)]
    return L
