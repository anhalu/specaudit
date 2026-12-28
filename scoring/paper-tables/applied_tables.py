"""Rows of the supplement tables on applied values, from data/. Run: python3 applied_tables.py"""
import json, os
os.chdir(os.path.dirname(os.path.abspath(__file__))); L = lambda f: [json.loads(x) for x in open(f"data/{f}.jsonl") if x.startswith("{")]
sci = lambda x: f"{x:.2g}" if x > 1e-3 else "$%.1f\\cdot10^{%d}$" % (x / 10 ** __import__('math').floor(__import__('math').log10(x)), __import__('math').floor(__import__('math').log10(x)))
M = lambda x: x.replace("<=", "\\le").replace(">=", "\\ge")
def iv(p, k):
    if k not in p: return "--"
    if p[k] is None: return "none"
    a, b = p[k]
    if k == "topk": return f"${a}$" if a == b else f"${a}$ to ${b}$"
    s = lambda v: "0" if v == "0" else M(v) if v[0] in "<>-" and v[0] == "-" else (M(v) if v[0] in "<>" else "+" + v)
    s2 = lambda v: "0" if v in ("0", "-0") else ("\\le" + s(v[2:]) if v.startswith("<=") else "\\ge" + s(v[2:]) if v.startswith(">=") else v if v[0] == "-" else "+" + v)
    return f"${s2(a)}$" if a == b else f"${s2(a)}$ to ${s2(b)}$"
def ver(a):
    if a["declared"] == "fits": return "fits"
    left = [k for k, v in a["still_possible_percent"].items() if v]; return "other" if left else "none"
def ev(a): return f"{a['impossible_tokens']} F" if a["evidence_against_declared"] is None else f"${a['evidence_against_declared']:.1f}$"
def lost(a): return ", ".join(x.split(" lost in ")[1].split(" of")[0].replace("%", "\\%") for x in (a.get("other explanations left") or []))
NAME = {"release": "0.35.0", "topp_0.99": "\\texttt{top\\_p} $-1$", "topp_1.001": "\\texttt{top\\_p} $+0.1$", "topp_0.999": "\\texttt{top\\_p} $-0.1$", "T_0.99": "temp. $-1$", "topk_1": "\\texttt{top\\_k} one more", "topp*0.99": "\\texttt{top\\_p} $-1$"}
KIND = {"card": "model card", "no top-k": "no \\texttt{top\\_k}", "warm": "warm", "min-p": "\\texttt{min\\_p}", "min-p, top-k 40": "\\texttt{min\\_p}, \\texttt{top\\_k} 40"}
def line(name, how, kind, n, forb, a, b):
    p = b["still_possible_percent"]; q = a["still_possible_percent"]
    return " & ".join([name, how, KIND.get(kind, kind), str(forb), ver(a), iv(q, "topp"), ver(b), ev(b), iv(p, "topp"), iv(p, "T"), iv(p, "minp"), iv(p, "topk"), lost(b) or ("" if "other explanations left" in b else "--")]) + " \\\\\n"
out = []; key = lambda r: (list(NAME).index(r["build"]), ["alone", "small batches", "large batches"].index(r["how"]), list(KIND).index(r["kind"]))
def two(r): ks = [k for k in r if k.startswith("after")]; return r[ks[0]], r[ks[1]]
out.append("\\multicolumn{13}{@{}l}{\\emph{vLLM 0.35.0, Qwen3-0.6B, and planted errors in it}} \\\\\n")
order = ["release", "topp_0.99", "topp_0.999", "topp_1.001", "T_0.99", "topk_1"]
T = L("applied_traffic")
for r in T:  # judged again (chat note in edge-pairs.md): the first record says 0.5, the saved scores give 0.7
    if (r["build"], r["how"], r["kind"]) == ("release", "large batches", "warm"): two(r)[1]["still_possible_percent"]["T"] = ["-0.1", "0.7"]
for r in sorted(T, key=lambda r: (order.index(r["build"]),) + key(r)[1:]): out.append(line(NAME[r["build"]], {"alone": "alone", "small batches": "small", "large batches": "large"}[r["how"]], r["kind"], r["tokens"], r["forbidden"], *two(r)))
S = {json.loads(x)["file"]: json.loads(x) for x in open("data/applied_saved.jsonl")}
for f, nm, forb in (("hrb/topp_1.01", "\\texttt{top\\_p} $+1$", 181), ("hrb/T_1.01", "temp. $+1$", 21)):
    r, = [v for k, v in S.items() if f in k and k.endswith("ordinary.gz")]; a, b = r["results"]; assert b["impossible_tokens"] == forb, b["impossible_tokens"]; out.append(line(nm, "alone", "card", 0, forb, a, b))
out.append("\\addlinespace[2pt]\n\\multicolumn{13}{@{}l}{\\emph{With the 16-bit change, Qwen3-0.6B}} \\\\\n")
for f, nm, forb in (("hra/425c4eafb0", "\\#48641", 87), ("hrd/release", "0.26.0", 85)):
    r, = [v for k, v in S.items() if f in k and k.endswith("ordinary.gz")]; a, b = r["results"]; assert b["impossible_tokens"] == forb, (f, b["impossible_tokens"]); out.append(line(nm, "alone", "card", 0, forb, a, b))
out.append("\\addlinespace[2pt]\n\\multicolumn{13}{@{}l}{\\emph{SGLang 1.0.1, Qwen3-0.6B, and planted errors in it}} \\\\\n")
for r in sorted(L("18f48c71"), key=lambda r: (r["build"] != "release", list(KIND).index(r["kind"]))): out.append(line({"release": "1.0.1"}.get(r["build"], NAME.get(r["build"], r["build"])), "alone", r["kind"], 0, r["forbidden"], *two(r)))
r, = [v for k, v in S.items() if "hrc/topp_1.01" in k and k.endswith("ordinary.gz")]; a, b = r["results"]; out.append(line("\\texttt{top\\_p} $+1$", "alone", "card", 0, b["impossible_tokens"], a, b))
out.append("\\addlinespace[2pt]\n\\multicolumn{13}{@{}l}{\\emph{vLLM 0.26.0, GLM-4.7-Flash-FP8}} \\\\\n")
for r in sorted(L("a690d042"), key=lambda r: list(KIND).index(r["kind"])): out.append(line("0.26.0", "alone", r["kind"], 0, r["forbidden"], *two(r)))
open("applied_traffic_table.tex", "w").write("".join(out) + "\\bottomrule\n")
C = L("applied_cuts"); W = [("hc25/02c01f442b", "before the 16-bit change"), ("hc25/425c4eafb0", "16-bit change"), ("hc25/1134545b6f", "its revert"), ("ht26/release", "0.26.0"), ("hc35/e87f2af7a5", ""), ("hc35/9792639fe1", ""), ("hc35/28813522cd", ""), ("ht35/release", "0.35.0"), ("htg26/release", "0.26.0, GLM"), ("htg35/release", "0.35.0, GLM"),
 ("hpv/topp_0.999", "\\texttt{top\\_p} $-0.1$"), ("hpv/topp_1.01", "\\texttt{top\\_p} $+1$"), ("hpv/minp_0.999", "\\texttt{min\\_p} $-0.1$"), ("hpw/minp_1.01", "\\texttt{min\\_p} $+1$"), ("hpw/T_0.999", "temp. $-0.1$"), ("hpw/T_1.01", "temp. $+1$"), ("hpv/topk_1", "\\texttt{top\\_k} one more"),
 ("hts1/release", "SGLang 1.0.1"), ("hpt/topp_0.999", "\\texttt{top\\_p} $-0.1$"), ("hpt/topp_1.01", "\\texttt{top\\_p} $+1$"), ("hpu/minp_0.999", "\\texttt{min\\_p} $-0.1$"), ("hps/minp_1.01", "\\texttt{min\\_p} $+1$"), ("hps/topk_1", "\\texttt{top\\_k} one more")]
W = [(a, {"hc35/28813522cd": "main branch, 19 December", "hc35/9792639fe1": "this repair (\\#66792)", "hc35/e87f2af7a5": "before the repair of the lost token"}.get(a, b)) for a, b in W]
def cell(d, kind, wave, k):
    r = [x for x in d["results"] if x["kind"] == "beside " + kind and x["wave"] == wave]
    if not r: return "--"
    r = r[0]; p = r["still_possible_percent"]
    if kind == "minp+topp": return "fits" if r["declared"] == "fits" else "\\textbf{lost, %s}" % lost(r).replace("100\\%, 99\\%", "99 to 100\\%")
    e = "" if r["declared"] == "fits" else (f"{r['impossible_tokens']} F: " if r["evidence_against_declared"] is None else f"$10^{{{r['evidence_against_declared']:.0f}}}$: ")
    s = iv(p, k) if k != "topk" or r["declared"] != "fits" else "exact"; t = "{\\bfseries\\boldmath %s}" % (e + s) if e else s; return t
i = {"hc25/02c01f442b": "\\multicolumn{5}{@{}l}{\\emph{vLLM, Qwen3-0.6B, unmodified builds and releases}} \\\\\n", "htg26/release": "\\addlinespace[2pt]\n\\multicolumn{5}{@{}l}{\\emph{vLLM, GLM-4.7-Flash-FP8}} \\\\\n", "hpv/topp_0.999": "\\addlinespace[2pt]\n\\multicolumn{5}{@{}l}{\\emph{vLLM 0.35.0, Qwen3-0.6B, planted errors in percent}} \\\\\n", "hts1/release": "\\addlinespace[2pt]\n\\multicolumn{5}{@{}l}{\\emph{SGLang 1.0.1, Qwen3-0.6B, planted errors in percent}} \\\\\n"}
with open("applied_cuts_table.tex", "w") as o:
    for f, nm in W:
        d, = [x for x in C if f in x["file"]]; o.write(i.get(f, "") + " & ".join([{"SGLang 1.0.1": "none", "0.26.0, GLM": "0.26.0", "0.35.0, GLM": "0.35.0"}.get(nm, nm)] + [cell(d, k, w, q) for k, w, q in (("topp", "alone", "topp"), ("minp", "alone", "minp"), ("topk", "alone", "topk"), ("minp+topp", "beside greedy", ""))]) + " \\\\\n")
    o.write("\\bottomrule\n")
with open("nearcut_table.tex", "w") as o:
    for f, nm in (("hra", "16-bit change"), ("hrd", "0.26.0"), ("T_1.01", "temperature $+1\\%$"), ("topp_1.01", "\\texttt{top\\_p} $+1\\%$")):
        d, = [x for x in L("nearcut") if f in x["dir"] + x["file"]]; print(json.dumps(d))
        for w in d["inside"]: o.write(" & ".join([nm if w is d["inside"][0] else "", f"{w['within'] * 100:g}", str(w["rows"]), f"{w['due']:.1f}", str(w["came"]), sci(w['chance'])]) + " \\\\\n")
    o.write("\\bottomrule\n")

