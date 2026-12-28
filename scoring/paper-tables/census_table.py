"""Writes census_list.tex, the list of the 52 repaired defects, from data/real_defects_census.md.
The rows column of #54282 and #61161 is corrected to "no" (appendix.tex, app:census). Stops if the counts are not those of tab:census."""
import re, collections
rows = []
for l in open("data/real_defects_census.md"):
    if re.match(r"\| \d+ \| (vLLM|SGLang) ", l):
        c = [x.strip() for x in re.split(r"(?<!\\)\|", l)[1:-1]]
        pr = re.search(r"\[#(\d+)\]", c[1]).group(1) + (" " + m.group(0) if (m := re.search(r"\([ab]\)", c[1])) else "")
        yn = ["yes" if x.startswith("**yes") else "no" if x.startswith("**no") else 1 / 0 for x in c[8:11]]
        if pr in ("54282", "61161"):
            yn[0] = "no"
        rows.append((c[1].split()[0], pr, c[4], yn))
assert len(rows) == 52
want = {("yes",) * 3: 16, ("yes", "yes", "no"): 2, ("yes", "no", "yes"): 14, ("no", "yes", "yes"): 1, ("no", "yes", "no"): 10, ("no", "no", "yes"): 6, ("no",) * 3: 3}
got = dict(collections.Counter(tuple(r[3]) for r in rows))
assert got == want, got

def tex(s):
    out = []
    for i, p in enumerate(s.split("`")):
        p = p.replace("--", "-{}-").replace("^", "\\^{}").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#").replace("_", "\\_\\allowbreak ")
        if "2\\^{}-24" in p: p = p.replace("2\\^{}-24", "$2^{-24}$")
        out.append("\\texttt{" + p + "}" if i % 2 else re.sub(r"\b\w+(?:\\_\\allowbreak \w+)+", lambda m: "\\texttt{" + m.group(0) + "}", p))
    return "".join(out)
o = ["% written by census_table.py; do not edit"]
for part, (a, b) in enumerate(((0, 26), (26, 52))):
    cap = ("The 52 repaired defects, one by one: pull request, and which method could see the defect, as in \\cref{tab:census}." if part == 0
           else "\\Cref{tab:censuslist}, continued.")
    o += ["\\begin{table*}[p]", "\\caption{" + cap + "}", "\\label{tab:censuslist" + "b" * part + "}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
          "\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{0.68\\textwidth}lll@{}}", "\\toprule", "Repair & What was wrong & Rows & Direct & Builds \\\\", "\\midrule"]
    o += [f"{e} \\#{pr} & {tex(what)} & " + " & ".join(yn) + " \\\\" for e, pr, what, yn in rows[a:b]]
    o += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
open("census_list.tex", "w").write("\n".join(o))
print("52 rows, counts as printed")
