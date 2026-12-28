"""budget_count.py DATA: for every counted vLLM build that is accused of thinking_token_budget, the plain answers
(budget.json) counted: in how many does the thinking end. No parser on these servers, so the end is in the text."""
import glob, json, re, sys
print("| build | server | endpoint | value sent | status | thinking ended |\n|---|---|---|---|---|---|")
for f in sorted(glob.glob(sys.argv[1] + "/v12*/*/budget.json"), key=lambda f: re.search(r"v(12\d\d)/", f)[1] + f):
    b, s = re.search(r"v(12\d\d)/([^/]+)/", f).groups()
    for q in json.load(open(f)):
        A = q["answers"]; on = "thinking_token_budget" in q["body"]
        print(f"| {b[2:]} December | {s} | {q['path']} | {'yes' if on else 'no'} | {sorted({a[0] for a in A})} | {sum('</think>' in a[1] for a in A)} of {len(A)} |")
