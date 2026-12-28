"""Blind set 5: lists all sites x operators in the files on the way from the parsed request to the returned token, and shuffles them.
  blind5_mutate.py list <folder that holds vllm/> <seed file> <out.json>     The rules are in cert/BLIND5_RULES.md."""
import ast, glob, hashlib, json, os, random, re, sys
FILES = {   # place -> files; a folder ends with /
 "outside": ["vllm/sampling_params.py", "vllm/entrypoints/openai/completion/protocol.py", "vllm/entrypoints/openai/completion/serving.py", "vllm/entrypoints/openai/chat_completion/protocol.py", "vllm/entrypoints/openai/chat_completion/serving.py",
   "vllm/entrypoints/openai/chat_completion/batch_serving.py", "vllm/entrypoints/serve/engine/protocol.py", "vllm/entrypoints/serve/engine/serving.py", "vllm/entrypoints/serve/utils/api_utils.py", "vllm/v1/engine/__init__.py", "vllm/v1/engine/input_processor.py", "vllm/v1/engine/parallel_sampling.py",
   "vllm/v1/engine/detokenizer.py", "vllm/v1/engine/output_processor.py", "vllm/v1/engine/logprobs.py", "vllm/v1/core/sched/utils.py", "vllm/v1/core/sched/scheduler.py", "vllm/v1/core/sched/async_scheduler.py", "vllm/v1/structured_output/"],
 "inside": ["vllm/v1/worker/gpu/sample/", "vllm/v1/sample/ops/", "vllm/v1/worker/gpu/model_runner.py"],
 "drafter": ["vllm/v1/worker/gpu/spec_decode/"]}
MIXED = ("scheduler.py", "model_runner.py"); DRAFT = re.compile(r"draft|spec_|specul|reject", re.I)
RUNNER = re.compile(r"sampl|logit|draft|spec", re.I)   # of the model runner only functions with such a name
OPS = {"compare_boundary": "< and <=, > and >= exchanged", "compare_swap": "< and >, == and !=, is and is not, in and not in exchanged", "off_by_one": "a whole number plus or minus 1", "wrong_constant": "a number doubled, halved or set to 0; True and False exchanged",
 "arithmetic": "+ and -, * and / exchanged", "logic": "and and or exchanged, or one side dropped", "drop_statement": "a statement without effect", "double_statement": "a statement twice", "drop_branch": "a condition always false or always true", "swap_order": "two neighbour statements exchanged",
 "wrong_variable": "another variable of the same function with the same annotation or the same last part of its name", "state_not_updated": "an attribute or an element not written", "wrong_index": "index 0, or the index minus 1", "lower_precision": "a float type of half the bits", "min_max": "min and max, any and all exchanged",
 "swap_values": "the two values of a conditional expression exchanged", "drop_argument": "a named argument of a call left out"}
C1 = {ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">"}; C2 = {ast.Lt: ">", ast.Gt: "<", ast.LtE: ">=", ast.GtE: "<=", ast.Eq: "!=", ast.NotEq: "==", ast.Is: "is not", ast.IsNot: "is", ast.In: "not in", ast.NotIn: "in"}
AR = {ast.Add: "-", ast.Sub: "+", ast.Mult: "/", ast.Div: "*", ast.FloorDiv: "*"}; MM = {"min": "max", "max": "min", "any": "all", "all": "any", "minimum": "maximum", "maximum": "minimum", "clamp_min": "clamp_max", "clamp_max": "clamp_min", "argmax": "argmin", "amax": "amin"}
FP = {"float64": "float32", "double": "float32", "float32": "float16", "float16": "bfloat16", "bfloat16": "float16"}
SIMPLE = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.Delete)
def expand(root):
    for place, L in FILES.items():
        for f in L:
            for g in (sorted(glob.glob(os.path.join(root, f, "**", "*.py"), recursive=True)) if f.endswith("/") else [os.path.join(root, f)]): yield place, os.path.relpath(g, root)
def sites(root, place, f):
    b = open(os.path.join(root, f), "rb").read(); T = ast.parse(b); off = [0]; out = []
    for l in b.split(b"\n"): off.append(off[-1] + len(l) + 1)
    pos = lambda n: (off[n.lineno - 1] + n.col_offset, off[n.end_lineno - 1] + n.end_col_offset); seg = lambda n: b[slice(*pos(n))].decode()
    def add(op, a, z, new, st, fn):
        s = b[slice(*pos(st))].decode(); p = place
        if f.endswith(MIXED): p = "drafter" if DRAFT.search(s if not isinstance(st, (ast.If, ast.For, ast.While, ast.With, ast.Try)) else s.split("\n")[0]) else place
        if f.endswith("model_runner.py") and not RUNNER.search(fn): return
        if b[a:z].decode() != new: out.append(dict(place=p, file=f, op=op, fn=fn, line=b[:a].count(b"\n") + 1, st=[st.lineno, st.end_lineno], a=a, z=z, old=b[a:z].decode(), new=new))
    def names(fd):
        V = {}
        for n in ast.walk(fd):
            if isinstance(n, ast.arg): V[n.arg] = ast.unparse(n.annotation) if n.annotation else None
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store): V.setdefault(n.id, None)
        V.pop("self", None); V.pop("cls", None); return V
    def expr(e, st, fn, V):   # every expression below e
        if e is None or isinstance(e, ast.JoinedStr): return
        if isinstance(e, ast.Call) and re.match(r"(self\.)?_?(logger|logging|warnings)\b", seg(e.func)): return
        A = lambda op, n, new: add(op, *pos(n), new, st, fn)
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            for op, t in (("compare_boundary", C1), ("compare_swap", C2)):
                if type(e.ops[0]) in t: A(op, e, f"{seg(e.left)} {t[type(e.ops[0])]} {seg(e.comparators[0])}")
        if isinstance(e, ast.Constant):
            v = e.value
            if v is True or v is False: A("wrong_constant", e, str(not v))
            elif isinstance(v, int): [A("off_by_one", e, f"({v + d})" if v + d < 0 else str(v + d)) for d in (1, -1)]; [A("wrong_constant", e, str(w)) for w in {v * 2, v // 2, 0} - {v, v + 1, v - 1}]
            elif isinstance(v, float) and v == v and abs(v) != float("inf"): [A("wrong_constant", e, repr(w)) for w in {v * 2, v / 2, 0.0} - {v}]
        if isinstance(e, ast.BinOp) and type(e.op) in AR and not (isinstance(e.left, ast.Constant) and isinstance(e.left.value, str)): A("arithmetic", e, f"({seg(e.left)}) {AR[type(e.op)]} ({seg(e.right)})")
        if isinstance(e, ast.BoolOp):
            w = "or" if isinstance(e.op, ast.And) else "and"; A("logic", e, f" {w} ".join(f"({seg(x)})" for x in e.values)); own = "and" if w == "or" else "or"
            for i in range(len(e.values)): A("logic", e, "(" + f" {own} ".join(f"({seg(x)})" for j, x in enumerate(e.values) if j != i) + ")")
        if isinstance(e, ast.Name) and isinstance(e.ctx, ast.Load) and e.id in V:
            for o, an in V.items():
                if o != e.id and ((an and an == V[e.id]) or o.split("_")[-1] == e.id.split("_")[-1]): A("wrong_variable", e, o)
        if isinstance(e, ast.Subscript) and isinstance(e.ctx, ast.Load) and not isinstance(e.slice, (ast.Slice, ast.Tuple)) and not (isinstance(e.slice, ast.Constant) and isinstance(e.slice.value, str)): A("wrong_index", e.slice, "0"); A("wrong_index", e.slice, f"{seg(e.slice)} - 1")
        if isinstance(e, ast.Attribute) and e.attr in FP: A("lower_precision", e, f"{seg(e.value)}.{FP[e.attr]}")
        if isinstance(e, ast.Attribute) and e.attr in MM and isinstance(e.ctx, ast.Load): A("min_max", e, f"{seg(e.value)}.{MM[e.attr]}")
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in MM: A("min_max", e.func, MM[e.func.id])
        if isinstance(e, ast.IfExp): A("swap_values", e, f"({seg(e.orelse)}) if {seg(e.test)} else ({seg(e.body)})")
        if isinstance(e, ast.Call):
            for k in e.keywords:
                if k.arg:
                    q = [x for x in list(e.args) + [y.value if y.arg is None else y for y in e.keywords] if x is not k]; r = [("**" + seg(x) if any(y.arg is None and y.value is x for y in e.keywords) else seg(x)) for x in q]; A("drop_argument", e, f"{seg(e.func)}({', '.join(r)})")
        for c in ast.iter_child_nodes(e):
            if isinstance(c, ast.expr): expr(c, st, fn, V)
            elif isinstance(c, ast.keyword): expr(c.value, st, fn, V)
            elif isinstance(c, ast.comprehension): [expr(x, st, fn, V) for x in [c.iter] + c.ifs]
    def body(L, fn, V):
        for i, s in enumerate(L):
            if isinstance(s, (ast.Import, ast.ImportFrom, ast.Assert, ast.Raise, ast.Global, ast.Nonlocal)) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)): continue
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)): body(s.body, (fn + "." if fn else "") + s.name, names(s)); [expr(d, s.body[0], (fn + "." if fn else "") + s.name, {}) for d in s.args.defaults + [k for k in s.args.kw_defaults if k]]; continue
            if isinstance(s, ast.ClassDef): body(s.body, (fn + "." if fn else "") + s.name, {}); continue
            if isinstance(s, ast.If) and "TYPE_CHECKING" in seg(s.test): continue
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and re.match(r"(self\.)?_?(logger|logging|warnings)\b", seg(s.value.func)): continue
            if isinstance(s, SIMPLE) and fn:
                t = s.targets[0] if isinstance(s, ast.Assign) else getattr(s, "target", None); st = isinstance(t, (ast.Attribute, ast.Subscript))
                if not (isinstance(s, ast.AnnAssign) and s.value is None): add("state_not_updated" if st else "drop_statement", *pos(s), "pass", s, fn)
                if "\n" not in seg(s): add("double_statement", *pos(s), f"{seg(s)}; {seg(s)}", s, fn)
                if i + 1 < len(L) and isinstance(L[i + 1], SIMPLE) and not isinstance(getattr(L[i + 1], "value", None), ast.Constant):
                    a, z = pos(s)[0], pos(L[i + 1])[1]; n = L[i + 1]; add("swap_order", a, z, seg(n) + b[pos(s)[1]:pos(n)[0]].decode() + seg(s), s, fn)
            if isinstance(s, (ast.If, ast.While)): 
                if isinstance(s, ast.If): add("drop_branch", *pos(s.test), "False", s, fn); add("drop_branch", *pos(s.test), "True", s, fn)
                expr(s.test, s, fn, V)
            elif isinstance(s, (ast.For, ast.AsyncFor)): expr(s.iter, s, fn, V)
            elif isinstance(s, (ast.With, ast.AsyncWith)): [expr(w.context_expr, s, fn, V) for w in s.items]
            elif isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.Return)):
                if isinstance(s, ast.AugAssign) and type(s.op) in AR: add("arithmetic", *pos(s), f"{seg(s.target)} {AR[type(s.op)]}= {seg(s.value)}", s, fn)
                expr(s.value, s, fn, V)
            for k in ("body", "orelse", "finalbody"): body(getattr(s, k, None) or [], fn, V) if isinstance(getattr(s, k, None), list) else None
            for h in getattr(s, "handlers", []): body(h.body, fn, V)
    body(T.body, "", {}); return out
def apply(root, m):   # new bytes of the file
    b = open(os.path.join(root, m["file"]), "rb").read(); assert b[m["a"]:m["z"]].decode() == m["old"]; return b[:m["a"]] + m["new"].encode() + b[m["z"]:]
def order(root, seed):
    X = {}
    for place, f in expand(root):
        for m in sites(root, place, f): X.setdefault(json.dumps([m["file"], m["a"], m["z"], m["new"]]), m)
    R = random.Random(int.from_bytes(seed, "big")); G = {}
    for k in sorted(X): m = X[k]; G.setdefault((m["file"], m["op"], m["a"], m["z"]), []).append(m)
    L = [R.choice(G[k]) for k in sorted(G)]; R.shuffle(L); return L   # one entry for each site x operator, the seed picks the variant
if __name__ == "__main__":
    root, sf, out = sys.argv[2:5]; L = order(root, open(sf, "rb").read()); s = json.dumps(L).encode(); open(out, "wb").write(s); n = {}
    for m in L: n[m["place"]] = n.get(m["place"], 0) + 1
    print("sites x operators", len(L), n); print(hashlib.sha256(open(sf, "rb").read()).hexdigest(), " seed"); print(hashlib.sha256(s).hexdigest(), " order")
