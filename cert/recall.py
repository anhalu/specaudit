"""Study 5: the computed test on many builds. RC_ROLE=ask: one engine start, answer all waves. Else: compute, start the builds (RC_JOBS = build:mode,...), judge."""
import os, sys, json, time, random, shutil, subprocess, threading, queue, traceback
E = os.environ; ENG = E["CERT_ENGINE"]; HERE = os.path.dirname(os.path.abspath(__file__))


def ask(job, out, mode, port):
    J = json.load(open(job)); Q = J["requests"]; [q.update(bias={int(k): v for k, v in q["bias"].items()}) for q in Q if q.get("bias")]; R = dict(answers=[], error=None); D = J["ckpt"]
    def end(err=None): R["error"] = err; json.dump(R, open(out, "w")); os._exit(0)
    try:
        if ENG == "vllm":
            E["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"; from vllm import LLM, SamplingParams; import vllm; R["version"] = vllm.__version__; R["file"] = vllm.__file__
            llm = LLM(model=D, dtype="bfloat16", max_num_seqs=256, max_model_len=128, max_num_batched_tokens=16384, gpu_memory_utilization=.25, kv_cache_memory_bytes=2 * 2 ** 30, enable_prefix_caching=False, seed=0, **(dict(speculative_config=dict(method="ngram", num_speculative_tokens=4, prompt_lookup_max=3, prompt_lookup_min=1)) if mode == "ngram" else {}), **json.loads(E.get("RC_FLAGS", "{}")))
            def par(q):
                p = SamplingParams(temperature=q["T"], seed=q["seed"], max_tokens=q["max"], frequency_penalty=q.get("freq", 0.), presence_penalty=q.get("pres", 0.), repetition_penalty=q.get("rep", 1.), min_tokens=q.get("mint", 0), logit_bias=q.get("bias"), top_k=q.get("topk", -1), top_p=q.get("topp", 1.), min_p=q.get("minp", 0.), stop_token_ids=q.get("stop"), detokenize=False, **(dict(logprobs=20) if q.get("lp") else {}))
                if "badw" in q: p._bad_words_token_ids = q["badw"]
                return p
            def go(w):
                a = [None] * len(w); ok = []
                for i, j in enumerate(w):
                    try: ok.append((i, j, par(Q[j])))
                    except Exception as e: a[i] = "refused: " + str(e)[:80]
                for (i, _, _), o in zip(ok, llm.generate([{"prompt_token_ids": Q[j]["prompt"]} for _, j, _ in ok], [p for _, _, p in ok], use_tqdm=False)): a[i] = list(o.outputs[0].token_ids) if not Q[w[0]].get("lp") else [list(o.outputs[0].token_ids), [[[t, x.logprob] for t, x in d.items()] for d in o.outputs[0].logprobs]]
                return a
        else:
            import sglang
            e = sglang.Engine(model_path=D, dtype="bfloat16", mem_fraction_static=.25, max_running_requests=256, max_total_tokens=100000, context_length=160, random_seed=0, disable_radix_cache=True, port=port, **(dict(speculative_algorithm="NGRAM", speculative_num_draft_tokens=5) if mode == "ngram" else {}))
            def par(q):
                d = dict(temperature=q["T"], max_new_tokens=q["max"], frequency_penalty=q.get("freq", 0.), presence_penalty=q.get("pres", 0.), repetition_penalty=q.get("rep", 1.), min_new_tokens=q.get("mint", 0), stop_token_ids=q.get("stop"), top_k=q.get("topk", -1), top_p=q.get("topp", 1.), min_p=q.get("minp", 0.))
                if q.get("bias"): d["logit_bias"] = {str(k): v for k, v in q["bias"].items()}
                if q["seed"]: d["sampling_seed"] = q["seed"]
                return d
            def go(w):                                              # SGLang refuses min-p with n-gram drafts, in words: such requests are not sent
                ok = [(i, j) for i, j in enumerate(w) if not (mode == "ngram" and "minp" in Q[j])]; a = ["skip"] * len(w)
                if ok:
                    for (i, _), o in zip(ok, e.generate(input_ids=[Q[j]["prompt"] for _, j in ok], sampling_params=[par(Q[j]) for _, j in ok], **(dict(return_logprob=True, top_logprobs_num=20, logprob_start_len=-1) if Q[w[0]].get("lp") else {}))): a[i] = o["output_ids"] if not Q[w[0]].get("lp") else [o["output_ids"], [[[x[1], x[0]] for x in d] for d in o["meta_info"]["output_top_logprobs"]]]
                return a
        for w in J["waves"]: t0 = time.time(); R["answers"].append(go(w[1])); R.setdefault("seconds", []).append(round(time.time() - t0, 2))
    except BaseException: end(traceback.format_exc()[-1200:])
    end()


def overlay(build, mode):
    import importlib.util
    pk = "vllm" if ENG == "vllm" else "sglang"; d = f"/tmp/ov/{build}_{mode}"
    if build.startswith("clean"): return ""
    src = os.path.dirname(importlib.util.find_spec(pk).origin); shutil.copytree(src, f"{d}/{pk}", symlinks=True, ignore=shutil.ignore_patterns("__pycache__")); pl = dict(F="plant.py", G="plant2.py", H="plant3.py", J="plant4.py", K="plant5.py", V="plant6.py", S="plant6.py")[build[0]]
    r = subprocess.run([sys.executable, f"{HERE}/{pl}", build, f"{d}/{pk}"], capture_output=True, text=True); assert r.returncode == 0, (r.stdout + r.stderr)[-500:]; return d


def released_kernel_keeps(z, topk, topp, tok):
    """Known defect of vLLM 0.35.0 (issue 60030): in batches above 64 its top-p search can keep the whole row. True if the released kernel itself, called on this computed row, keeps this token."""
    import torch; from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton as f
    V = len(z); Y = z.float().repeat(256, 1); k = torch.full((256,), int(topk), dtype=torch.int32, device="cuda"); return bool(torch.isfinite(f(Y, None if topk >= V else k, torch.full((256,), float(topp), device="cuda"))[0, tok]))


def allowed(S, rows, chunk=96, known=None):
    """Replay the engine's own answers. A sampled token must lie in the allowed set. Returns {row: step of the first token outside}; a token that the known defect explains is put in `known` instead."""
    import torch, fgate as G
    V = S.shape[1]; SG = S.cuda(); bad = {}; order = sorted(range(len(rows)), key=lambda j: -len(rows[j]["out"]))
    for a in range(0, len(rows), chunk):
        J = order[a:a + chunk]; Q = [rows[j] for j in J]; n = len(Q); g = lambda f, d, t=torch.float64: torch.tensor([q.get(f, d) for q in Q], dtype=t, device="cuda")[:, None]
        q = dict(T=g("T", 1.), freq=g("freq", 0.), pres=g("pres", 0.), rep=g("rep", 1.), mint=g("mint", 0), topk=g("topk", V, torch.long), topp=g("topp", 1.), minp=g("minp", 0.), bias=torch.zeros(n, V, dtype=torch.float64, device="cuda"), stop=torch.zeros(n, V, dtype=torch.bool, device="cuda")); q["stop"][:, G.STOPS] = True
        cnt = torch.zeros(n, V, dtype=torch.float64, device="cuda"); inp = torch.zeros(n, V, dtype=torch.bool, device="cuda"); last = torch.tensor([z["prompt"][-1] for z in Q], device="cuda"); ism = q["mint"] > 0; ar = torch.arange(n, device="cuda"); q["shift"] = q["first"] = cnt
        for i, z in enumerate(Q):
            for t, b in z.get("bias", {}).items(): q["bias"][i, int(t)] = b
            q["stop"][i, z.get("stop", [])] = True; inp[i, z["prompt"]] = True
        for s in range(max(len(z["out"]) for z in Q)):
            live = torch.tensor([len(z["out"]) > s for z in Q], device="cuda"); tok = torch.tensor([z["out"][s] if len(z["out"]) > s else 0 for z in Q], device="cuda"); h = [z["out"][:s] for z in Q]; any("badw" in z for z in Q) and q.update(ban=G.bans(Q, h, V)); w, edge = G.rule(SG[last % G.R].double(), q, s, cnt, inp, cnt, ism)
            v = w.gather(1, tok.clamp(0, V - 1)[:, None])[:, 0]; z0 = G.rule(SG[last % G.R].double(), dict(q, topk=torch.full_like(q["topk"], V), topp=torch.ones_like(q["topp"]), minp=torch.zeros_like(q["minp"])), s, cnt, inp, cnt, ism)[0]; same = z0.gather(1, tok.clamp(0, V - 1)[:, None])[:, 0] == torch.where(torch.isfinite(w), z0, float("inf")).min(1).values; out = live & ((~torch.isfinite(v) & ~edge & ~same) | (tok < 0) | (tok >= V))
            for i in out.nonzero()[:, 0].tolist():
                if known is not None and 0 <= int(tok[i]) < V and "topp" in Q[i] and released_kernel_keeps(G.rule(SG[last % G.R].double(), dict(q, topk=torch.full_like(q["topk"], V), topp=torch.ones_like(q["topp"])), s, cnt, inp, cnt, ism)[0][i], q["topk"][i, 0], q["topp"][i, 0], int(tok[i])): known.add((J[i], s)); continue
                bad.setdefault(J[i], s)
            tok = tok.clamp(0, V - 1); cnt[ar, tok] += live.double(); last = torch.where(live, tok, last)
    return bad


def main():
    import torch, numpy as np; sys.path.insert(0, HERE); import fgate as G, wgate as W; from safetensors.torch import load_file
    OUT = E["OUT"]; DIR = E["FR_DIR"]; D = OUT + "/ckpt"; os.makedirs(D, exist_ok=True); T0 = time.time(); F = open(OUT + "/recall.jsonl", "a"); lk = threading.Lock(); G.SGL = ENG == "sglang"
    def say(**r):
        with lk: print("RESULT " + json.dumps(r), flush=True); F.write(json.dumps(r) + "\n"); F.flush()
    for f in ("model.safetensors", "config.json"): os.path.exists(D + "/" + f) or os.symlink(DIR + "/" + f, D + "/" + f)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"): shutil.copy("MODELS/Qwen3-0.6B/" + f, D + "/" + f)
    JOBS = [j.split(":") for j in E["RC_JOBS"].split(",")]; n_done = [0]
    def tick(ph, n, of): print("::progress:: " + json.dumps(dict(phase=ph, step=n, of=of, unit="builds" if ph == "builds" else "parts", t=round(time.time() - T0))), flush=True)
    tick("compute", 0, 1); S = load_file(DIR + "/rows.st")["S"]; r = random.Random(5)
    C = [q for w in G.requests(S, 31, 3000) for q in w]; C += [q for i, o in enumerate((["mint", "stop"], ["topp", "minp"]) + ((["badw"],) if ENG == "vllm" else ())) for w in G.requests(S, 200 + i, 500, only=o) for q in w]
    C += [q for i in range(2) for w in G.requests(S, 210 + i, 300, only=["mint", "lift"] + ["topp"] * i) for q in w][:700]; C += [q for i, p in enumerate(("freq", "pres", "rep", "mint", "bias", "topk", "topp", "minp", "stop")) for q in [q for w in G.requests(S, 300 + i, 120, only=[p]) for q in w][:120]]
    import edge; re_ = random.Random(8); torch.manual_seed(8); t0 = time.time(); ED = [dict(q, edge=f) for f in edge.KN for q in edge.find(S.cuda(), f, re_)]; sec = time.time() - t0
    if G.SGL: [q.update(topp=.95) for q in C if q["T"] > 0 and not any(f in q for f in ("topk", "topp", "minp"))]      # SGLang keys the noise in another way when no request of the batch has a filter
    e0 = len(C); C += ED; LIB = ["mint forgets the first end token", "mint forgets the second end token", "mint forgets the own stops"] + [f for f in G.FAULTS if not (G.SGL and f in ("rep skips the prompt", "top-p before min-p", "least token lost"))] + (["no blocked phrase", "blocked phrase one token late"] if not G.SGL else []) + (["penalties shifted by one", "penalties replace the first token"] if G.SGL else []); Z = W.answers(S, C, "rank" if G.SGL else "hash", None, faults=LIB); torch.cuda.empty_cache()
    idx = [j for j, z in enumerate(Z) if z["ok"] and not z["alt"]]; M = np.array([[f in Z[j]["first"] for f in LIB] for j in idx]); cs = [idx[i] for i in W.choose(M, np.array([len(Z[j]["out"]) for j in idx], float))]
    U = [q for w in G.requests(S, 77, 400) for q in w if q["T"] > 0][:300]; [q.update(seed=None) for q in U]; n0 = len(C); C += U; u = list(range(n0, len(C))); U2 = [q for w in G.requests(S, 78, 2200) for q in w if q["T"] > 0][:1000]; [q.update(seed=None) for q in U2]; u2 = list(range(len(C), len(C) + len(U2))); C += U2; u2_ = u; keys = ("freq", "pres", "rep", "mint", "bias", "topk", "topp", "minp", "stop", "badw"); only = {p: [j for j in idx if p in C[j] and all(f == p or f not in C[j] for f in keys)][:128] for p in keys}
    ed = [j for j in idx if e0 <= j < n0]; say(what="edge set", found=len(ED), clear=len(ed), seconds=round(sec, 1), by_parameter={f: sum(C[j]["edge"] == f for j in ed) for f in edge.KN}); waves = [["warm-up", u[:64]], ["edge", ed], ["edge in a full batch", ed + u2_[:256 - len(ed)]], ["chosen", cs + u[:256 - len(cs)]], ["all", idx + u]] + [["only " + p, w] for p, w in only.items() if w] + [["alone", [j]] for j in cs[:16]] + [["sampled only, some without a seed", [j for j in idx if C[j]["T"] > 0][:700] + u], ["no seeds, sampled only", u2], ["no seeds, beside greedy", u2[:500] + [j for j in idx if C[j]["T"] <= 0][:200]]]; even = int((S.float().softmax(1).max(1).values - .15).abs().argmin()); twin = len(C); C += [dict(kind="twin", T=1., seed=None, topp=.95, max=8, prompt=[9, even]), dict(kind="twin", T=1., seed=4711, topp=.95, max=8, prompt=[9, even])]; waves.append(["64 equal requests", [twin] * 64 + [twin + 1] * 2]); ADDED = ("edge", "edge in a full batch", "sampled only, some without a seed", "no seeds, sampled only", "no seeds, beside greedy"); mix = next(w[1] for w in waves if w[0] == "all"); r.shuffle(mix); [random.Random(6).shuffle(w[1]) for w in waves if w[0] in (ADDED[2], ADDED[4])]
    say(what="test", engine=ENG, candidates=n0, clear=len(idx), chosen=len(cs), changed_by_fault=dict(zip(LIB, map(int, M.sum(0)))), waves={w[0]: len(w[1]) for w in waves}); job = OUT + "/job.json"; json.dump(dict(ckpt=D, requests=C, waves=waves), open(job, "w")); tick("compute", 1, 1); tick("builds", 0, len(JOBS)); q = queue.Queue(); [q.put((i, *j)) for i, j in enumerate(JOBS)]
    def worker(k):
        time.sleep(12 * k)
        while True:
            try: i, b, m = q.get_nowait()
            except queue.Empty: return
            o = f"{OUT}/{b}_{m}.json"; t = time.time(); err = None
            try:
                ov = overlay(b, m); env = dict(E, RC_ROLE="ask", PYTHONPATH=":".join(x for x in (ov, E.get("PYTHONPATH", "")) if x), PYTHONDONTWRITEBYTECODE="1"); p = subprocess.Popen([sys.executable, HERE + "/recall.py", job, o, m, str(31000 + 400 * k + 20 * (i % 18))], env=env, stdout=open(f"{OUT}/{b}_{m}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True, cwd="/tmp")
                try: p.wait(600)
                except subprocess.TimeoutExpired: err = "no answer in 500 s"
                try: os.killpg(p.pid, 9)
                except Exception: pass
            except Exception as e: err = "harness: " + str(e)[-400:]
            if not os.path.exists(o): json.dump(dict(answers=[], error=err or "died: " + open(f"{OUT}/{b}_{m}.log", errors="ignore").read()[-500:]), open(o, "w"))
            with lk: n_done[0] += 1
            tick("builds", n_done[0], len(JOBS)); print("ran", b, m, round(time.time() - t), "s", flush=True); b.startswith("clean") or shutil.rmtree(f"/tmp/ov/{b}_{m}", ignore_errors=True)
    T = [threading.Thread(target=worker, args=(k,)) for k in range(int(E.get("RC_PAR", "3")))]; [t.start() for t in T]; [t.join() for t in T]; tick("judge", 0, len(JOBS)); RES = {}
    for n, (b, m) in enumerate(JOBS):
        A = json.load(open(f"{OUT}/{b}_{m}.json")); ch = {}; sup = []; at = []; waived = 0; whole = set()
        for wi, a in enumerate(A["answers"]):
            for i, (j, o) in enumerate(zip(waves[wi][1], a)):
                if o == "skip": continue
                if o is None or isinstance(o, str): ch[wi, i] = ("refused", None, None, []); continue
                exact = j < n0 and (C[j]["T"] <= 0 or m == "default")
                if exact:
                    z = Z[j]; d = z["out"]
                    if o == d: continue
                    s = next((x for x in range(min(len(o), len(d))) if o[x] != d[x]), min(len(o), len(d))); tok = o[s] if s < len(o) else None; nm = [f for f, (c, v) in z["first"].items() if c == s and v == tok]
                    if ENG == "vllm" and "least token lost" in nm: waived += 1; continue
                    ch[wi, i] = ("answer", s, tok, nm)
                elif C[j]["T"] > 0 and o: sup.append(dict(C[j], out=o)); at.append((wi, i))
        for x, s in (allowed(S, sup, known=whole if ENG == "vllm" else None) if sup else {}).items(): ch[at[x]] = ("outside the allowed set", s, sup[x]["out"][s], [])
        for wi, a in enumerate(A["answers"]):
            if waves[wi][0] == "64 equal requests" and len({json.dumps(o) for o in a[:64]}) == 1: ch[wi, 0] = ("equal requests without a seed all agree", None, None, [])
        RES[b, m] = (ch, A["error"], [waived, len(whole)], len(sup)); tick("judge", n + 1, len(JOBS))
    for (b, m), v in RES.items():
        if b.startswith("clean") and v[1]: say(what="STOP", why="the unmodified build failed: harness error, no verdicts", build=b, mode=m, error=v[1][-400:]); sys.exit(1)
    for k in [k for k, v in RES.items() if v[1] and "harness: " in v[1]]: say(what="no verdict", build=k[0], mode=k[1], error=RES[k][1][-300:]); del RES[k]
    base = {m: {k for b in ("clean",) for k in RES.get((b, m), ({},))[0]} for m in ("default", "ngram")}
    for (b, m), (ch, err, wv, ns) in RES.items():
        new = {k: v for k, v in ch.items() if b == "clean" or k not in base[m]}; by = {}; nm = {}; kd = {}
        for (wi, i), v in new.items(): x = waves[wi][0]; by[x] = by.get(x, 0) + 1; kd[v[0]] = kd.get(v[0], 0) + 1; [nm.__setitem__(f, nm.get(f, 0) + 1) for f in v[3]]
        say(what="build", build=b, mode=m, caught=bool(new or err), new_changes=len(new), by_wave=by, kind=kd, names=dict(sorted(nm.items(), key=lambda x: -x[1])[:4]), unnamed=sum(not v[3] for v in new.values() if v[0] == "answer"), waived=wv, checked_by_set=ns, error=(err or "")[-300:] or None, example=next(([k, C[waves[k[0]][1][k[1]]], v] for k, v in new.items()), None) if b.startswith("clean") else None)
    say(what="edge set", shown=sorted({f"{b}:{m}" for (b, m), v in RES.items() if any(waves[k[0]][0].startswith("edge") and x[0] == "answer" and k not in base[m] for k, x in v[0].items())}))
    J = {}; [J.setdefault(b, []).append((bool([k for k in c if k not in base[m]]) or bool(e), bool([k for k in c if k not in base[m] and waves[k[0]][0] == "chosen"]) or bool(e), bool([k for k in c if k not in base[m] and waves[k[0]][0] not in ADDED]) or bool(e))) for (b, m), (c, e, _, _) in RES.items() if not b.startswith("clean")]
    say(what="sum", engine=ENG, builds=len(J), caught=sorted(b for b, v in J.items() if any(x[0] for x in v)), missed=sorted(b for b, v in J.items() if not any(x[0] for x in v)), caught_by_original_waves=sorted(b for b, v in J.items() if any(x[2] for x in v)), caught_by_chosen_wave=sorted(b for b, v in J.items() if any(x[1] for x in v)), minutes=round((time.time() - T0) / 60, 1))


if __name__ == "__main__": ask(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])) if E.get("RC_ROLE") == "ask" else main()
