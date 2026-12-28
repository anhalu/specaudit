#!/usr/bin/env python3
"""A rival of kit/pathcheck.py: the test an engineer inside vLLM would write. It builds requests with vLLM's own classes and compares the sampling values that come out with the declared ones. It asks no server and needs no GPU.
Copy of cert/path_inprocess.py for the sealed set: the package holds the label already, so no label file is written; errors print no source and no path.
usage: PYTHONPATH=<folder with the package> process.py <path_groups.json> <group> <model folder> [label ...]      (the label is only a name)"""
import os, sys
HERE = os.path.abspath(__file__)


def quiet(kind, x, tb):
    """Only the type of an error and the line of this file: nothing of the package under test is printed."""
    line = 0
    while tb:
        if os.path.abspath(tb.tb_frame.f_code.co_filename) == HERE: line = tb.tb_lineno
        tb = tb.tb_next
    print(f"ERROR {kind.__name__} at own line {line}", flush=True); os._exit(3)


sys.excepthook = quiet
import json, time
T0 = time.time()
from importlib import import_module
import vllm
from vllm.config.model import ModelConfig
NEUTRAL = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)
OTHER = dict(temperature=0.55, top_p=0.65, top_k=7, min_p=0.11, presence_penalty=0.25, frequency_penalty=-0.35, repetition_penalty=1.3)
MORE = dict(allowed_token_ids=[5, 6], logit_bias={"7": 2.0}, bad_words=["no"], min_tokens=3, seed=11, thinking_token_budget=9)
PROTOCOL = "vllm.entrypoints.openai."; M = [{"role": "user", "content": "x"}]
ENDPOINTS = dict(completions=("completion", "CompletionRequest", dict(prompt="x")), chat=("chat_completion", "ChatCompletionRequest", dict(messages=M)), batch=("chat_completion", "BatchChatCompletionRequest", dict(messages=[M])), responses=("responses", "ResponsesRequest", dict(input="x")))


def request(endpoint, sent):
    """The request object of an endpoint, or the reason why there is none. A batch is split into its chats by vLLM's own function."""
    folder, name, body = ENDPOINTS[endpoint]
    c = getattr(import_module(f"{PROTOCOL}{folder}.protocol"), name, None)
    if c is None: return "this release has no such endpoint class"
    if set(sent) - set(c.model_fields): return "no such field"
    try: r = c(model="m", **body, **sent)
    except Exception as x: return "refused: " + str(x).split("\n")[-1].strip()[:90]
    return r.to_chat_completion_request(M) if endpoint == "batch" else r


def same(name, got, want):
    if name == "top_k": got, want = max(got or 0, 0), max(want, 0)
    if name == "logit_bias": got, want = {str(k): v for k, v in (got or {}).items()}, {str(k): v for k, v in want.items()}
    return abs(got - want) < 1e-9 if isinstance(want, float) and isinstance(got, (int, float)) else got == want


def cases():
    """Every value left out; each one set alone, to another value and to the neutral one; all set at once; and the values that restrict tokens."""
    yield "all left out", {}
    for k in NEUTRAL: yield f"{k} set", {k: OTHER[k]}; yield f"{k} set to neutral", {k: NEUTRAL[k]}
    yield "all set", dict(OTHER)
    for k, v in MORE.items(): yield f"{k} set", {k: v}


def test(defaults, declared):
    wrong, asked, absent = [], 0, []
    for e in ENDPOINTS:
        for name, sent in cases():
            r = request(e, sent)
            if isinstance(r, str): absent.append((e, name, r)); continue
            p = r.to_sampling_params(16, defaults); asked += 1
            for k, v in {**NEUTRAL, **declared, **sent}.items():
                if not same(k, getattr(p, k, "no such value"), v): wrong.append((e, name, k, v, getattr(p, k, "no such value")))
        for k, v in dict(allowed_token_ids=[5, 6], length_penalty=1.7, temperature=0.55, ignore_eos=True).items():
            r = request(e, {"use_beam_search": True, "n": 3, k: v})
            if isinstance(r, str) or not hasattr(r, "to_beam_search_params"): absent.append((e, f"beam search, {k}", r if isinstance(r, str) else "no beam search")); continue
            p = r.to_beam_search_params(16, defaults); asked += 1
            for a, b in {"beam_width": 3, k: v}.items():
                if not same(a, getattr(p, a, "no such value"), b): wrong.append((e, "beam search", a, b, getattr(p, a, "no such value")))
    return wrong, asked, absent


def main(groups, group, model, *labels):
    flags = json.load(open(groups))[group]["flags"]; name = "--override-generation-config"; new = json.loads(flags[flags.index(name) + 1]) if name in flags else {}
    declared = {k: v for k, v in {**json.load(open(model + "/generation_config.json")), **new}.items() if k in NEUTRAL}          # the model's file, changed by the flag: known without vLLM
    print(f"vLLM {vllm.__version__}; loaded in {time.time() - T0:.1f} s; declared defaults {declared}")
    for label in labels or ["-"]:
        t = time.time()
        defaults = ModelConfig(model=model, override_generation_config=new).get_diff_sampling_param(); wrong, asked, absent = test(defaults, declared)
        print(f"group {group}, label {label}: {'WRONG' if wrong else 'nothing wrong'}, {asked} requests, {time.time() - t:.1f} s")
        by = {}
        for e, case, k, v, got in wrong: by.setdefault((e + (", beam search" if case == "beam search" else ""), k), []).append((case, v, got))
        for (e, k), x in by.items(): print(f"  {e}: {k} wrong in {len(x)} cases, for example with {x[0][0]}: declared {x[0][1]}, applied {x[0][2]}")
        if label == (labels or ["-"])[0]: print("  not there: " + "; ".join(sorted({f"{e} {c} ({why})" for e, c, why in absent})))


if __name__ == "__main__": main(*sys.argv[1:])
