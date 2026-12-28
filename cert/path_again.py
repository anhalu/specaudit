#!/usr/bin/env python3
"""Judges the saved answers of kit/pathcheck.py again, without a server: the answers, the plan and the picks of a run folder, with the pathcheck.py of --kit. The prompts are built again from the request numbers and the tokenizer.
usage: path_again.py --kit <folder with pathcheck.py> --tokenizer <folder> --out <file.json> <run folder>...
Repeats use the saved answers of rounds 2 and 3; a group that would now be asked again but was not then is reported as open. Beam search groups are not judged again."""
import argparse, gzip, json, math, multiprocessing, os, re, sys
from concurrent.futures import ProcessPoolExecutor
a = argparse.ArgumentParser(); a.add_argument("--kit", required=True); a.add_argument("--tokenizer", required=True); a.add_argument("--out", required=True); a.add_argument("--processes", type=int, default=4); a.add_argument("--model", help="folder with config.json and generation_config.json, for another model than Qwen3; 'none': the check did not know the end tokens"); a.add_argument("--encoding", help="the file with encode_messages, for a model without a chat template"); a.add_argument("folders", nargs="+"); a = a.parse_args(); sys.path.insert(0, a.kit)
import pathcheck as pc
END = dict(ends=(151645, 151643), all_ends=True, think=(151667, 151668), vocabulary=151936)         # Qwen3
ENCODE = None


def other_model(tok):
    """The end tokens, the thinking marks and the vocabulary of --model, as prepare() of the kit finds them."""
    read = lambda n: json.load(open(os.path.join(a.model, n))) if os.path.exists(os.path.join(a.model, n)) else {}
    conf = read("config.json"); conf = {**conf, **(conf.get("text_config") or {}), **read("generation_config.json")}; ends = conf.get("eos_token_id"); marks = [tok(x, add_special_tokens=False)["input_ids"] for x in ("<think>", "</think>")]
    END.clear(); END.update(ends=() if ends is None else tuple(ends if isinstance(ends, list) else [ends]), all_ends=ends is not None, vocabulary=conf.get("vocab_size") or len(tok))
    if [len(x) for x in marks] == [1, 1]: END["think"] = (marks[0][0], marks[1][0])


class Saved:
    """Stands for the server: gives the saved answers of the next round."""
    room = 10 ** 6; turn = 0; extra = ()

    def __init__(self, tok, answers): self.tok = tok; self.answers = answers; self.round = {}

    def names(self, ids): return {t: self.tok.decode([t]) for t in ids}

    def rounds(self, near, cells, beside):
        for c in cells:
            k = self.round[c["group"]] = self.round.get(c["group"], 1) + 1; x = self.answers.get((c["group"], k))
            if x: c["answers"] = [dict(a, prompt=list(a["prompt"])) for a in x]
            else: c["refused"] = "no saved answers for this round"


def LOAD(f):
    """The saved answers; an endpoint that gave fewer than 20 log-probabilities is marked so, as the live check does."""
    X = json.load(gzip.open(f, "rt")); few = {}
    for x in X:
        for s in x["steps"]: few[x["group"]] = min(few.get(x["group"], 99), len(s[2]))
    return [dict(x, shown=few[x["group"]]) if 0 < few.get(x["group"], 99) < 20 else x for x in X]


def again(d, tok, prompts, run):
    if os.path.exists(f"{d}/check.json"): r = json.load(open(f"{d}/check.json")); picks = r["picks"]              # a folder of the final program
    else: r, picks = (json.load(open(f"{d}/{f}.json")) for f in ("result", "picks"))
    D = r["defaults"]; ids = {}; answers = {}
    info = {g["group"]: g for g in r["groups"]}

    def prompt(i, short, think):
        quick = getattr(pc, "QUICK", ("Answer with the single word yes.",)); i = i % len(quick) if short else i      # version 1.4 asks several short questions, the versions before it one
        key = (i, short, think); text = quick[i] if short else "Write a very strange short story around this, with unusual words: " + prompts[i % len(prompts)]
        if key not in ids and ENCODE: ids[key] = list(tok(ENCODE([dict(role="user", content=text)], thinking_mode="thinking" if think else "chat"), add_special_tokens=False)["input_ids"])
        if key not in ids: x = tok.apply_chat_template([dict(role="user", content=text)], add_generation_prompt=True, enable_thinking=think); ids[key] = list(x["input_ids"] if hasattr(x, "keys") else x)
        return ids[key]
    for x in LOAD(f"{d}/answers.json.gz"):
        g = info[x["group"]]
        if g["value"] == "use_beam_search": continue
        n, _, j = x["id"][5:].partition(".")[0].partition("_"); answers.setdefault((x["group"], x["round"]), []).append(dict({"shown": x["shown"]} if "shown" in x else {}, id=x["id"], steps=x["steps"], finish=x["finish"], whole=True, cut=g["endpoint"] != "completions", prompt=prompt(int(n) * 7 + int(j or 0), g["value"] == "min_tokens", g["value"] == "thinking_token_budget")))
    ask = Saved(tok, answers); beside = [dict(f, group=f"n{i}") for i, f in enumerate(pc.neighbours(picks, D, END)) if any(g.startswith(f"n{i}-") for g in info)]; others = [f["p"] for f in beside]
    groups = [dict({k: g.get(k) for k in ("endpoint", "who", "value", "near", "mode", "sent", "group", "n")}, length=0, p=pc.holds(g["sent"], D, picks, END), answers=[dict(a, prompt=list(a["prompt"])) for a in answers[g["group"], 1]]) for g in r["groups"] if g["value"] != "use_beam_search" and g["state"] != "not tested"]
    count = sum(g["value"] != "use_beam_search" for g in r["groups"]); size = r["scale"]
    for c in groups:
        pc.judge(c, D, others, ask, size, run); c["state"], c["seen"], c["what"], c["example"] = ("not tested", c["not"], "", None) if c["not"] else pc.verdict(c, count); c["rounds"] = [(c["state"], c["seen"], c["what"])]; c["first"] = c.get("parts") or [c.get("evidence")]
    todo = groups + [dict(group=g["group"], state="", value="use_beam_search", rounds=[]) for g in r["groups"] if g["value"] == "use_beam_search"]; pc.repeat(ask, todo, beside, D, picks, END, others, size, run); out = []
    for c in groups:
        o = info[c["group"]]; lone = [x for x in c["rounds"] if "no saved answers" in x[1]]
        out.append(dict(group=c["group"], text=o["text"], mode=c["mode"], old=o["state"], old_evidence=o.get("evidence"), old_rounds=o.get("rounds"), new="open" if lone and c["state"] == "right" else c["state"], evidence=c.get("evidence"), parts=c.get("parts"), first=c["first"], seen=c["seen"], what=c["what"], rounds=c["rounds"], lonely=any("all in one answer" in x[1] for x in c["rounds"]), example=c["example"], used=c["R"]["used"] if "R" in c else 0, bad=len(c["R"]["bad"]) if "R" in c else 0))
    return dict(folder=d, draws=pc.judge_draws(groups) if hasattr(pc, "judge_draws") else None, version=r["version"], bar=pc.bar(len(todo)), groups=out, beams=[dict(group=g["group"], text=g["text"], old=g["state"], seen=g["seen"]) for g in r["groups"] if g["value"] == "use_beam_search"])


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer); prompts = [l.strip() for l in open(os.path.join(a.kit, "prompts.txt"), encoding="utf-8") if l.strip()]; O = []
    if a.model: other_model(tok); print(END)
    if a.encoding:
        import importlib.util
        global ENCODE; spec = importlib.util.spec_from_file_location("chat_encoding", a.encoding); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); ENCODE = m.encode_messages
    with ProcessPoolExecutor(a.processes, mp_context=multiprocessing.get_context("fork")) as pool:
        for d in a.folders:
            m = re.search(r"/seed-?(\d+)$", d.rstrip("/")); k = (int(m[1]) - 1) * 37 % len(prompts) if m else 0      # --seed of check.py turns the list of prompts
            x = again(d.rstrip("/"), tok, prompts[k:] + prompts[:k], pool.map); O.append(x); json.dump(O, open(a.out, "w")); G = x["groups"]; far = [abs(g["evidence"] - g["old_evidence"]) for g in G if g["evidence"] is not None and g["old_evidence"] is not None]
            print(f"{x['folder'].split('-sa-')[-1]} {x['version']}: old wrong {sum(g['old'] == 'wrong' for g in G)}, now wrong {sum(g['new'] == 'wrong' for g in G)}, open {sum(g['new'] == 'open' for g in G)}, of {len(G)} groups; bar 10^{x['bar']:.2f}; evidence differs from the saved one by at most {max(far):.1f}" + (f"; draws: {x['draws']['state']}, 10^{x['draws']['evidence']} from {x['draws']['tokens']:,} tokens{', ' + x['draws']['what'] if x['draws']['what'] else ''}" if x["draws"] else ""), flush=True)
            for g in G:
                if g["new"] in ("wrong", "open") or g["old"] == "wrong" or g["lonely"]: print(f"   {g['group']} old {g['old']} now {g['new']}: {g['text']} | {g['seen']} | {g['what']} | parts {[round(p, 1) for p in g['parts'] or []]}" + f" | ONE ANSWER; rounds {[x[0] for x in g['rounds']]}" * g["lonely"])


if __name__ == "__main__": main()
