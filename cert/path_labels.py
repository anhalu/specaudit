"""python3 path_labels.py <vllm package directory>: patches the unpacked vLLM (commit 28813522c) once.
The active label is read from /tmp/fault_label at run time; file missing or empty = original code. Labels, flags and environment of each start: path_groups.json."""
import os, sys, py_compile

MODULE = r'''# SPDX-License-Identifier: Apache-2.0
import os


def label():
    try:
        with open("/tmp/fault_label") as f:
            return f.read(16).strip()
    except OSError:
        return ""


_A = ("presence_penalty", "frequency_penalty")
_B = {
    "U": {"temperature": 0.7, "top_p": 1.0, "min_p": 0.0, "repetition_penalty": 1.0},
    "V": {"presence_penalty": 0.0, "frequency_penalty": 0.0},
}


class View(dict):
    def get(self, key, default=None):
        now = label()
        if now == "M" and key in _A:
            return default
        if now == "K":
            return self[key] if key in self else default
        return super().get(key, default)


def fields(data, request):
    now = label()
    if now in _B:
        for key, value in _B[now].items():
            if key not in request.model_fields_set:
                data[key] = value
    elif now == "K":
        data = {key: data[key] for key in sorted(data)}
    return data


def ids(values):
    now = label()
    if now == "W":
        return None
    if now == "K" and values is not None:
        return list(values)
    return values


def rows(buffer, start):
    now = label()
    if now in ("N", "X"):
        buffer[start:].fill_(-1 if now == "N" else 0)


def arguments(data):
    now = label()
    if now in ("Q", "Z") and isinstance(data.get("override_generation_config"), dict):
        old = data["override_generation_config"]
        keep = [key for key in sorted(old) if now == "Z" or key not in _A]
        data = {**data, "override_generation_config": {key: old[key] for key in keep}}
    return data
'''

USE = "import vllm.path_state as path_state\n"
ENVS = ("import vllm.envs as envs\n", "import vllm.envs as envs\n" + USE)
IDS = ("            allowed_token_ids=self.allowed_token_ids,\n            max_tokens=max_tokens,\n            ignore_eos=self.ignore_eos,\n",
       "            allowed_token_ids=path_state.ids(self.allowed_token_ids),\n            max_tokens=max_tokens,\n            ignore_eos=self.ignore_eos,\n")
EDITS = {
    "config/model.py": [ENVS,
        ("        return diff_sampling_param\n", "        return path_state.View(diff_sampling_param)\n")],
    "entrypoints/openai/completion/protocol.py": [ENVS, IDS],
    "entrypoints/openai/chat_completion/protocol.py": [ENVS, IDS,
        ('        data = self.model_dump(exclude={"messages"}, exclude_none=True)\n',
         '        data = self.model_dump(exclude={"messages"}, exclude_none=True)\n        data = path_state.fields(data, self)\n')],
    "v1/utils.py": [ENVS,
        ("        args_json = json.dumps(args_dict, sort_keys=True)\n",
         "        args_json = json.dumps(path_state.arguments(args_dict), sort_keys=True)\n")],
    "v1/worker/gpu/spec_decode/dflash/speculator.py": [
        ("from vllm.config import VllmConfig, get_layers_from_vllm_config, replace\n",
         USE + "from vllm.config import VllmConfig, get_layers_from_vllm_config, replace\n"),
        ("        if num_speculative_tokens == 0:\n            # No drafts are needed:",
         "        path_state.rows(\n            self.sample_idx_mapping, num_reqs * self.num_speculative_steps\n        )\n\n        if num_speculative_tokens == 0:\n            # No drafts are needed:")],
}


def main(root):
    d = os.path.join(root, "vllm") if os.path.isdir(os.path.join(root, "vllm", "v1")) else root
    if os.path.exists(os.path.join(d, "path_state.py")):
        sys.exit("already patched")
    out = {"path_state.py": MODULE}
    for name, edits in EDITS.items():
        s = open(os.path.join(d, name)).read()
        for old, new in edits:
            if s.count(old) != 1:
                sys.exit(f"{name}: edit does not apply exactly once ({s.count(old)}): {old.splitlines()[0]}")
            s = s.replace(old, new)
        out[name] = s
    for name, text in out.items():
        compile(text, name, "exec")
    for name, text in out.items():
        f = os.path.join(d, name)
        with open(f + ".tmp", "w") as g:
            g.write(text)
        os.replace(f + ".tmp", f)
        py_compile.compile(f, doraise=True)
    rs = os.path.join(d, "vllm-rs")
    if os.path.exists(rs):
        os.chmod(rs, 0o755)
    print("patched", d, len(out), "files")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 path_labels.py <vllm package directory>")
    main(sys.argv[1])
