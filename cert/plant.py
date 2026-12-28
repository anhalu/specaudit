# SPDX-License-Identifier: Apache-2.0
"""Apply a sealed per-ID patch to an installed vllm tree.

Usage: python3 plant.py <ID> [root]
ID is F01..F14. root is the directory containing the `vllm` package; it
defaults to the directory of `import vllm`. Prints only `PLANTED <ID>`.
"""

import importlib.util
import sys
from pathlib import Path

P = "v1/worker/gpu/sample/penalties.py"
S = "v1/worker/gpu/sample/sampler.py"
B = "v1/worker/gpu/sample/logit_bias.py"
G = "v1/worker/gpu/sample/gumbel.py"
T = "v1/worker/gpu/sample/states.py"
I = "v1/worker/gpu/input_batch.py"

PATCHES = {
    "F01": [
        (
            S,
            "        ctx = LogitsContext(",
            "        logits_ctx = LogitsContext(",
        ),
        (
            S,
            "logits = processor.apply(logits, ctx)",
            "logits = processor.apply(logits, logits_ctx)",
        ),
        (
            S,
            "self.thinking_budget_state.apply(logits, ctx)",
            "self.thinking_budget_state.apply(logits, logits_ctx)",
        ),
    ],
    "F02": [
        (
            S,
            "            logit_bias_state,\n            self.penalties_state,",
            "            self.penalties_state,\n            logit_bias_state,",
        ),
    ],
    "F03": [
        (
            P,
            "self.presence_penalty.np[req_idx] = sampling_params.presence_penalty",
            "self.presence_penalty.np[req_idx] = sampling_params.frequency_penalty",
        ),
    ],
    "F04": [
        (
            P,
            "do_penalty = use_penalty(sampling_params)",
            "uses_penalty = use_penalty(sampling_params)",
        ),
        (P, "self.use_penalty[req_idx] = do_penalty", "self.use_penalty[req_idx] = uses_penalty"),
        (P, "if do_penalty:", "if uses_penalty:"),
        (P, "return do_penalty", "return uses_penalty"),
    ],
    "F05": [
        (G, "    logits = logits / temperature", "    logits = logits * temperature"),
    ],
    "F06": [
        (
            P,
            "sampling_params.repetition_penalty != 1.0\n        or sampling_params.frequency_penalty != 0.0",
            "sampling_params.frequency_penalty != 0.0",
        ),
    ],
    "F07": [
        (B, "        min_len = prompt_len + min_tokens", "        min_len = min_tokens"),
    ],
    "F08": [
        (
            G,
            "local_max_dtype = torch.float64 if use_fp64 else torch.float32",
            "combine_dtype = torch.float64 if use_fp64 else torch.float32",
        ),
        (G, "dtype=local_max_dtype)", "dtype=combine_dtype)"),
    ],
    "F09": [
        (
            P,
            "    logits -= freq_penalty * output_bin_counts",
            "    logits -= freq_penalty * output_bin_mask",
        ),
    ],
    "F10": [
        (
            I,
            "count = tl.load(token_ptr)\n            tl.store(token_ptr, count + 1)",
            "count = tl.load(token_ptr)\n            tl.store(token_ptr, count)",
        ),
    ],
    "F11": [
        (
            S,
            "        if not np.any(self.needs_logits_processing[idx_mapping_np]):",
            "        if not np.all(self.needs_logits_processing[idx_mapping_np]):\n"
            "            logits = torch.empty_like(logits, dtype=torch.float32).copy_(\n"
            "                logits\n"
            "            )",
        ),
    ],
    "F12": [
        (B, "        logits += bias", "        logits -= bias"),
    ],
    "F13": [
        (
            P,
            "    prompt_bin_mask.index_fill_(0, idx_long, 0)\n    output_bin_counts.index_fill_(0, idx_long, 0)",
            "    prompt_bin_mask.index_fill_(0, idx_long, 0)",
        ),
    ],
    "F14": [
        (
            T,
            "temperature = sampling_params.temperature",
            "temp = sampling_params.temperature",
        ),
        (T, "self.temperature.np[req_idx] = temperature", "self.temperature.np[req_idx] = temp"),
        (T, "return temperature != 0.0 and (", "return temp != 0.0 and ("),
        (T, "            temperature != 1.0", "            temp != 1.0"),
    ],
}


def default_root() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("cannot locate vllm")
    return Path(list(spec.submodule_search_locations)[0])


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in PATCHES:
        raise SystemExit("usage: python3 plant.py <ID> [root]")
    patch_id = sys.argv[1]
    if len(sys.argv) > 2:
        root = Path(sys.argv[2]).expanduser()
    else:
        root = default_root()
    pkg = root if (root / "v1").is_dir() else root / "vllm"
    for rel, old, new in PATCHES[patch_id]:
        path = pkg / rel
        text = path.read_text(encoding="utf-8")
        count = text.count(old)
        if count != 1:
            raise SystemExit(f"{patch_id}: {rel}: expected 1 match, found {count}")
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"PLANTED {patch_id}")


if __name__ == "__main__":
    main()
