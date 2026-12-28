#!/usr/bin/env python3
import importlib.util
import sys
from pathlib import Path

PENALTIES = "v1/worker/gpu/sample/penalties.py"
MIN_P = "v1/worker/gpu/sample/min_p.py"
STATES = "v1/worker/gpu/sample/states.py"
SAMPLER = "v1/worker/gpu/sample/sampler.py"
LOGIT_BIAS = "v1/worker/gpu/sample/logit_bias.py"
GUMBEL = "v1/worker/gpu/sample/gumbel.py"

PATCHES = {
    "G01": [
        (
            STATES,
            "        self.top_p.np[req_idx] = top_p\n"
            "        if top_k <= 0 or top_k > self.vocab_size:\n"
            "            top_k = self.vocab_size\n"
            "        self.top_k.np[req_idx] = top_k\n",
            "        self.top_p.np[req_idx] = top_p\n"
            "        if top_k > 0 and top_k <= self.vocab_size:\n"
            "            self.top_k.np[req_idx] = top_k\n"
            "        elif temperature == 0.0:\n"
            "            self.top_k.np[req_idx] = self.vocab_size\n",
        )
    ],
    "G02": [
        (
            PENALTIES,
            "def use_penalty(sampling_params: SamplingParams) -> bool:\n"
            "    return (\n"
            "        sampling_params.repetition_penalty != 1.0\n"
            "        or sampling_params.frequency_penalty != 0.0\n"
            "        or sampling_params.presence_penalty != 0.0\n"
            "    )\n",
            "def use_penalty(params: SamplingParams) -> bool:\n"
            "    return (\n"
            "        params.repetition_penalty != 1.0\n"
            "        or params.frequency_penalty != 0.0\n"
            "        or params.presence_penalty != 0.0\n"
            "    )\n",
        )
    ],
    "G03": [
        (
            MIN_P,
            "    threshold = max_val + tl.log(min_p)\n",
            "    threshold = max_val + min_p\n",
        )
    ],
    "G04": [
        (
            SAMPLER,
            "        self.logits_processors: list[LogitsProcessor] = [\n"
            "            logit_bias_state,\n"
            "            self.penalties_state,\n"
            "            bad_words_state,\n"
            "            *custom_logits_processors,\n"
            "        ]\n",
            "        self.logits_processors: list[LogitsProcessor] = [\n"
            "            self.penalties_state,\n"
            "            logit_bias_state,\n"
            "            bad_words_state,\n"
            "            *custom_logits_processors,\n"
            "        ]\n",
        )
    ],
    "G05": [
        (
            PENALTIES,
            "    logits -= freq_penalty * output_bin_counts\n",
            "    logits -= freq_penalty * output_bin_mask\n",
        )
    ],
    "G06": [
        (
            MIN_P,
            "    num_tokens, vocab_size = logits.shape\n"
            "    BLOCK_SIZE = 1024\n"
            "    _min_p_kernel[(num_tokens,)](\n"
            "        logits,\n"
            "        logits.stride(0),\n"
            "        expanded_idx_mapping,\n"
            "        min_p,\n"
            "        vocab_size,\n"
            "        BLOCK_SIZE=BLOCK_SIZE,\n"
            "    )\n",
            "    n_rows, vocab_size = logits.shape\n"
            "    BLOCK_SIZE = 1024\n"
            "    _min_p_kernel[(n_rows,)](\n"
            "        logits,\n"
            "        logits.stride(0),\n"
            "        expanded_idx_mapping,\n"
            "        min_p,\n"
            "        vocab_size,\n"
            "        BLOCK_SIZE=BLOCK_SIZE,\n"
            "    )\n",
        )
    ],
    "G07": [
        (
            LOGIT_BIAS,
            "    if num_stop_token_ids > 0 and pos + 1 < min_len:\n",
            "    if num_stop_token_ids > 0 and pos + 1 <= min_len:\n",
        )
    ],
    "G08": [
        (
            PENALTIES,
            "    idx_long = expanded_idx_mapping.long()\n"
            "    prompt_bin_mask.index_fill_(0, idx_long, 0)\n"
            "    output_bin_counts.index_fill_(0, idx_long, 0)\n"
            "    num_tokens = expanded_idx_mapping.shape[0]\n",
            "    idx_long = expanded_idx_mapping.long()\n"
            "    prompt_bin_mask.index_fill_(0, idx_long, 0)\n"
            "    num_tokens = expanded_idx_mapping.shape[0]\n",
        )
    ],
    "G09": [
        (
            LOGIT_BIAS,
            "            self.num_logit_bias.np[req_idx] = num_logit_bias\n"
            "            self.logit_bias_token_ids.stage_write(req_idx, 0, logit_bias.keys())\n"
            "            self.logit_bias.stage_write(req_idx, 0, logit_bias.values())\n"
            "            use_logit_bias = True\n"
            "        else:\n"
            "            self.num_logit_bias.np[req_idx] = 0\n",
            "            self.num_logit_bias.np[req_idx] = num_logit_bias\n"
            "            self.logit_bias_token_ids.stage_write(req_idx, 0, logit_bias.keys())\n"
            "            self.logit_bias.stage_write(req_idx, 0, logit_bias.values())\n"
            "        else:\n"
            "            self.num_logit_bias.np[req_idx] = 0\n",
        )
    ],
    "G10": [
        (
            GUMBEL,
            "    num_tokens, vocab_size = logits.shape\n"
            "    BLOCK_SIZE = 8192\n"
            "    num_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)\n"
            "    _temperature_kernel[(num_tokens, num_blocks)](\n",
            "    num_tokens, vocab_size = logits.shape\n"
            "    BLOCK_SIZE = 8192\n"
            "    n_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)\n"
            "    _temperature_kernel[(num_tokens, n_blocks)](\n",
        )
    ],
    "G11": [
        (
            STATES,
            "        do_top_p = np.any(top_p_np != 1.0)\n",
            "        do_top_p = np.all(top_p_np != 1.0)\n",
        )
    ],
    "G12": [
        (
            PENALTIES,
            "        scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)\n",
            "        scale = tl.where(prompt_bin_mask & output_bin_mask, rep_penalty, 1.0)\n",
        )
    ],
    "G13": [
        (
            SAMPLER,
            "        self.needs_logits_processing[req_idx] = needs_processing or may_mask\n",
            "        self.needs_logits_processing[req_idx] = may_mask\n",
        )
    ],
    "G14": [
        (
            PENALTIES,
            "    logits -= pres_penalty * output_bin_mask\n",
            "    logits -= pres_penalty * (output_bin_counts > 1)\n",
        )
    ],
    "G15": [
        (
            SAMPLER,
            "    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:\n"
            "        needs_processing = self.sampling_states.add_request(req_idx, sampling_params)\n"
            "        may_mask = self.sampling_states.masks_logits(req_idx)\n"
            "        may_mask |= self.thinking_budget_state.add_request(req_idx, sampling_params)\n"
            "        for processor in self.logits_processors:\n"
            "            may_mask |= processor.add_request(req_idx, sampling_params)\n"
            "        self.needs_logits_processing[req_idx] = needs_processing or may_mask\n"
            "        self.may_mask_logits[req_idx] = may_mask\n",
            "    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:\n"
            "        needs_processing = self.sampling_states.add_request(req_idx, sampling_params)\n"
            "        mask_flags = self.sampling_states.masks_logits(req_idx)\n"
            "        mask_flags |= self.thinking_budget_state.add_request(req_idx, sampling_params)\n"
            "        for processor in self.logits_processors:\n"
            "            mask_flags |= processor.add_request(req_idx, sampling_params)\n"
            "        self.needs_logits_processing[req_idx] = needs_processing or mask_flags\n"
            "        self.may_mask_logits[req_idx] = mask_flags\n",
        )
    ],
    "G16": [
        (
            STATES,
            "        if np.all(self.min_p.np[idx_mapping_np] == 0.0):\n",
            "        if np.any(self.min_p.np[idx_mapping_np] == 0.0):\n",
        )
    ],
}


def default_root() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("vllm package not found")
    return Path(next(iter(spec.submodule_search_locations)))


def apply_patches(root: Path, patches) -> None:
    for relpath, old, new in patches:
        path = root / relpath
        text = path.read_text()
        count = text.count(old)
        assert count == 1, f"{relpath}: expected 1 match, found {count}"
        path.write_text(text.replace(old, new, 1))


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: plant.py <ID> [root]")
    ident = sys.argv[1]
    if ident not in PATCHES:
        raise SystemExit(f"unknown ID: {ident}")
    root = Path(sys.argv[2]) if len(sys.argv) == 3 else default_root()
    apply_patches(root, PATCHES[ident])
    print(f"PLANTED {ident}")


if __name__ == "__main__":
    main()
