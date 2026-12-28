# The 24 builds of the second blind test: 16 defects and 8 clean copies

Each label is a small change to the public release vLLM 0.36.0. **The defects are put back on purpose, for tests. Do not serve with them.** They do not describe the unchanged release.

    python3 apply.py --list
    python3 apply.py UR FOLDER_WITH_A_FRESH_COPY_OF_THE_PACKAGE

- `diffs/LABEL.diff`: the change, to read, or to apply with `patch -p1`. For UR, `topk_topp_rows.py` must be copied as well; `apply.py` does this.
- `edits.json`: the same changes, as `apply.py` uses them.
- `topk_topp_rows.py`: the older kernel for top-k and top-p, used by UR only.

**One difference to the test.** There, every label also rewrote the same 16 files, filled up to equal sizes with a comment of random letters, so that sizes told nothing. This filling is left out here; the code is the same.

| Label | Server | Repair upstream | What the change does | Files |
|---|---|---|---|---|
| AT | plain | clean copy | one comment added | sampler.py |
| DD | plain | vLLM #46243 | min_tokens lets the end token go one token late | logit_bias.py |
| DV | plain | clean copy | one comment added | gumbel.py |
| FM | plain | vLLM #47597 | batch chat sends T .7, top_p 1, min_p 0, repetition 1 instead of the server defaults | protocol.py |
| JH | drafter | clean copy | one comment added | speculator.py |
| MK | plain | vLLM #60307 | batch chat sends penalties 0 instead of the server defaults | protocol.py |
| NL | drafter | vLLM #54282 | draft and target use the same noise | gumbel.py |
| OK | drafter | vLLM #52311 | two-token bad_words read the drafts one place off | bad_words.py |
| OR | plain | clean copy | one comment added | penalties.py |
| OV | drafter | SGLang #12561, ported | the check of the drafts reads uninitialised memory in place of the draft scores (one uninitialised row for each draft place, shared by all requests) | rejection_sampler.py |
| QF | drafter | clean copy | one comment added | rejection_sampler.py |
| RQ | plain | vLLM #49227 | extra stop tokens allowed in the middle of a grammar | backend_xgrammar.py |
| TI | plain | clean copy | one comment added | protocol.py |
| TN | drafter | vLLM #31982 | with a drafter min_p, logit_bias and min_tokens are silently not applied at the check of the drafts (behaviour put back into new code; the repair refused them) | logit_bias.py, rejection_sampler.py, sampler.py |
| TV | drafter | vLLM #46665 | residual computed with log(1 - x) | rejection_sampler_utils.py |
| TZ | plain | vLLM #49033 | scores rounded to 16 bits after each step of the sampler | sampler.py |
| UR | plain | vLLM #66792 | old kernel for top-k and top-p of the parent version: the least likely token that must stay is dropped (its warm-up limit is removed, so that it loads) | topk_topp_sampler.py |
| VS | drafter | SGLang #51788, ported | the penalties count only the first token of a round of drafts | input_batch.py |
| VX | drafter | clean copy | one comment added | logit_bias.py |
| WH | plain | vLLM #47630 | beam search drops allowed_token_ids | protocol.py |
| WQ | plain | clean copy | one comment added | min_p.py |
| XE | plain | vLLM #37798 | 32-bit noise, uniform cut at 1e-7: tail tokens cannot be drawn | gumbel.py |
| XV | plain | vLLM #50769 | presence and frequency penalty of the served generation config are dropped (dropped after the start message is printed) | model.py |
| YC | plain | vLLM #45996 | noise of 32 bits near 1: capped in the winning tail | gumbel.py |

**How the servers were started.** Plain: Qwen3-0.6B. Drafter: Qwen3-1.7B with Qwen3-0.6B, 3 draft tokens, `draft_sample_method` probabilistic, and `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`. Both with the served defaults temperature 0.9, top_p 0.85, top_k 40, min_p 0.04, presence penalty 0.6, frequency penalty 0.4, repetition penalty 1.15.

## Licences

- The changed lines and `topk_topp_rows.py` come from vLLM, or change it: Apache-2.0, "Copyright contributors to the vLLM project". The text of the licence is in `LICENSE-vLLM`. We changed the files, as described above.
- OV and VS rebuild in vLLM two defects that SGLang had repaired (#12561, #51788). SGLang is under Apache-2.0 as well. The code of these two changes was written for vLLM; no file of SGLang is included.
