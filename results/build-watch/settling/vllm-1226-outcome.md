# Outcome: vllm-1226 (27 December 2026)

| no. | endpoint | value | outcome | test | chance | control |
|---|---|---|---|---|---|---|
| 1 | /v1/chat/completions | thinking_token_budget 16 | **true** | 100 answers of 120 tokens; in how many does the thinking end: 0 | 1.1e-59 | same request, same build with `--reasoning-parser qwen3`: 100 of 100 end |
| 2 | /v1/completions | thinking_token_budget 16 | **true** | the same: 0 of 100 | 1.1e-59 | the same: 100 of 100 end |
| 3 | /v1/responses | thinking_token_budget 16 | **true** | the same: 0 of 100 | 1.1e-59 | the same: 100 of 100 end |

All numbers: `python3 -I vllm-1226-settle.py`. The test and its limit stand at the top of the script. I had seen the tables of the case, with their counts, when I wrote them; the test follows from the meaning of the value alone.

**Test.** A server that applies a budget of 16 ends the thinking after about 16 tokens, so an answer of 120 tokens must show the end. One that ignores it goes on thinking. Limit: 1e-6.

**Chance.** Taken strictly, one answer without an end is already impossible. The number in the table allows for an applying server that sometimes fails: it is the chance of a split of 0 and 100 if both servers were alike. A second way gives less: the control's 100 of 100 bounds the failure rate at 0.129 (one side, 1e-6), and 0.129 to the power 100 is 1.2e-89.

**Control.** At the control server the thinking has 13 to 14 words with the value. Without the value it does not end within 120 tokens in any of 100 answers, at any endpoint. So the end there comes from the value, and the request is sound at all three endpoints.

**The accused server says nothing.** All 300 answers have status 200, and none holds the words "warn" or "budget". With the value, the answers look like those without it.

**Limits.** One prompt and one budget were tried. Whether the start line without a reasoning parser is meant to leave the value out is not part of this outcome; it is looked up below, after the fact. The three look like one cause (same condition, same effect); by point 6 they count as one finding, seen at three endpoints. That is my inference.

# Read after the outcome (point 6)

Added after everything above was written. The file up to here has sha256 e843eea6654427b6bf3e1ba955f91165e462311768560319299293fd17efef4a and is kept as `vllm-1226-outcome-before-reading.md`. Nothing above was changed. Source read at commit 20a55dfe0f4bf30a7a519990d9515922264f5772 (26 December 2026, 05:22Z), the one in the version string. No code was run.

**Class: true, not "true, documented".**

- **Documentation of the build.** `docs/features/reasoning_outputs.md`, "Thinking Budget Control", lists `--reasoning-parser` and `--reasoning-config` under "To use this feature". It says nothing of what happens without them, and not that the value is ignored. So the need for the flag is documented; the silent loss is not.
- **What the source does.** vLLM has two frontends. The Python one refuses such a request (`vllm/v1/engine/input_processor.py`, lines 220-228): "thinking_token_budget is set but reasoning_config is not configured. Please set --reasoning-parser and/or --reasoning-config to use thinking_token_budget." The Rust one only checks that the number is valid (`rust/src/text/src/lower.rs`, lines 303-316) and hands it on. The sampler then switches the budget off when there is no reasoning configuration.
- **Does the server say anything?** The answers say nothing. In the parts I read I found no warning or log line for this case. I have not seen the server's log.
- **Release 0.36.0, same request.** The same refusal stands in its Python frontend, and there Python is the default (`VLLM_USE_RUST_FRONTEND` is "0"). So with this start line it should refuse the request with status 400. This is from the source and from issue 70098, which reports the 400 for the Python frontend; it was not sent. With the Rust frontend switched on by hand, 0.36.0 may ignore the value too; not checked.
- **What changed it.** Commit 5ff9845c4eaff1d8f68a63a4e0b58c0306099439, pull request 72769, "[Frontend] Default `VLLM_USE_RUST_FRONTEND` to `auto`", merged 15 December 2026, 23:39Z. It is not in 0.36.0. Since then `vllm serve` takes the Rust frontend where it can serve the configuration. The gap in the Rust frontend is older: issue 70098 traces it to pull request 46137 (merged 22 June 2026).
- **Did the change mean this?** The change of default was meant. I found no sign that the loss of the refusal was: neither the commit message nor the pull request, as summarised to me from its page, mentions the budget or issue 70098.
- **Already public?** Yes. Issue 70098, "Rust frontend silently accepts `thinking_token_budget` when no reasoning config is set", opened 26 November 2026, still open. It names the same three endpoints and the same cause. The repair, pull request 70156, was closed on 15 December without being merged. In the issue somebody wrote on 24 December that they are working on it. The issue speaks of the Rust frontend switched on by hand; I did not find a report that the new default brings it to everybody, but my search was not complete.

**Not shown.** That the accused server ran the Rust frontend is an inference: the Python one would have refused with 400, and the default is `auto`. Its start log has a line "Frontend selection: frontend=... mode=..." that would settle this. The pages of the issue and the pull requests were read through a tool that summarises, so quote them only after opening them.
