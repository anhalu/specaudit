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
