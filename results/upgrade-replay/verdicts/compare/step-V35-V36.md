# NOTHING NEW

old: vllm 0.35.0, 3 runs, seeds 8101, 8102, 8103; 3 say WRONG
new: vllm 0.36.0, 3 runs, seeds 8101, 8102, 8103; 0 say WRONG

## No longer shown (wrong on the old side: with the limit; not on the new side: a hint, never a proof of a repair)
- **min_p (also on in some of the wrong requests, not called: top_k, top_p) (defaults of the server that were on too: temperature)**: 3 of 3 old runs, 0 of 3 new runs (chance of such a difference if both sides have the problem: at most 2%). [rows] responses, sent min_p 0.3: other values explain the tokens 10^10.8 times better t...

## Neither side could judge
- never tested here: streaming, stop strings, structured output, tools, whether the log-probabilities themselves are right
- responses: allowed_token_ids, bad_words and min_tokens (the endpoint has no such fields)
- thinking_token_budget: refused:
- rows at responses: allowed_token_ids, bad_words, min_tokens, n, use_beam_search
- rows at batch: n, use_beam_search
- rows at completions: n

Limit: a right server is called wrong on one side at most about 2 times in 1,000, however many runs that side has; a value that is right at one endpoint is called wrong there at most about once in 1,000. Which value is at fault, and every sentence that a side does not show something, is a hint without a limit.
