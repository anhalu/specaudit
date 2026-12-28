# NOTHING NEW

old: vllm 0.35.0, 3 runs, seeds 8101, 8102, 8103; 3 say WRONG
new: vllm 0.34.0, 3 runs, seeds 8101, 8102, 8103; 0 say WRONG

## No longer shown (wrong on the old side: with the limit; not on the new side: a hint, never a proof of a repair)
- **n**: 3 of 3 old runs, 0 of 3 new runs (chance of such a difference if both sides have the problem: at most 2%). [rows] chat, sent temperature 1.4, top_p 0.8, top_k 6, min_p 0.1, presence_penalty 1.5, frequency_penalty 1.0, logit_bias (3 entries), n 3: the tokens do not come as often as their chances say, over all answers (g...
- **min_p (also on in some of the wrong requests, not called: top_k, top_p) (defaults of the server that were on too: temperature)**: 3 of 3 old runs, 0 of 3 new runs (chance of such a difference if both sides have the problem: at most 2%). [rows] completions, sent min_p 0.3: other values explain the tokens 10^5.5 times better ...

## Neither side could judge
- chat, beam search with allowed_token_ids: beam search:
- completions, beam search with allowed_token_ids: beam search:
- never tested here: streaming, stop strings, structured output, tools, whether the log-probabilities themselves are right
- responses: allowed_token_ids, bad_words and min_tokens (the endpoint has no such fields)
- text: chat, allowed_token_ids, beam: 400
- text: completions, allowed_token_ids, beam: 400
- thinking_token_budget: refused:
- rows at responses: allowed_token_ids, bad_words, min_tokens, n, use_beam_search
- 2 more, see the pages of the runs

## Could not be judged on one side
- new side only: batch, logit_bias: refused:
- new side only: batch, min_p: refused:
- new side only: chat, logit_bias: refused:
- new side only: chat, min_p: refused:
- new side only: completions, logit_bias: refused:
- 6 more

Limit: a right server is called wrong on one side at most about 2 times in 1,000, however many runs that side has; a value that is right at one endpoint is called wrong there at most about once in 1,000. Which value is at fault, and every sentence that a side does not show something, is a hint without a limit.
