# NOTHING NEW

old: vllm 0.34.0, 3 runs, seeds 8101, 8102, 8103; 0 say WRONG
new: vllm 0.33.0, 3 runs, seeds 8101, 8102, 8103; 0 say WRONG

## Neither side could judge
- batch, logit_bias: refused:
- batch, min_p: refused:
- chat, beam search with allowed_token_ids: beam search:
- chat, logit_bias: refused:
- chat, min_p: refused:
- completions, beam search with allowed_token_ids: beam search:
- completions, logit_bias: refused:
- completions, min_p: refused:
- 13 more, see the pages of the runs

Limit: a right server is called wrong on one side at most about 2 times in 1,000, however many runs that side has; a value that is right at one endpoint is called wrong there at most about once in 1,000. Which value is at fault, and every sentence that a side does not show something, is a hint without a limit.
