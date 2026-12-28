# UNCLEAR: run check.py more often on both sides, or look at the lines under "Not called"

old: vllm unknown, 3 runs, seeds 8101, 8102, 8103; 3 say WRONG
new: vllm unknown, 3 runs, seeds 8101, 8102, 8103; 3 say WRONG

## Known, unchanged (wrong on both sides: with the limit; that it is the same fault: a hint)
- **logit_bias**: 3 of 3 new runs, 3 of 3 old runs. [rows] responses, sent temperature 0, logit_bias (3 entries): 23 of 303 judged tokens contradict the declared values
- **temperature**: 3 of 3 new runs, 3 of 3 old runs. [text] responses against chat, temperature written out: the odd one in 56 of 56 sets that differ, 56 asked
- **min_p, top_k, top_p**: 3 of 3 new runs, 3 of 3 old runs. [rows] responses, sent min_p 0.3: 89 of 918 tokens cannot come with the declared values

## No longer shown (wrong on the old side: with the limit; not on the new side: a hint, never a proof of a repair)
- **n**: 3 of 3 old runs, 0 of 3 new runs (chance of such a difference if both sides have the problem: at most 2%). [rows] chat, sent temperature 1.4, top_p 0.8, top_k 6, min_p 0.1, presence_penalty 1.5, frequency_penalty 1.0, logit_bias (3 entries), n 3: 79 of 1224 tokens cannot come with the declared values

## Not called (hints)
- new side: repetition_penalty: single runs of the other side show it too, but not enough for that side together. [rows] responses, sent repetition_penalty 1.5: 11 of 918 tokens cannot come with the declared values
- new side: frequency_penalty: single runs of the other side show it too, but not enough for that side together. [rows] responses, sent temperature 0, frequency_penalty 1.1: 34 of 297 judged tokens contradict the declared values, and all of them fit without any penalty
- new side: presence_penalty: single runs of the other side show it too, but not enough for that side together. [rows] responses, sent temperature 0, presence_penalty 0.8: 17 of 304 judged tokens contradict the declared values, and all of them fit without any penalty
- old side: logit_bias, at chat: 3 of 3 runs here, no run of the other side, which has a problem with logit_bias elsewhere
- old side: logit_bias, at completions: 3 of 3 runs here, no run of the other side, which has a problem with logit_bias elsewhere

## Neither side could judge
- batch: RuntimeError: the server answered 404:
- chat, bad_words: refused:
- chat, beam search with allowed_token_ids: beam search:
- chat, use_beam_search set by the request, which also sends every other value (greedy), alone (only requests with the same value...
- completions, bad_words: refused:
- completions, beam search with allowed_token_ids: beam search:
- completions, use_beam_search set by the request, which also sends every other value (greedy), alone (only requests with the sam...
- never tested here: streaming, stop strings, structured output, tools, whether the log-probabilities themselves are right
- 9 more, see the pages of the runs

## Could not be judged on one side
- old side only: responses: no log-probabilities returned
- old side only: text: boards: logit_bias does not decide greedy answers
- new side only: responses: allowed_token_ids, bad_words and min_tokens (the endpoint has no such fields)

Limit: a right server is called wrong on one side at most about 2 times in 1,000, however many runs that side has; a value that is right at one endpoint is called wrong there at most about once in 1,000. Which value is at fault, and every sentence that a side does not show something, is a hint without a limit.
