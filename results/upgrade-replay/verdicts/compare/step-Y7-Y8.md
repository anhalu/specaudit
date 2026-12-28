# NOTHING NEW

old: vllm unknown, 3 runs, seeds 8101, 8102, 8103; 3 say WRONG
new: vllm unknown, 3 runs, seeds 8101, 8102, 8103; 3 say WRONG

## Known, unchanged (wrong on both sides: with the limit; that it is the same fault: a hint)
- **repetition_penalty**: 3 of 3 new runs, 3 of 3 old runs. [rows] responses, sent repetition_penalty 1.5: 17 of 918 tokens cannot come with the declared values
- **frequency_penalty**: 3 of 3 new runs, 3 of 3 old runs. [rows] responses, sent temperature 0, frequency_penalty 1.1: 27 of 296 judged tokens contradict the declared values, and all of them fit without any penalty
- **presence_penalty**: 3 of 3 new runs, 3 of 3 old runs. [rows] responses, sent temperature 0, presence_penalty 0.8: 15 of 304 judged tokens contradict the declared values, and all of them fit without any penalty
- **logit_bias**: 3 of 3 new runs, 3 of 3 old runs. [rows] responses, sent temperature 0, logit_bias (3 entries): 25 of 299 judged tokens contradict the declared values
- **temperature**: 3 of 3 new runs, 3 of 3 old runs. [text] responses against chat, temperature written out: the odd one in 56 of 56 sets that differ, 56 asked
- **min_p, top_k, top_p**: 3 of 3 new runs, 3 of 3 old runs. [rows] responses, sent min_p 0.3: 80 of 918 tokens cannot come with the declared values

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
- old side only: text: other forms of the same values, ordinary text: refused

Limit: a right server is called wrong on one side at most about 2 times in 1,000, however many runs that side has; a value that is right at one endpoint is called wrong there at most about once in 1,000. Which value is at fault, and every sentence that a side does not show something, is a hint without a limit.
