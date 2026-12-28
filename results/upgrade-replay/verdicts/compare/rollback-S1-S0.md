# NOTHING NEW

old: sglang 1.0.1, 3 runs, seeds 1, 1, 1; 0 say WRONG
new: sglang 1.0.0, 3 runs, seeds 1, 1, 1; 0 say WRONG

## Mind
- old side: runs with the same seed ask the same requests; they count as less than separate runs
- new side: runs with the same seed ask the same requests; they count as less than separate runs

## Neither side could judge
- never tested here: streaming, stop strings, structured output, tools, whether the log-probabilities themselves are right
- rows and draws: SGLang returns its log-probabilities after the temperature and the penalties here; save answers of /generate an...
- text: only values left out against written out, at the chat endpoint of SGLang; it lacks allowed_token_ids, bad_words and batch...

Limit: a right server is called wrong on one side at most about 2 times in 1,000, however many runs that side has; a value that is right at one endpoint is called wrong there at most about once in 1,000. Which value is at fault, and every sentence that a side does not show something, is a hint without a limit.
