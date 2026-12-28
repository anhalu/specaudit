# The same requests at the later Dynamo builds

Beside `dynamo-1213.md`: the same 1,218 requests, sent to the builds of 14, 16, 17, 19, 20, 21, 22 and 23 December, whose checks make the same 13 accusations. Counted with the settling agent's script `dynamo-1213-settle.py`, unchanged. No new settling: the outcome of 13 December is not extended here by a second agent, only the numbers are put beside it.

| Question | 13 December (settled) | The 8 later builds |
|---|---|---|
| temperature at Responses: chance of the answers if it were ignored, highest of the four sets | 1e-22 or less: applied, accusation false | 1e-22 or less in each build |
| top_p at Responses: the same | 1e-36 or less: applied, accusation false | 1e-36 or less in each build |
| min_p at chat: tokens other than the top one in 200 answers; about 133 seen in each control | 0, chance 1.9e-74: accusation true | 0 in each build, chance 1.9e-74 |
| min_p at completions: " white" in 200 answers; 11 in the control | 0; true with the further requests | 0 in each build; chance 7.1e-5, by itself above the limit of 1e-6 |

Notes. In five builds a set at temperature 1.8 has 1 or 2 steps outside the 20 tokens listed or allowed (16, 17, 19, 20, 23 December); the fit of those sets lies within the middle 99%. The fit of top_p 0.6 lies above it on 14 and 16 December (1.000 and 0.998; 13 December 0.9945): the answers are a little more often the likeliest ones than simulated. That does not speak for a value that is ignored, which would make them less so.
