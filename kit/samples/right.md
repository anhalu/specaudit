The page of a right server: vLLM's real request classes of an official build in front of a made-up network (a rehearsal without a GPU; seconds are not those of a real server).

NOTHING WRONG: vllm 0.36.0rc1.dev408+g28813522c, model fake; 181,102 tokens, 41 s

Nothing wrong: the answers fit the values that every judged request should get.

```
evidence  verdict                                         tokens              seconds asked
text      nothing wrong  269 comparisons, 0 wrong         99,222              27
rows      nothing wrong  107 groups of requests, 0 wrong  81,880              11
draws     nothing wrong  evidence 10^0.0, bar 10^4.0      20,469 of the rows  -
```

```
value                         asked       applied, completions  applied, chat     applied, batch   applied, responses
temperature                   0.4         0.32 to 0.428         -                 -                -
temperature, left out         0.9         0.837 to 1            0.837 to 1        0.837 to 1       0.837 to 1
top_p                         0.6         0.5958 to 0.612       -                 0.5958 to 0.612  0.5988 to 0.612
top_p, left out               0.85        fits                  fits              fits             fits
top_k                         4           -                     -                 -                4
top_k, left out               40          right                 right             right            right
min_p                         0.15        0.1395 to 0.153       -                 -                -
min_p, left out               0.04        0.036 to 0.0428       0.0388 to 0.0428  0.036 to 0.0428  0.036 to 0.0428
presence_penalty              1.2         right                 -                 right            -
presence_penalty, left out    0.6         right                 right             right            right
frequency_penalty             0.7         -                     right             -                -
frequency_penalty, left out   0.4         right                 right             right            right
repetition_penalty            1.3         right                 right             -                -
repetition_penalty, left out  1.15        right                 right             right            right
allowed_token_ids             89 entries  -                     right             right            -
bad_words                     4 entries   right                 -                 right            -
logit_bias                    3 entries   -                     right             right            -
min_tokens                    30          right                 right             -                -
use_beam_search                           right                 right             -                -
groups wrong / judged                     0 / 38                0 / 32            0 / 19           0 / 18
tokens that cannot come                   0                     0                 0                0
highest evidence against      bar 10^5.1  10^0.0                10^0.0            10^0.0           10^-0.1
tokens                                    30,489                22,632            14,683           14,076
seconds with requests                     7                     6                 7                6
```

This run could not judge:
- thinking_token_budget: refused: {"error": "no reasoning parser"}
- responses: allowed_token_ids, bad_words and min_tokens (the endpoint has no such fields)
- top_k 40 of the server: judged only by how often tokens outside the row come, because a row shows 20 scores: a top_k close to it would look the same
- no row where the value matters: bad_words at completions
- never tested here: streaming, stop strings, structured output, tools, whether the log-probabilities themselves are right

Asked: what was sent, or the server's default when the value was left out. Applied: the values that the tokens still allow, among those tried; "right" or "fits": judged, without a range. A right server gets WRONG at most about twice in 1,000 runs. Defaults of the server taken as {"temperature": 0.9, "top_p": 0.85, "top_k": 40, "min_p": 0.04, "presence_penalty": 0.6, "frequency_penalty": 0.4, "repetition_penalty": 1.15}; if it was started with others, give them with --defaults.
