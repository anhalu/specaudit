The page of a server with a known defect: vLLM 0.35.0 loses the last token that min_p and top_p allow. Its real request classes in front of a made-up network (a rehearsal without a GPU; seconds are not those of a real server).

WRONG: vllm 0.35.0, model fake; 187,538 tokens, 47 s

WRONG: 4 of 107 groups of requests did not get the values they should, at batch, chat, responses, with min_p, top_p, when the request leaves out some values; no value that was tried explains their tokens. 3 of 4 were wrong again when repeated.
- min_p [both]: 3 groups at batch, responses, chat: no value that was tried explains it (the tokens do not come as often as their chances say, ...; 17 comparisons of the text, the clearest: the same tokens kept by min_p, board: all together: the oth...
- top_p [both]: 1 group at chat: no value that was tried explains it (the tokens do not come as often as their chances say (goodness of fit), 1...; 15 comparisons of the text, the clearest: the same tokens kept by min_p, board: top_p of what min_p l...
- top_k [text]: 6 comparisons of the text, the clearest: the same tokens kept by top_k, board: all together: the other way of writing is the odd one in 462 of 489 sets that differ, 3520 asked
- the values together [text]: 6 comparisons of the text, the clearest: chances, board all three: as written: token 2: 0 of 320, the law says 21.5% to 65.4%
- 1 group suspicious at first, but not when asked again: not counted, see check.json

```
evidence  verdict                                         tokens              seconds asked
text      WRONG          269 comparisons, 26 wrong        99,222              31
rows      WRONG          107 groups of requests, 4 wrong  88,316              11
draws     nothing wrong  evidence 10^0.4, bar 10^4.0      20,317 of the rows  -
```

```
value                         asked       applied, completions  applied, chat    applied, batch   applied, responses
temperature                   0.4         0.32 to 0.5           -                -                -
temperature, left out         0.9         0.837 to 1            0.837 to 1       0.837 to 1       0.72 to 1
top_p                         0.6         0.5982 to 0.612       -                0.5991 to 0.612  0.6 to 0.618
top_p, another value          0.4         -                     WRONG            -                -
top_p, left out               0.85        fits                  fits             fits             fits
top_k                         4           -                     -                -                4
top_k, left out               40          right                 right            right            right
min_p                         0.15        0.1395 to 0.153       -                -                -
min_p, another value          0.3         -                     WRONG            WRONG            WRONG
min_p, left out               0.04        0.036 to 0.0428       0.036 to 0.0428  0.036 to 0.0428  0.036 to 0.0428
presence_penalty              1.2         right                 -                right            -
presence_penalty, left out    0.6         right                 right            right            right
frequency_penalty             0.7         -                     right            -                -
frequency_penalty, left out   0.4         right                 right            right            right
repetition_penalty            1.3         right                 right            -                -
repetition_penalty, left out  1.15        right                 right            right            right
allowed_token_ids             89 entries  -                     right            right            -
bad_words                     4 entries   right                 -                right            -
logit_bias                    3 entries   -                     right            right            -
min_tokens                    30          right                 right            -                -
use_beam_search                           right                 right            -                -
groups wrong / judged                     0 / 38                2 / 32           1 / 19           1 / 18
tokens that cannot come                   0                     0                0                0
highest evidence against      bar 10^5.1  10^0.5                10^10.7          10^10.6          10^8.8
tokens                                    30,489                25,394           15,603           16,830
seconds with requests                     9                     8                7                7
```

This run could not judge:
- thinking_token_budget: refused: {"error": "no reasoning parser"}
- responses: allowed_token_ids, bad_words and min_tokens (the endpoint has no such fields)
- top_k 40 of the server: judged only by how often tokens outside the row come, because a row shows 20 scores: a top_k close to it would look the same
- no row where the value matters: bad_words at completions
- never tested here: streaming, stop strings, structured output, tools, whether the log-probabilities themselves are right

Asked: what was sent, or the server's default when the value was left out. Applied: the values that the tokens still allow, among those tried; "right" or "fits": judged, without a range. A right server gets WRONG at most about twice in 1,000 runs. Defaults of the server taken as {"temperature": 0.9, "top_p": 0.85, "top_k": 40, "min_p": 0.04, "presence_penalty": 0.6, "frequency_penalty": 0.4, "repetition_penalty": 1.15}; if it was started with others, give them with --defaults.
