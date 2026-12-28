# Which front end each vLLM build started

From the start logs of the counted builds whose verdicts are committed, and of the uncounted smoke of 26 December. V: plain server; D: server with a drafter, first start; D-start2: its second start. The start lines and the environment of the watch name no front end. Made by `cert/watch/frontend.py`; added to as builds finish.

| build | folder | server | line in the start log |
|---|---|---|---|
| 13 December | counted | D-start2 | Frontend selection: frontend=python mode=forced |
| 13 December | counted | D | Frontend selection: frontend=python mode=forced |
| 13 December | counted | V | Frontend selection: frontend=python mode=forced |
| 14 December | counted | D-start2 | Frontend selection: frontend=python mode=forced |
| 14 December | counted | D | Frontend selection: frontend=python mode=forced |
| 14 December | counted | V | Frontend selection: frontend=python mode=forced |
| 15 December | counted | D-start2 | Frontend selection: frontend=python mode=forced |
| 15 December | counted | D | Frontend selection: frontend=python mode=forced |
| 15 December | counted | V | Frontend selection: frontend=python mode=forced |
| 16 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 16 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 16 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 17 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 17 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 17 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 18 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 18 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 18 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 19 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 19 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 19 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 20 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 20 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 20 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 21 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 21 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 21 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 22 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 22 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 22 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 23 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 23 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 23 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 24 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 24 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 24 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 25 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 25 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 25 December | counted | V | Frontend selection: frontend=rust mode=auto |
| 26 December | smoke, not counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 26 December | smoke, not counted | D | Frontend selection: frontend=rust mode=auto |
| 26 December | smoke, not counted | V | Frontend selection: frontend=rust mode=auto |
| 26 December | counted | D-start2 | Frontend selection: frontend=rust mode=auto |
| 26 December | counted | D | Frontend selection: frontend=rust mode=auto |
| 26 December | counted | V | Frontend selection: frontend=rust mode=auto |

The accusation of thinking_token_budget appears first in the build of 16 December (verdicts: 13, 14 and 15 December not accused; 16 December accused on both servers, 3 of 3 checks each).
