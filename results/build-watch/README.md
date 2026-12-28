*Copy of the result page. Added: the last section. Commits named here are in our own repository; raw answers are in `raw/build-watch/`.*

# Build watch, PAST: public builds of 13 to 26 December 2026

All runs ended on 27 December, 00:20Z. Check program 1.3.2, unchanged, three checks a server (seeds 8101-8103). vLLM and Dynamo are counted apart.

| | vLLM (plain and with a drafter) | Dynamo |
|---|---|---|
| Builds | 14 | 9 |
| Servers run / not run | 28 / 0 | 9 / 0 |
| Second starts | 14 of 14 drafter servers (default graphs end the server; then piecewise) | 0 |
| Servers accused, first check alone | 22 | 9 |
| Servers accused, any of three checks | 22 | 9 |
| compare.py, neighbouring builds: new problem / unclear / nothing new | 0 / 2 / 24 (26 pairs) | 0 / 0 / 9 (13 December against 11 December) |
| Accused values, one cause once: true / false / open | 1 / 0 / 0 | 7 / 2 / 0; one of the 7, min_p at chat and completions, is open at completions on 8 of the 9 builds |
| Servers with a false accusation | 0 of 28 (95% limit 12.3%); builds: 0 of 14 (23.2%) | 9 of 9 (95% limit from 66.4%) |
| Servers with an open accusation; the rate if all open ones were false | 0; 0 of 28 | 8; 9 of 9, unchanged |
| Target "no accusation that a plain request refutes" | met | missed |

**vLLM.** One value: thinking_token_budget, first in the build of 16 December, then in all 11 builds to 26 December, on both servers. Without a reasoning parser the server accepts it and ignores it, without a warning. Settled on the build of 26 December: true, and not documented. The same requests at all 22 accused servers: thinking ended early in 0 of 100 answers at each endpoint. The builds to 15 December refuse the value. Their start logs name the Python front end, those from 16 December the Rust one. The defect of the Rust front end was public before (vLLM issue 70098, 26 November 2026); the settling agent found this after the verdict. compare.py called the step of 15 to 16 December "unclear", because the old side refused the value.

**Dynamo.** Every build has the same 13 lines of accusation as 13 December.
- True, and known before (list in the plan): at Responses frequency_penalty, presence_penalty, repetition_penalty, logit_bias, min_p and top_k are lost; the plain script shows each of them on each of the 9 builds. At chat min_p with the served top_p cuts too much: settled true on all 9 builds. That is 7.
- Open: min_p at completions on the 8 builds from 14 December on. On 13 December it is true, by further requests that were not sent to the later builds; without them the chance is 7.1e-5, above the limit of 1e-6. The answers to the min_p requests are the same, token by token, as on 13 December. No further run is made. Open is not counted as true.
- False: temperature and top_p at Responses, on every build. A second agent settled each build on its own answers (settling/dynamo-1213-outcome.md, settling/dynamo-later-outcome.md). For top_p 0.6 the fit test fails on 14 and 16 December: one token just under the edge comes too often, at chat as well. An ignored top_p would do the opposite, so the outcome stands.
- Class added after the first settling: both false names stand on groups of requests that also carry top_k -1, which this server really loses. top_p: 32 of 32 wrong groups. temperature: accused only by the comparison of texts, which always sends top_k -1. A wrong name on a faulty server; the target counts both all the same.

**Limits.** Builds of neighbouring days share nearly all of their code; the 95% limits treat them as independent and are therefore too narrow. No vLLM build before 13 December was public. Uncounted: Dynamo of 11 December, the smokes, and the further requests for the settling. What the check missed is listed by another agent from 17 January.

Tables: verdicts.csv, accusations.csv, topk.csv, frontend.md, compare/, settling/.

## Made again from this package, without a server

    python3 cert/watch/score.py raw/build-watch NEW_FOLDER        # verdicts.csv, accusations.csv, compare/
    python3 cert/watch/topk.py raw/build-watch                    # topk.csv
    python3 cert/watch/budget_count.py raw/build-watch            # the requests with a thinking budget
    python3 recompute.py tab:watch tab:watchdynamo app:watch app:watchdynamo

`SHA256SUMS` belongs to the original files. The logs of the servers are left out, so `frontend.md` cannot be made again here. `builds.csv` gives the public tag and digest of every build.
