*Copy of the plan. Left out: one remark on who may read the page. Commits named here are in our own repository; raw answers are in `raw/build-watch/`.*

# A watch of new public builds: plan
27 December 2026, committed before any run of this study. Amended once, after the start of the smoke and before any counted run, with the lead's decisions: targets and counts of vLLM and Dynamo apart, the rate per build and server, SGLang left out.

**Questions.** (1) Does the check find something in builds of which nobody has yet said what they break? (2) How often does it accuse a build wrongly, over many different builds?

## 1. Frozen for the whole watch
check.py 1.3.2 (sha256 62ec268a...4ea222), compare.py version 3 (f56932db...bba09b2), the plain requests repaired.py (dfd4506c...fd2455, on plainprobe.py ccfc0ba8...7f5906), and the runner cert/watch/watch.py as of the first counted run. Version 1.4 of the check does not enter.

## 2. Builds
| Project | Public source | The build of a day (UTC) |
|---|---|---|
| vLLM | Docker Hub, vllm/vllm-openai | tag `nightly-<40 hex digits>`, amd64, by the day of its push; the last one of that day. No cu- or efa- variants |
| Dynamo | NVIDIA's public registry, vllm-runtime-nightly | tag `YYYYMMDD-<7 hex digits>`, by the day in its name; no efa variant. Front end and engine as in the image |

- A day without such a tag has no build. That is listed, and nothing takes its place. A digest equal to that of the build before is listed as "same build" and not run.
- Every image is pulled by its digest. The list is results/build-watch/builds.csv; a line is never changed later.
- **PAST:** days 13 to 26 December: 14 builds of vLLM, 9 of Dynamo. **COMING:** days 27 December to 16 January, so every build published after this page. The two are counted apart. What PAST builds break may already be written somewhere; COMING is the stronger half.
- Dynamo 11 December is run only as "the day before" for 13 December. Its verdict is printed and not counted. For vLLM no nightly before 13 December is public any more, so 13 December has a check and no comparison.
- **SGLang is left out**, for two reasons. Its last public GPU nightly is of 15 December, so the window has 3 builds. And the check judges only 4 of 42 pairs of value and endpoint there: counting such servers as "not accused" would make the rate look better than it is.
- **Nobody reads commit lists, issues, pull requests or release notes of these days** before the verdict of the build is committed. The program that lists the builds reads names, times and digests only.

## 3. Servers
| Id | Start | Model |
|---|---|---|
| V | vllm serve, defaults, `--gpu-memory-utilization 0.5` | Qwen3-0.6B |
| D | the same with a separate draft model (Qwen3-0.6B, 3 tokens, probabilistic), default graphs | Qwen3-1.7B |
| Y | dynamo.vllm and dynamo.frontend, defaults, `--gpu-memory-utilization 0.5` | Qwen3-0.6B |

One GPU, one server at a time. A server that does not answer within 15 minutes, or ends during the checks, is started once more and all its checks are made again. For D the second start has piecewise CUDA graphs, because the default ones can end the server (vLLM PR #76906, open). Ended servers and second starts are listed. If the second start fails too, the server is "not run". A failure of our own infrastructure (no GPU, no image, node) is repeated and listed with the reason.

## 4. Runs
- **Three checks on every server**, seeds 8101, 8102, 8103, the same on every build; declared defaults as in the model's generation_config.json; Dynamo with `--tokenizer`. compare.py needs two runs a side by its own page, and our instructions ask for three. So "one check, three if it accuses" is not possible together with the comparison.
- After the three checks, only if one of them says WRONG: the plain requests, all questions, seed 1, on the same server.
- **Added on 26 December, commit 5459f443 of 22:00Z, after the smoke and before any counted vLLM run** (one Dynamo build, the uncounted one of 11 December, was done, that of 13 December was running): the smoke on vLLM of 26 December accused `thinking_token_budget`, a value that the plain script never asks about. So cert/watch/budget.json, fixed now, follows on the same server when a check accuses this value: 100 requests at each of chat, completions and Responses with the budget 16 and at most 120 tokens, and 100 without it. If this value is the only accusation, the plain script is not run. Control for all builds: the same requests to one server of an accused build that has a reasoning parser, where the budget should work.
- **Added on 26 December, on the lead's order, after the verdicts of Dynamo 11 and 13 December and before the run of any later Dynamo build:** when a check accuses `temperature`, `top_p` or `min_p` on a later Dynamo build, the 1,218 requests of cert/watch/dynamo.json, fixed in commit f4a8bc75, follow on the same server. The settling agent judges one case for each distinct set of endpoint, value and other values; the answers of further builds are put beside it. The checks and their verdicts do not change.
- **compare.py** against the last earlier build of the same project and server that was run, all evidence. If the start of D differs (default or piecewise graphs), this is written beside the verdict.

## 5. Accusations
- **Accused server:** at least one of its three checks says WRONG. We also print the count for the first check alone, because one check is what a user would run.
- **Accusation:** one value at one endpoint that a check or compare.py calls wrong. The table lists it per build; as a finding, one cause counts once (section 6, point 6).
- **compare.py** accuses by "new problem". "Unclear" is no accusation and is listed.

**Known in advance** (truth table of the upgrade replay, "broken on both sides" at the newest release). A find of these is counted as *known*, not as new:

| Where | Value and endpoint |
|---|---|
| vLLM, both servers | allowed_token_ids, bad_words, n: ignored at Responses |
| Dynamo | Responses: only temperature and top_p arrive. Lost: top_k, min_p, logit_bias, seed, three penalties, min_tokens, stop, stop_token_ids, n, allowed_token_ids, bad_words |
| Dynamo with engine 0.35.0 or older | completions and chat: min_p with top_p loses a token; the same for allowed_token_ids with top_p |
| Dynamo | bad_words refused at completions and chat |

**Known fault of the check:** behind Dynamo, version 1.3.2 can accuse a correct server when the model draws a special token ("<token> is allowed, but never came"). The program stays frozen, so such an accusation is counted as **false**, with its cause named, if the settling shows that the token came.

## 6. How an accusation is settled
By plain requests to a server of the accused build with the same start line. Nothing but the answers counts; not the check, not its page.
1. The settling agent gets the build, the start line, and for each accusation the endpoint, the accused value and the other values that were on. **It does not get the check's reasons, numbers or pages.** It gets the answers of the plain requests of section 4 and may write further requests, at most 400 per accusation, which are sent for it and saved.
2. **True:** a request with the value gets an answer that a server applying the value gives with a chance below 1 in 1,000,000 (over all its repeats), or a refusal of a value inside its documented range; **and** the same request passes with the value written in another way, at another endpoint, or on another server where the value is known to work. That control shows that the request itself is sound.
3. **False:** at least 100 answers to requests with the accused value, at the accused endpoint, with the accused other values on, are all as asked, and the settling agent shows by the control that the same requests would have shown the value missing.
4. **Open:** everything else, also a disagreement between the settling agent and me. Open is never counted as true.
5. A known accusation is settled by the plain requests of its own build alone; if these do not show it, it goes to the settling agent.
6. **Added on the lead's order on 26 December, commit 60b1cfb6 of 22:02Z,** before the counted run of any vLLM build had answered and before anybody read about one, for values that a server seems to ignore:
   - The settling is about the effect alone. **True:** the server answers 200, gives no warning in the answer, and the plain requests show that the value has no effect. **False:** they show that it is applied. **Open:** everything else. The limits of points 2 and 3 hold.
   - Only after that, and only by the settling agent, the documentation and the source of that build are read for one question: do they say that the value is ignored in this configuration? If so, the outcome is **"true, documented"**, a class of its own: neither a new defect nor a false accusation. It is printed apart.
   - Last, the commit that changed it is looked up, to say since which day, and whether upstream meant it so.
   - **One cause counts once.** The same value on many builds, endpoints and servers is one finding, "seen on n builds". The first build of the window that shows it is named, so our runs date the change before anybody looks it up. The rate of false accusations stays per build and server.
7. The outcome does not change later by reading, except for the class "documented" of point 6. If a public repair or issue later speaks for or against it, that is written beside it.

8. **Class added on 26 December, after the first settling (Dynamo of 13 December: `temperature` and `top_p` at Responses are false), on the lead's order.** The rule and the target do not change: both are false accusations of a named value, so the Dynamo target "none refuted" is missed. Beside the count of false accusations stands how many of them carry, in the same groups of requests, another value that the plain requests show to be ignored (here top_k -1 at Responses): a wrong name on a faulty server, not an accusation of a right server. Both numbers are printed, the target counts both. Counted by cert/watch/topk.py for every Dynamo build.
9. Further requests of the settling agent, dynamo-1213: the control server is vLLM 0.36.0, known to work, in place of the 0.34.0 that the agent named (the lead's order, before they were sent).

## 7. What is reported
- For PAST and COMING apart: builds and servers run; not started; second starts; servers accused by the first check, by any of three, and by compare.py; accusations known / new, and true / false / open; pairs of value and endpoint judged per server.
- **vLLM and Dynamo are counted apart everywhere,** each with its own target, and are never added up:
  - **Target for vLLM (V and D): no accusation that a plain request refutes.**
  - **Target for Dynamo (Y): the same.** The known fault of 1.3.2 can miss it. Then it is missed, and the page names the cause and how many of the false accusations have it.
- **Rate of false accusations: per build and server, not per check:** the servers with at least one false accusation, of all servers that were run, with the exact 95% limit. The count for the first check alone stands beside it. Open accusations are printed next to the rate, with the rate that would hold if all of them were false. Builds of neighbouring days share nearly all of their code, so they are not independent; the page says so, and gives beside it the number of builds.
- **Misses:** on 17 January another agent lists, from public repairs and issues, the defects of sampling values that were in these builds. A defect of a value and endpoint that these starts reach and that no check called is a miss. The list may be longer later; the page says "known by 17 January".
- Every build has a line, also those that did not start. Verdicts are committed on the day they are made, before anyone reads about the build. A COMING build that is run more than 24 hours after its publication is marked with its delay.
- For the paper: about 6 lines and one supplement table. Nothing else is run.
- The defects of blind set 5 are unknown to me. The overlap is checked by the lead, not by me.

## 8. Points that differ from the order; all agreed by the lead on 26 December, about 21:50Z, before any counted run
1. Three checks on every server, not one (section 4).
2. SGLang left out: only 3 public builds in the window, 4 of 42 pairs judged. Counting such servers as "not accused" would make the rate look better than it is. With them: 4 more runs of about 8 minutes, listed apart.
3. PAST ends on 26 December, not 27: the build of the 27th appears after this page.
4. The lead starts the settling agent at the first accusation, from one file with the build, the start line, the endpoint, the values, and the plain requests with their answers. The agent for the misses starts on 17 January.

**Cost.** vLLM about 16 GPU-minutes a build, Dynamo about 9, plus the plain requests on accused servers (4 to 18). PAST: 24 runs, about 6 to 8 GPU-hours. COMING: 21 days, about half a GPU-hour a day.

## 9. Order of work
1. Smoke, not counted: the newest build of each project, one check (seed 8199) and the plain requests on every server.
2. PAST, oldest vLLM builds first (the public list seems to keep a nightly for only about two weeks).
3. Verdicts committed; then settling.
4. COMING: a script of mine starts one tracked run per new build each day, and catches up after a restart.
   **Changed on 27 December 2026, 00:07Z, on the lead's order, before any COMING run and before any COMING build was public:** the builds of COMING are run in batches started by hand, about 2, 9 and 17 January, not daily; nothing starts by itself. Everything else stays: rules, starts, check program, targets, and the tag of a day (the last one of that day, so only days that have ended are taken). Every build of the period is run, whatever earlier ones show. Most builds will be run more than 24 hours after their publication; the delay is printed for each. In a batch all verdicts are committed before anyone reads about any build of that batch. Public tags at that hour: vLLM keeps 14 nightlies, one a day, the oldest of 13 December; Dynamo keeps them since 25 June. So the vLLM build of 27 December is expected to go on 10 January at about 07:10Z, and the first batch must have run by 9 January. A build whose tag is gone before its batch is listed as lost, not replaced.
