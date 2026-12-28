# Check of sampling values: programs

Does a server of a language model apply the sampling values it is asked for (temperature, top_p, top_k, min_p, penalties, logit_bias and others)? `kit/check.py` asks the server, reads its answers and says what is wrong. These are the programs of the paper "The Answer Carries the Evidence: Measuring Which Parameters an LLM Server Applied", with its census of repaired defects and its judged results on public models. **The raw answers and the results on served stacks are not here**; programs that read them are kept to show how the numbers were made.

| Folder | What it holds |
|---|---|
| `kit/` | version 1.4, the final one: `check.py`, `more.py`, `pathself.py`, `pathself2.py`, `prompts.txt`; `HOWTO.md` (Vietnamese and English), two sample pages of made-up servers, tests |
| `kit/earlier/second-version-1.3.2/` | version 1.3.2, complete, with `compare.py` (two versions of a server, before an upgrade), `known.py` (known losses) and `cause.py` (a hint at the cause) |
| `kit/earlier/*.py` | version 1.3 and the version of the first blind test |
| `cert/` | programs of the experiments: `blind-test-2-patches/`, `e2/` second blind test; `blind-test-3/` third one; `upgrade*.py` replay of upgrades; `watch/` nightly builds; `plain/` the plain script; `e2/oldnew.py`, `pathmask.py`, `path_compare.py` the rivals; `final_*` clean runs; the rest: planted faults and earlier studies |
| `scoring/` | programs that count and judge the saved results |
| `census/` | the 52 repaired defects of vLLM and SGLang: both readings and their comparison |
| `results/` | judged results on public models, with the keys, plans and verdicts of the three blind tests (`blind-test/`, `blind-test-2/`, `blind-test-3/`), the replay of upgrades and the watch of nightly builds |

| Version | Used in the paper for |
|---|---|
| 1.4 | third blind test, final runs on the served stacks |
| 1.3.2 | second blind test (and the third, for comparison), clean runs, upgrade replay, watch of nightly builds |
| first version (`check-blind-test-version.py`) | first blind test |

To check a server, start with `kit/HOWTO.md`. `check.py` needs Python 3.10 and numpy; `compare.py` and all tests: **Python 3.12** or later.

## Tests (numpy, no GPU, no server)

    cd kit
    python3 test_check.py path 20 1        # also: log 20, draws, seeds, fit, workers
    python3 test_more.py means             # also: apart, places, names, copies, stated, ends
    cd earlier/second-version-1.3.2
    python3 test_check.py path 20 1        # also: log 20, draws, seeds, fit
    python3 test_known.py rules
    python3 test_cause.py 1; python3 test_cause_page.py; python3 test_compare.py

`JOBS` sets how many processes run at a time. Run `test_pathcheck.py` only through `test_check.py path`: alone it tests the older `pathcheck.py`, which writes no `check.json`, and stops with an error. `pathcheck.py` and `answercheck.py` are older programs that others import; do not check a server with them.

## Before you run something in `cert/`

These programs show how the runs were made; most need a GPU, vLLM and saved data. `DATA` and `MODELS` stand for folders that you must set. Scripts that start servers were called by a launcher that is not here. `cert/filtered.py`, called by `cert/e2/way.sh` for the way `count`, reads vLLM's log-probabilities after the filters (`--logprobs-mode processed_logprobs`); `cert/path_labels.py` is the patch that makes the labelled defects of `path.sh` and `halves.py` (without it, `path.sh` serves the untouched build under every label): the label is read from `/tmp/fault_label`. It fits one commit of vLLM only (`28813522c`) and makes defects of the supplement's study of defects outside the sampler, not those of the three blind tests. With `FG_RATE` set, `cert/wgate.py` also needs a program that is not included. Where they say `kit/check.py` with the sha256 `62ec268a…`, or `kit14/`, they mean version 1.3.2 and version 1.4. **Patches and `plant*`, `faults*`, `blind-test-*` put defects into vLLM on purpose. Never serve with them.**

`.gitattributes` keeps Git from changing line ends: the scripts compare the sha256 of `check.py`, and a copy with Windows line ends counts as another version.

Plans, keys and notes in `results/` were shortened for this repository: run numbers and notes on our machines were taken out. Some comments and pages name working notes, folders or saved answers that are not included; checksums listed there belong to the original files.

Parts of others and their licences: `THIRD_PARTY.md`. No licence is given for our own parts yet.
