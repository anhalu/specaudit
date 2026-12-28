# Programs of the third blind test

| File | What it does |
|---|---|
| `blind5_mutate.py` | lists every place and change, in the order given by the seed |
| `maker/` | the maker's programs: tests, comparison (three versions, `cmp_v3.py` decided), the 12 harmless copies, packing |
| `blind5_pack.json`, `blind5_patch.py` | the 36 changes, packed, and the program that puts one into a copy of vLLM 0.36.0. The key in clear text is `results/blind-test-3/KEY.json` |
| `blind5.sh` | starts one server a label |
| `run.sh`, `way.sh`, `run_c.sh`, `way_c.sh`, `calls.txt` | the judging: second version and plain script; third version; labels and seeds in their order |
| `score.py`, `rules.py`, `finish.sh` | verdicts from the saved files |

The scripts name folders of our repository (`cert/b5/`, `cert/blind5*`, `kit14/`) and of our disk; set them before you start a server. The saved answers (`raw/`) are not public. The changes are lines of vLLM (Apache-2.0, text in `cert/blind-test-2-patches/LICENSE-vLLM`).

Verdict of one label: `python3 cert/blind-test-3/score.py OUT.csv AX=raw/blind-test-3/second-version-and-script/AX/keep`; for the third version `AX=raw/blind-test-3/third-version/AX/keep#C`.
