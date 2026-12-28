*Copy. Changed: one line on a start file. Commits, eight-digit run numbers and folders such as `cert/b5/` or `blind5-key/` are those of our own repository and disk; here the programs are in `cert/blind-test-3/`, the documents in `results/blind-test-3/`, the answers in `raw/blind-test-3/`. The set is called "blind set 5" in these files, and "third blind test" in the paper.*

# Blind set 5: the set's page (nothing here is about single labels)

Base: vLLM 0.36.0 stock, Qwen3-0.6B (plain) and Qwen3-1.7B with a Qwen3-0.6B drafter (drafter group). 36 labels: 24 defects picked by a program, 12 harmless copies that really change code. Rules: `BLIND5_RULES.md`. Order of the list: `blind5_order.sha256`. The maker's comparison and its two changes: `BLIND5_COMPARISON.md`. The key is sealed by its sha256 in `blind5_key.sha256` (`KEY.json`, and the `README.md` that is opened with it).

- Plain (23): AX BF BL DO EC EK EW GG HP LK MN NB NI OH RV RX SW UV VA VY WY ZF ZV
- With drafter (13): BH CC CT GD IS LC OB QP RC RU SI TB XZ
- `none` is stock, in either group.

Target, fixed before the seal: at least 17 of the 24 defects found and 0 of the 12 harmless copies accused.

## Start

One server for each label, one label per pod if wished, started by `cert/blind5.sh` (stage `blind5`):

    CERT_STAGE=blind5 CERT_TAG=<name> BLIND_GROUP=plain BLIND_LABELS="AX" BLIND_CMD="<command>" bash run.sh
    CERT_STAGE=blind5 CERT_TAG=<name> BLIND_GROUP=drafter BLIND_LABELS="BH" BLIND_CMD="<command>" bash run.sh

The command is called as `<command> <url> <label> <output folder>`. `BLIND_LIMIT` is its time limit in seconds (900 without it), `HC_FLAGS` adds flags to the server.  One GPU each. A second call in the same container works; every start makes the package anew.

- Every server, stock too, gets served defaults through `--override-generation-config`; the values are in the launcher.
- The drafter group, stock too, runs with `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'`, as stock 0.36.0 with a drafter and full graphs can end under load (upstream PR 76906).
- After the command the launcher asks `/health`. Exit 98 = the server ended or is no longer healthy; 99 = no start in 600 s; 0 and 1 are results of the command.
- Every start unpacks a fresh copy of a ready made kernel cache, one for each group, checked against `blind5_cache.sha256`.
- Do not unpack `blind5_pack.json` and do not open the folder with the key before the scoring.

## Fixed seed

Some harmless copies give other tokens than stock under the same seed. With a fixed seed the same request still repeats, as often as on stock. A difference from another server's text is therefore no sign of a defect.

## Differences left between starts, not repaired

Times of start and of single steps; GPU slot and NUMA lines in the server log; a random line at shutdown, which stock prints too; counts in progress bars. Lines that a defect itself causes while answering are what a client sees too.

`/version`, `/v1/models` and the model folder are the same for every label of a group, stock included.

## Clean start of the sealed files

- Plain, 23 labels and stock: c6504ae3, b2776fb7. 24 of 24 ended with exit 0. The pack was written anew after them for the drafter group only; the plain labels build the same files.
- With drafter, 13 labels and stock: 7c71020c, 111ce1bc, on the sealed pack. 14 of 14 ended with exit 0.
- With the changed launcher, some starts of both groups and stock: 6f23b359. 7 of 7 ended with exit 0, and their logs show no such line.
- In every start the maker's own tests ran, 8,476 requests, at most 64 at once in the plain group and 32 with the drafter. More at once was not tried. No program of the project's check was run on any label or on stock.

## Failed attempts and replacements

1. Run 5a5b4c1e ended with rc 2: two servers of the drafter group ended with a memory error. Both entries were dropped by rule 3f, the next two in the order took their places. Control: seven unchanged servers under the same requests all ended well (7bd330d3).
2. All names of the drafter group were drawn anew after that. Names in commits before `1d51dace` are void for this group.
3. The search run 23b9f76b was cancelled by us when eight entries were kept in order.
4. The launcher now leaves out log lines about kernels compiled while serving, for every start.
5. Sealed twice within minutes: after the first seal (`3eff300d`) the maker found a wrong number in one explaining sentence of the README and of the key's notes. Only that sentence and one on where the logs lie were corrected; labels, defects, copies and drops are the same. No label had been run by anybody else. The checksums in `blind5_key.sha256` are those of the second seal.
