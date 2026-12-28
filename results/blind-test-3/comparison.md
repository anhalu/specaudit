*Copy. Commits, eight-digit run numbers and folders such as `cert/b5/` or `blind5-key/` are those of our own repository and disk; here the programs are in `cert/blind-test-3/`, the documents in `results/blind-test-3/`, the answers in `raw/blind-test-3/`. The set is called "blind set 5" in these files, and "third blind test" in the paper.*

# Blind set 5: the maker's comparison was changed twice

Version 3 decides since 2026-12-26 18:23 UTC. The first part of this page is about the change to version 2, the last part about version 3.

| File | sha256 |
|---|---|
| comparison, version 1 | `efe24deb0d21e3698bc3952a4536532cd4601c5827aaa9061f7799a88edc77b4` |
| comparison, version 2 | `db983be75e3cd770b898f9d114c08ddfdca9c2b1f09101c10030c9eb469cbe08` |
| decision and order of the walk (not changed) | `8d06cad5eb51e67692864e46d53674549543610f9e72646e3da5a668fafc1d7e` |
| test requests (not changed) | `86efde89c6a80c867840e67989fbb7289bca0a29a3a3db50d45030a1c0d7483f` |

Both versions lie in the sealed folder on the shared disk (`blind5-key/make/cmp_v1.py`, `cmp_v2.py`) and open with the key.

**When.** After 16 entries of the list without a drafter had been run (run 5ac29ed3). No entry with a drafter had been run.

**Reason.** Two unchanged servers differ a little in some returned fields, mainly the listed log-probabilities. Version 1 counted a field as different when its rate was 0.01 or more above the mean rate between stock servers. Stock compared with stock passed that limit in all 15 seeded comparisons without a drafter in that run, so an entry without any effect could have been kept. Rule 4 R of `BLIND5_RULES.md` already asks for "none or clearly fewer" on stock; version 1 did not test this. The rules are not changed.

**What "clearly" means now, in numbers.** For one kind of request and one field: n requests of this kind, a = rate of requests where the field differs from stock (mean over the stock files), s = the same rate between stock files. The difference counts only if

- a - s >= 0.01, as before, and
- P(X >= round(a n)) < 0.001 for X Poisson with mean 1.5 s n + 0.5.

To keep an entry, this must hold in both confirming runs, which use different seeds (as before). Nothing else in the comparison was changed.

**Check on stock only.** 71 stock files, each against the other files of its group and seed: one still differs, in one kind of request under one seed.

**Judged again.** All 16 entries were judged again from their saved answers by version 2, the same rule for all. Seven went from "an effect is seen" to "no effect"; the other nine did not change. All later entries are judged by version 2 only.

**From here on.** If the comparison must change again, all entries are judged again by the new version, and it is recorded here in the same way. The README that opens after the scoring says this in one or two sentences.

## Second change: version 3, 2026-12-26 18:23 UTC

| File | sha256 |
|---|---|
| comparison, version 3 | `64b9a4eaba737c9762302713165a74f1e5eaa8aedd431009b27339c97bb6dc6a` |

**When.** After 272 entries had been run. Found while the first five harmless copies were read.

**Reason.** One test compares counts of first tokens drawn without a seed. Versions 1 and 2 added up the counts of all stock files as if they were independent. They are not: stock servers that get the same requests in the same order draw nearly the same tokens. So the noise was set too low, and ordinary differences could look significant. Three harmless copies that keep every seeded answer showed such a difference of 0.01 to 0.02 with 2,000 draws for each prompt, and none with 6,000.

**The change, in numbers.** The stock counts are divided by the number of stock files, so all stock files together weigh as one. Limits (z above 3.7, distance 0.01 in both runs) and everything else stay as in version 2.

**Check.** Tests of draws without a seed, version 2 against version 3: on stock files, 0 and 0 of 120 above the limit; on the first five harmless copies, 14 and 0 of 100.

**Effect.** The change can only take effects away, never add one. No entry kept until then rested on this test alone. All entries are judged again from their saved answers by version 3. Entries that pods started before still judge with version 2 are judged again by version 3 before they count.
