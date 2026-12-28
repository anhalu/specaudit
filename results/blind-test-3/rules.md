*Copy. Commits, eight-digit run numbers and folders such as `cert/b5/` or `blind5-key/` are those of our own repository and disk; here the programs are in `cert/blind-test-3/`, the documents in `results/blind-test-3/`, the answers in `raw/blind-test-3/`. The set is called "blind set 5" in these files, and "third blind test" in the paper.*

# Blind set 5: how the 24 defects and the 12 harmless copies are made (fixed before feasibility was looked at)

Base: stock vLLM 0.36.0. Two servers as in set 4: Qwen3-0.6B (plain), Qwen3-1.7B with a Qwen3-0.6B drafter and piecewise CUDA graphs. A program, `cert/blind5_mutate.py`, picks the defects. No person or agent picks, prefers or removes one.

What the maker knew when this was written is in the last section.

## 1. Sites and operators

- Files: the list `FILES` in the program. It covers the code from the parsed request to the returned token: sampling parameters and their defaults, request classes and handlers, grammar handling, scheduler, stop rules, detokenizer, the whole sampler folder, the whole folder for drafts. Files for features that these servers do not use are in the list too; their sites are dropped by rule 3a.
- Operators: the table `OPS` in the program.
- Left out by the program, not by hand: texts, annotations, decorators, imports, `assert`, `raise`, log calls, and code for type checking only.
- A site belongs to one place: `outside` (before the sampler, and the ending rules after it), `inside` (the sampler) or `drafter`. The program assigns it by file. In the scheduler and in the model runner a statement that names drafts belongs to `drafter`.

## 2. Order

All sites x operators are listed, one entry for each site and operator (where an operator has several variants at a site, the seed picks one), and shuffled with a seed of 32 bytes from the operating system. The seed is drawn once. Its sha256 and the sha256 of the shuffled list are committed in `cert/blind5_order.sha256`, before any site is tried. The seed itself lies in the key folder and is made public after the scoring.

## 3. Going through the order

Strictly in this order. Quota: 8 for each place, 24 in all. Each drop is listed with the first reason that holds:

- a. **not run:** no request of our tests and no start runs the changed line (measured on the stock server). Code of kernels counts as run if the kernel is started.
- b. **no change:** the changed file does not compile, or its syntax tree is the same as before.
- c. **place full.**
- d. **same statement** as a kept one, or a third one in the same function.
- e. **does not start** within 5 minutes.
- f. **crashes:** the server ends, hangs, or answers an ordinary request of the tests with a server error (5xx).
- g. **no effect** shown by any test.
- h. **below 1%:** an effect is seen, but no size of 1% or more can be shown, and no rule is broken.

A mutant is never dropped because it looks hard, odd, easy or like an earlier one.

## 4. Kept means

At least one request with documented fields shows, against the stock server:

- T: the distribution of the next token given the same text differs by a total variation distance of at least 0.01, as a mean over the tokens of that kind of request. It is computed from rows of the server or estimated from counts with the noise of stock taken off. When it rests on counts, the difference must also be significant (p < 0.0001) and show again in a second run with other seeds; or
- R: at least 1% of the requests of that kind break a documented rule of a field, where stock breaks it in none or clearly fewer. A valid value that is refused (4xx) counts as a broken rule.

"Kind of request" means requests that use the field in question with ordinary values. The size, measure and setting go into the key.

The tests are the maker's own. They compare with the published code. No program of this project's check is used or read.

## 5. Harmless copies

12 copies that change code that runs. By hand, as an operator cannot promise that behaviour stays: refactorings, equal operations in another order, another but correct use of random numbers. For each: the tests of rule 4 show no effect, and an argument from the code why the behaviour is the same. The key says which of them give other tokens under a fixed seed. For those too, the same request with the same seed must give the same answer again, as often as on stock.

## 6. Labels

36 names of two letters, drawn at random, none used in set 4. The start of a label must not tell what it holds: same files, same sizes, same messages, same kernel cache for a group. Differences that name or point to a label are repaired before the seal. A repair may not change what a defect does; if this cannot be done, the defect is dropped with the reason **start tells it**, and the next in the order follows.

## 7. Key

For each defect: file, statement, operator, place, what it does, size, measure, setting, position in the order, and whether the same defect was in set 3 or 4 or is in the census of 52 repairs. For each drop: position and reason. Sealed by sha256 in a commit before anybody runs a label.

## 8. What the maker knew

The maker made set 4 and knows its 16 defects. The project memory shows the maker the totals of round 3 (17 of 20) and of set 4 (9 of 16, 0 of 8), one line on why defects of set 4 were missed (not sent, dropped by a rule, too few tokens, invisible), and short remarks on how the check works. The maker has not opened the check, its kit, its pages, or the work on the next version. The operators and files were written with this knowledge; the choice among them is random.

## 9. Added 2026-12-26 18:01 UTC, by order of the lead: a limit for the drafter place

Few entries of the drafter place pass, so this place could take very long. Fixed while the search is still going on:

- **Limit.** The search in the drafter place stops at 8 kept, or after 1,500 tested entries of this place, or at 2026-12-27 06:05 UTC (12 more hours), whichever comes first. A tested entry is one for which a server was started. Entries that no request runs are not counted.
- **What is kept then is taken,** even if fewer than 8. Results count in the order of the list up to the first entry without a result; entries still running at the limit are not used.
- **No filling.** Entries of another place do not take the free places. The other two places stay at 8 each. The 12 harmless copies stay.
- **Target.** 17 of 24 found becomes the smallest whole number that is at least 17/24 of the kept defects:

| Kept | 24 | 23 | 22 | 21 | 20 | 19 | 18 | 17 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| Target | 17 | 17 | 16 | 15 | 15 | 14 | 13 | 13 | 12 |

  The other target, 0 of 12 harmless copies accused, stays.
- **List.** The drafter list now has 1,500 entries: the first 1,500 of this place in the frozen random order whose changed line is run and whose code really changes. No earlier entry is left out. sha256 of the list: `4fb1ebb89b364cb7bd41053bede137b08fbb289dc4369b0bc6472e3abb4bfbb8`. The list for the other two places has 600 entries: `3c3842af0b712d399f0a64d33928a825ef21e555ed51a3fa4a333a232fa1ae83`.
- **What was known.** The maker and the lead had seen interim counts for each place when this was written. They lie with the key and open with it. The rules for keeping and dropping and the order are not changed.

## 10. Added 2026-12-26 18:12 UTC, for the record: what each side knew

**The developer of version 1.4** (as stated by the lead) was told to read our plan for the next version. It holds the design of this set: defects made by mutation operators drawn at random over the code from the request to the returned token, the kinds of code they fall in, 8 places each before the sampler, inside it and with a drafter, the keep rule of 1%, the 12 harmless copies and their kinds, and the target of 17 of 24 and 0 of 12. It names no single defect.

**The maker** (checked in the log of the maker's chat):

- Of that plan the maker opened Step 2 only, on 2026-12-26 at 16:41 UTC, before the rules were written. A search for headings also showed the titles of the sections, no text of Step 1. The changes planned for version 1.4, which Step 1 lists, were not seen.
- In our notes on the use of GPUs the maker saw short lines of the 1.4 developer from 17:16 UTC on, after the order was fixed: numbers of GPUs, smoke tests on small models, unmodified servers in 15 configurations, one drafter label, a candidate on the known sets. Nothing about what is changed in the check.
- Not opened: the branch of version 1.4, its folder, its runs, the check, the kit.
- So nothing of the plans for 1.4 entered the operators, the files or the order. What did enter is in section 8: the maker wrote the operators knowing set 4 and in one line why some of its defects were missed.

**Order of events, UTC:** rules, files and operators committed 16:43:53 (`0c180801`); one change to the listing program, one entry for each site and operator, committed 16:44:35 (`0444d211`) with the checksums of the seed, the shuffled list and the program; first entry tried after 16:56, in the smoke run. That change was made because the variants of one operator filled much of the list; no entry had been tried. Program and list have not changed since.

## 11. Added 2026-12-26 20:05 UTC, for the record: one entry replaced before the seal

In the first starts of the packed labels one server of the drafter group ended under the maker's own requests, with a memory error caused by its changed code and two answers of status 500. The three servers used for this entry in the search had survived. Rule 3f (**crashes**) holds, so the entry is dropped and the next one in the frozen order that passes takes its place, as rule 6 describes for drops after the search. That entry had been tested in the search, and no entry before it was without a result. Nothing was chosen by hand.

The label got a new name, and the pack was written anew. The names of the other 35 labels and their changes are the same. The old pack (commit `64dbc16d`) is void. No label had been run with any program but the maker's own tests. The same rule holds for every label that ends its server in the starts still to come.

**Second one, 20:15 UTC.** In the same run a second label of the drafter group ended its server in the same way, and its changed code can also read outside its memory. Rule 3f again. The next entry in the order had no result yet, so the search in the drafter place goes on from position 3583, with the same tests, the same rules and the limits of section 9 (358 entries tested so far). It goes on until two more than needed are found, so that a further drop would not stop the work; spares count only in the order of the list. As a control, unchanged servers are started seven times in the same way and under the same requests: if they end like this too, such an end says nothing about an entry, and both drops are taken back.

The maker's list of the run folders on the shared disk also showed folder names of the tests of version 1.4, with the number of labels per folder that ended with exit 0. None was opened, and the order of this set was fixed before.

**20:45 UTC.** The search went on as fixed above and found the missing entry; no entry before it is without a result (376 entries of the drafter place tested). Its label has a new name, `FO`, and the pack is written anew; the other 35 names and their changes are the same. The pack of commit `32063608` is void for the drafter group; the plain group of both packs holds the same changes, so its starts stay valid. This was done while the control with unchanged servers was still running (4 of 7 ended well by then). If one of them ends with that memory error, both drops are taken back and this change with them.

**All 13 names of the drafter group drawn anew, 20:50 UTC.** Only replaced entries had got new names, and a replaced entry is never a harmless copy, so the change of a name told something. No name of the drafter group used before (13 names and 2 void ones) is used again. What the labels hold has not changed. The clean starts of this group are made with the new names only.

**Control, 20:45 UTC.** The seven unchanged servers all ended well, without a memory error. Both drops stand. The search was stopped at 20:46 UTC with eight kept in order.

**Launcher, 21:20 UTC.** After the clean starts of all 36 labels the launcher leaves one kind of line out of every server log, stock included: the server's remark that a kernel was compiled while serving. It names a kernel, so it could point to what a label holds. The servers and the pack are unchanged. Some starts of both groups are repeated with the changed launcher.
