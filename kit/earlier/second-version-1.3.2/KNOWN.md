# A list of known losses: why the limits still hold, and what it costs

`known.py` judges the saved answers of one run of `check.py` again. `check.py` is not changed. The list is written before the run.

## The rule
A group is a set of requests with the same values at one endpoint. `check.py` compares its tokens with one law, the values that were asked. The list gives some groups more laws: for each part of the listed losses that touches the group, the law that holds if just this part is lost. Losses with one cause (the same `report`) are lost or repaired together, so they count as one part; that keeps the number of laws small.
The laws of a group follow from the request, the served defaults and the list. The answers play no part. **A group is red if every one of its laws is contradicted, each at the full bar of `check.py`.**

## Rows: the limit holds
Take a server that does what the list says, or that has repaired any part of it (one report as a whole). In each group one of the laws is then the true one. Call it the true law; nobody has to know which one it is.
1. Red needs a contradiction of every law, so also of the true law.
2. The contradiction of the true law is the event that `check.py` limits: the same evidence, the same bar (computed from all groups of the run), the same repeats. Its chance is at most what it is for a right server.
3. Summed over the groups, the rows accuse such a server at most about once in 1,000 runs, as before. No correction for the number of laws is needed: more laws only make red rarer.

It matters that the list is fixed first. If an entry is added after a red page, the set of laws depends on the answers, the true law need not be in it before one looks, and step 1 says nothing about the run that led to the entry. The next run is covered again.
The repeats: `check.py` asks accused and suspicious groups again, and those saved rounds are used here. A law that is only suspicious and was not asked again counts as not contradicted ("open"). That can hide something, never accuse.

**A defect without a value** (min_p with top_p loses a token) and **mixed clients** (a request gets the list of another one) have no law of their own. A group that such an entry can touch is judged as asked. If it contradicts, it is left out and listed. One accusation remains possible there: tokens in at least two answers that cannot come under any law and, for mixed clients, under any list of the plan (at Responses not even this: tokens have only texts there, so whether one is in a list cannot be told).
If the entry is true, such tokens do not come, so the limit holds. For a defect this needs the field `takes: tokens away`; without it the group is left out whole.

**What the rows lose.** (a) A listed value at a listed endpoint is no longer demanded: that is the meaning of the list. (b) A new loss must contradict more laws, so a small one may need more tokens. (c) A new loss that gives exactly a listed law looks like the listed one. (d) In groups that a defect or a mixture touches, a new loss shows only by tokens that cannot come. The page counts these groups.
A loss that comes and goes within a group fits none of its laws, so it stays red if there are enough tokens. So does a partial repair within one report: then split the entries, or take the repaired ones off.

## Text: the limit holds, by leaving comparisons out
A comparison of the text accuses if two ways of asking, which must mean the same, give different answers. For each comparison `known.py` tries all parts of the list. If some part gives the two sides different laws, or touches a request whose chances are compared with the declared law, the comparison is left out; it is not turned into a new test.
Which ones go is decided by the requests and the list, before the answers. The remaining p-values stay corrected for all comparisons, so their limit holds.
**Lost:** everything that a comparison that was left out could have shown. The seed is seen by the text only. If it is listed at an endpoint, all sampled comparisons of that endpoint with chat go.

## Draws: the limit holds, with fewer tokens
Each factor of this evidence has the mean 1 only under the true law of its token. Groups with more than one law, or touched by a defect or a mixture, are left out, again by request and list alone. The product over the other groups keeps its limit. **Lost:** their tokens; the page gives the number.

## Out of date
A listed loss is "no longer seen" if some group contradicts every law with this loss, fits a law without it, and no group shows the opposite. It is a claim at the same bar. If the loss is still there, such a contradiction is as rare as a false accusation. A listed loss can also be "not told": nothing in the run speaks for or against it. A defect or a mixture is only "not seen in this run"; that is no proof of a repair.
