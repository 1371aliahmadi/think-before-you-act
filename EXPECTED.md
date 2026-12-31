# What we expect, written BEFORE the runs

## Step 6: imagine or look again, the world waits (written 2026-12-31, before the world model was trained)
250 paired tests per robot, 5 tasks, start set `final6`.

**Main comparison:** D (imagines) minus B (looks again), at the same measured thinking time per robot step.
**Rule:** the 95% interval of D - B (paired, bootstrap over the 250 starts) decides.
- interval completely above 0: imagining helps more. Completely below 0: looking again helps more.
- interval contains 0: we could not show a difference. We then report the interval and do NOT write "they are equal".

We also report an interval that draws whole start scenes, because starts from the same scene are alike. If the two disagree, we say so.
D - E, D - C and D - A are extra comparisons. We do not correct for several comparisons, so they are only hints.

**What we expect**
| Robot | Guess | Why |
|---|---|---|
| A plain | about 55% | 50 to 60% on practice starts |
| B looks again | 58 to 62% | looks every 6.7 steps instead of 10: only 1.5 times as often |
| C dice | 52 to 55% | 7 of 8 suggestions start from larger noise; dice should not help |
| D imagines | 56 to 62% | step 4: the best possible choice adds about 4 points at one moment, but a real judge is not perfect |
| E judges only | like D | Verify, Act, Distill found a direct judge as good or better |

So our guess is: **no clear difference between D and B.** With 250 tests we can only see differences of about 12 points or more.

Not allowed after the run: changing tasks, starts, the rule, the noise, or training the world model again and repeating the final test.
