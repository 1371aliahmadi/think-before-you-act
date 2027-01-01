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

**Added 2026-12-31 after step 5 and the time measurement, still before the final run:**
- Robot B looks every 7 steps: 27.8 ms per step, robot D 27.9 ms (measured in tuning episodes, table in `results/step6_time.csv`).
  The measurement itself ran with B at 7, 7, 6 steps, which gave B 4.6% more time than D; a look costs the same, so only the interval changed.
- The judges know good from bad situations (0.95 on unseen scenes, 0.5 = guessing), but hardly rank the 8 suggestions of one moment
  (right in 56% of the pairs for D, 36% for E; only 10 moments, so very uncertain). So we now expect D to be close to C and A.

## Step 7: how we choose the tasks and speeds (written 2026-12-31, before any run with a moving object)
Only the plain robot (1 suggestion) on the 30 tuning starts per task, never robot D and never the final starts.
1. All 5 tasks, middle thinking time (looks every 4 steps), object speeds 0, 1, 2 and 4 cm/s.
2. Tasks: from each of the two suites, the task with the highest average success over the 4 speeds (so there is room to fall).
3. "Faster" is the highest tried speed at which these two tasks together keep at least half of their success at speed 0. "Slow" is half of it.
   If only 1 cm/s passes: 0.5 and 1. If no speed passes: only the delay is tested, as the plan says.

## Step 7: the map (written 2026-12-31, after the tuning runs of the plain robot, before any final run)
**Chosen by the rule above:** libero_goal 2 (74 of 120 tuning tests) and libero_object 4 (68 of 120; object 3 had 67, so this was close).
Speeds 0, 2 and 4 cm/s: at 4 cm/s the two tasks keep 38 of the 43 successes they had at speed 0. All numbers: `results/step7_tuning.csv`.

**Thinking times.** One step is 50 ms, so times are rounded to whole steps:
| | robot B, per look | robot D, per look | like which computer |
|---|---|---|---|
| small | 2 steps (100 ms) | 3 steps (150 ms) | about 2 times faster than our laptop |
| middle | 4 steps (200 ms) | 6 steps (300 ms) | our laptop (measured 194 and 279 ms) |
| large | 8 steps (400 ms) | 12 steps (600 ms) | about 2 times slower |

Both robots think all the time, so both use the computer 100%. D / B is 1.50 here and 1.43 when measured, because of the rounding: D waits 4.5% longer than it should. This helps B a little.

**What is tested:** 1,800 tests, start set `final7`, the same 100 starts in all 9 fields and for both robots.
**Main numbers:** (1) D - B over all 9 fields together; (2) the trend with thinking time; (3) the trend with speed. Each trend is the change of D - B
from the smallest to the largest level on a straight line. 95% intervals from drawing whole starts (all 9 fields of a start together).
A trend counts only if its interval does not contain 0. One field has 100 tests and shows only differences of about 20 points: a single field is a hint, not a result.

**What we expect** (D - B in points)
| | speed 0 | 2 cm/s | 4 cm/s |
|---|---|---|---|
| large | -3 | -8 | -12 |
| middle | 0 | -3 | -6 |
| small | +1 | 0 | -2 |

Reason: D looks at an older picture, and its world model never saw a moving object in practice. So looking again should win more when thinking is slow and the object is fast.
We expect the trends to be negative, but too small to be sure with 1,800 tests. Both robots should get worse with more delay.

Not allowed after the run: other tasks, speeds, starts or another way to compute the trend.

Bug check before the run: robot D on 4 tuning starts in the moving world, only to see that the code works (not used for any choice).

## Step 8, second SAC run (written 2027-01-01, before it started)
Run 1 failed: the critic's values grew to 326 although the reward is at most 1, and success fell from about 60% to 0%. Our memory guard stopped it after 105 minutes.
One more run of 2 hours, with two changes: the critic's target is cut to 0..1 and has no entropy part, and the policy must stay closer to normal noise (target entropy +35 instead of -17.5).
The data also moves from the GPU to normal memory. There is no third run. What I expect: no collapse; a gain over A is possible but not likely in 2 hours.
