# Learn this project in 8 pieces

One piece per session. Read the text, open the file at the line, do the small example on paper, make the one change, answer the questions aloud.
Before a change: `git switch -c try`. After it: `git switch main`. Start every terminal with `. ./env.sh`.

Words: a **look** = one use of the cameras and the big model. A **step** = 50 ms of robot time. A **suggestion** = one possible movement.

---
## 1. Action chunks and ACT
**Idea.** A robot could look, do one small move, look again. That is slow, and small errors add up at every look. An *action chunk* is many moves from one look.
SmolVLA and our ACT both predict 50 moves; we do the first 10 and look again. Long chunk = smooth and cheap, but blind for longer.
ACT (Zhao et al. 2023, [paper](https://arxiv.org/abs/2304.13705)) is a small transformer trained only on demonstrations. It gets a hidden "style" number (a CVAE), because two people do
the same task in different ways. Loss = mean absolute error of the moves + a small penalty that keeps the style number simple.

**Where.** Training options: `scripts/step3_train.py:18` (chunk 50, do 10). Loss: LeRobot `policies/act/modeling_act.py:148-163`. Doing only the first moves: `tba/rollout.py:113`.

**Small example.** 300 steps per episode. Every 10 steps: 30 looks x 194 ms = 5.8 s of thinking. Every step: 300 x 194 ms = 58 s.
ACT loss: true moves 0.2, 0.4; predicted 0.3, 0.1. Error = (0.1 + 0.3) / 2 = 0.2. Style penalty 0.01 x weight 10 = 0.1. Loss = 0.3.

**Change one thing.** In `tba/rollout.py:19` give robot A `every=(25,)` and run it on the tuning starts. Guess first: better or worse, and why?

**Interview.** (1) Why does a chunk reduce the adding-up of errors? (2) What do you lose with a long chunk when the object moves?

---
## 2. Flow matching
**Idea.** SmolVLA starts from random numbers (noise) and moves them in 10 small steps to a movement. The network says in which direction to go (the *velocity*).
Training: mix a true movement with noise, `x = t * noise + (1 - t) * action`, and teach the network the direction `noise - action`.
Other noise gives another movement. This is where our 8 suggestions come from, and it is what the learning agent of piece 7 controls.

**Where.** The 10 steps: `tba/policy.py:81-84`. Noise from fixed seeds: `tba/policy.py:91-99`.

**Small example.** Noise 1.0, true action 0.2. Direction = 1.0 - 0.2 = 0.8. Each of 10 steps subtracts 0.8 / 10 = 0.08. After 10 steps: 1.0 - 0.8 = 0.2. Right.
A real network is not perfect and changes its direction on the way, so few steps cost quality.

**Change one thing.** In `tba/policy.py:80` set `steps = 5`. Thinking gets faster (measure with `scripts/step6_time.py`). Does success on the tuning starts change?

**Interview.** (1) Why not predict the average movement directly? (Two good ways around a cup: the average hits the cup.) (2) Why can 8 suggestions be nearly the same?

---
## 3. How SmolVLA reads image and sentence
**Idea.** The image network turns each camera image into 64 places with 960 numbers each. The sentence becomes word tokens, the 8 robot numbers become one token.
A language model reads all of them together. Its keys and values are saved (*cache*). A smaller network, the *action expert*, asks this cache in each of the 10 flow steps.
The cache does not depend on the noise. So we look once and copy the cache 8 times.

**Where.** `tba/policy.py:38-63` (one look), line 61 saves the cache, line 78 copies it. Line 55 keeps the image features for our world model; line 70 averages 64 places to 16.

**Small example (measured, `TIMES.md`).** Look 38 ms, one suggestion 189 ms. Eight separate calls: 8 x 189 = 1,512 ms. One look and one batch of 8: 284 ms. That is 5.3 times faster.

**Change one thing.** Give the robot a wrong sentence (`tba/rollout.py:91`, replace `now[w][1]`). Does it still take the right object? Then it looks more than it reads.

**Interview.** (1) What is in a KV cache and when is it wrong to reuse it? (2) Why does the time grow much less than 8 times?

---
## 4. World model
**Idea.** Input: what the robot sees now + the next 10 moves. Output: what it will see 10 steps later. Not pixels, but SmolVLA's own image features (32 places x 960) and the 8 robot numbers:
cheaper, and it keeps what matters for the task. The network predicts only the *change*, so an untrained model says "nothing changes".

**Where.** `tba/imagine.py:40-52`; the start as "nothing changes": lines 46-48. Training: `scripts/step5_train.py:93-119`. Three checks: lines 98-116, results in `results/step5_world_check.csv`.

**Small example.** Feature now 0.50, later 0.62. Model says change +0.10, so 0.60: squared error 0.0004. "Nothing changes" says 0.50: squared error 0.0144.
Real result on unseen scenes: 0.218 (model), 0.364 (nothing changes), 0.307 (model with shuffled actions). The last number is important: if shuffling does not hurt, the model ignores the actions.

**Change one thing.** In `scripts/step5_train.py:17` keep other scenes away from training, for example `(0, 1, 2)`. Do the three numbers stay similar? (Save `runs/imagination.pt` first.)

**Interview.** (1) How do you test that a world model uses the actions? (2) Why can a model with a small average error still be useless for choosing? (The 8 futures differ less than its error.)

---
## 5. Judge and calibration
**Idea.** The judge reads a look (real or imagined) and says the chance that this episode ends in success. Robot D: world model, then judge. Robot E: judge sees the look and the moves, no imagined future.
*Calibrated* means: when it says 70%, it happens in about 70% of the cases. *Ranking* means: the better one gets the higher number. A judge can be calibrated and still rank badly inside one moment.
That is what we found: 0.95 for good against bad situations, but only 56% right pairs among 8 suggestions of the same moment (few moments, uncertain).

**Where.** `tba/imagine.py:55-64`, choosing: `tba/imagine.py:81-90` and `tba/rollout.py:57-58`. Training on real and imagined looks: `scripts/step5_train.py:132-139`. Calibration error: lines 168-169. Ranking test: `scripts/step5_rank.py`.

**Small example.** Judge says 0.8, 0.6, 0.3; what happened: 1, 0, 0. Brier score = (0.2² + 0.6² + 0.3²) / 3 = (0.04 + 0.36 + 0.09) / 3 = 0.16. Always saying 0.5 gives 0.25. Lower is better.
Calibration: 10 cases with "0.7", 6 successes: error 0.1.

**Change one thing.** Let the judge see only real looks (`scripts/step5_train.py:137`, `< 0.5` to `< 0.0`). Does the row "imagined look (robot D)" get worse?

**Interview.** (1) Why must validation scenes be other scenes, not other episodes of the same scene? (2) Why is 0.95 here less impressive than it sounds? (Late in an episode everybody sees how it ends.)

---
## 6. Fair comparison at equal time, and a world that does not wait
**Idea.** "Eight suggestions beat one" is not a fair sentence when eight need more time. We measure milliseconds on one laptop and give robot B the same time per step, spent on looking more often.
Then we go further: while the robot thinks, the world moves. The new movement comes K steps late. Its first K moves belong to the past, so we skip them; meanwhile the arm finishes the old movement.
Longer thinking = older picture, and more moves done without looking. Our result (`results/step7_final7.png`): no difference shown up to 300 ms, but at 600 ms (D) against 400 ms (B) robot D loses 11 to 27 points, even when the object stands still.

**Where.** Times: `results/step6_time.csv`, `scripts/step6_time.py`. Robots: `tba/rollout.py:18-24`. Delay: `tba/moving.py:30-73`, D imagines the rest of the old movement first (`tba/moving.py:14-27`). Moving object: `tba/sim.py:65-80`.

**Small example.** D: 278.9 ms every 10 steps = 27.9 ms per step. B: 194.4 ms per look, so it may look every 194.4 / 27.9 = 7.0 steps.
Delay: D thinks 279 ms = 5.6 steps, so K = 6 (300 ms). Object at 2 cm/s: it has moved 0.6 cm when the new movement starts, and 1.2 cm when that movement ends.

**Change one thing.** In `tba/moving.py:63` do not skip the late moves: `new[j, best[j], :K]` in place of `[K:2 * K]`. What happens to the arm, and at which K is it worst?

**Interview.** (1) Why measure ms and not the number of network calls? (2) Your faster computer needs 100 ms instead of 279 ms. Which robot gains more, and why?

---
## 7. Reinforcement learning: reward, value, SAC
**Idea.** No teacher, only a *reward*: 1 when the task is solved, else 0. *Value* (Q) = how much reward we expect from here. *SAC* learns an actor (what to do) and two critics (how good is it), and pays the actor a small bonus
for staying random (*entropy*), so it keeps trying. Here SmolVLA is frozen. The agent only chooses the starting noise (idea: DSRL, [Wagenmaker et al. 2025](https://arxiv.org/abs/2506.15799)).

**Where.** `tba/sac.py:46-53` actor, `59-74` one update, line 63 the target. Reward and data: `scripts/step8_rl.py:56-66`. Curves: `results/step8_rl_curves.png`.

**Small example.** Discount 0.98. Success at look 5: value at look 1 = 0.98 x 0.98 x 0.98 x 0.98 = 0.92. Earlier success is worth more.
Target for one look without reward: critics say 0.70 and 0.60, take the careful one, 0.60. Target = 0 + 0.98 x 0.60 = 0.59.
(Normal SAC also adds the entropy bonus to the target. We left it out, so Q stays a chance of success.)

**What went wrong first.** The critic learns from its own guesses. If it guesses too high for a noise it never tried, the actor goes there and the next target is too high again. In run 1 the value grew to 326 (the reward is at most 1) and success fell to 0%.
Run 2 cuts the target to 0..1 and keeps the actor closer to normal noise: no collapse. Its best test was 26 of 30 (87%), but on fresh starts it got 75%. The best of 12 noisy tests is partly luck, see lesson 8.

**Change one thing.** `tba/sac.py:14`: `SCALE = 1.0`. The agent may only choose small noise. Does it learn faster, and is its best result lower?

**Interview.** (1) Why two critics and the smaller value? (2) Why is it easier to learn the noise than the weights of SmolVLA?

---
## 8. Intervals and luck
**Idea.** 250 tests are a sample. Another 250 would give another number. A 95% interval shows how far luck can move it. *Paired*: all robots get the same starts and the same noise, so we compare start by start.
If the interval of a difference contains 0, we say "we could not show a difference", never "they are equal". And: whoever picks the best of 8 on some tries must score it on new tries, because the winner was also lucky.

**Where.** `tba/stats.py:5-26`. Paired differences: `scripts/step6_report.py:24-30`. Fresh tries: `scripts/step4_ceiling.py:22-36`. The rule before the run: `EXPECTED.md`.

**Small example (our real numbers).** D won 46 starts that B lost, B won 43 that D lost, 161 were the same. D - B = 3 / 250 = +1.2 points.
Spread of one difference: about √(89 / 250) = 0.60. Divided by √250 = 15.8: 0.038. Interval = 1.2 ± 1.96 x 3.8 = about -6 to +9. It contains 0.
Luck of the winner: in step 4 the gain looked like +9 points on the same tries and was +3.8 on fresh ones.

**Change one thing.** In `scripts/step6_report.py`, before line 19, use only 50 random starts (`x = x.sample(50, random_state=0)`). How wide is the interval now? (Guess: √5 = 2.2 times wider.)

**Interview.** (1) Why does pairing help, and when does it not? (2) You test 5 tasks and one shows +20 points. Why do you not report only that one?
