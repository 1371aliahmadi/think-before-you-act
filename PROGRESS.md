# Progress

## Step 0, prior work (done 2026-12-31)
- **Works:** the env `thinkact`, the Kaggle login (30 free GPU hours left this week) and the private repo. We found nobody who did question 1 or 2.
- **Does not work:** Semantic Scholar refused the search. The ego2libero link in the plan is dead, so we do not use its numbers.
- **Next:** step 1, run SmolVLA in LIBERO on the laptop and measure times.

## Step 1, does it run? (done 2026-12-31)
- **Works:** LIBERO and SmolVLA run without a screen. Our SmolVLA code gives exactly the same numbers as LeRobot. A saved simulator state continues exactly as before. 20 of 20 successes on LIBERO-Object task 0.
- **Does not work:** 8 simulators at once need too much GPU memory, so we use 5. Task 0 is much too easy for our question.
- **Next:** step 2, find 5 tasks with room (30 to 80% success) and fix all start positions.

## Step 2, tasks and start positions (done 2026-12-31)
- **Works:** we tested robot A on all 40 LIBERO tasks. On many tasks it is too good, so we move the object by 0 to 5 cm. A rule, fixed before the last run, chose 5 tasks where robot A reaches 50 to 60% (30 practice starts each). All start positions are fixed in `results/starts.csv`: practice, tuning and three final sets, no scene in two sets. The final sets have not been run.
- **Does not work:** Kaggle needs about 40 s for one simulated episode, the laptop 2 s. So Kaggle only trains models, and all simulation runs on the laptop. One public data set has a wrong index; we use `lerobot/libero`, where we checked all 1,693 demonstrations.
- **Next:** step 3 trains on Kaggle now; at the same time step 4, the ceiling test, runs on the laptop.

## Step 4, can picking help at all? (done 2026-12-31)
- **Works:** yes, a little. At 30 random moments, the best of 8 suggestions (chosen on 2 tries, scored on a fresh 3rd try) reaches 63.6%, a random one 59.9%. Gain: 3.8 points, 95% interval 0.8 to 7.3. This is for ONE choice in an episode; a robot chooses about 20 times.
- **Does not work:** at 20 of 30 moments all 8 suggestions end equally often in success. Choosing cannot help there. If we score on the same tries, the gain looks like 9 points: that is mostly luck.
- **Next:** step 5, practice episodes, then the world model and the judges.

## Step 5, world model and judges (done 2026-12-31)
- **Works:** 1,000 practice episodes (A 54%, C 50% success). On scenes it never saw, the world model is better than "nothing changes" (image error 0.22 against 0.36) and gets worse with shuffled actions (0.31), so it uses the actions. The judges know good from bad situations and are well calibrated (error about 0.03).
- **Does not work:** the judges hardly know which of the 8 suggestions of ONE moment is better. For D 56% of the pairs are right, for E 36% (50% = guessing). Part of the high 0.95 is easy: late in an episode everybody can see how it goes.
- **Next:** step 6, the experiment. Expected result and rule are in `EXPECTED.md`, committed before the run.

## Step 6, the experiment (done 2026-12-31)
- **Works:** 1,250 tests, same 250 starts for all five robots. D (imagines) 60.0%, B (looks again) 58.8%, A 56.4%, C 56.4%, E 53.6%. D and B think the same time per step (27.9 and 27.8 ms).
- **Does not work:** D - B is +1.2 points, 95% interval -6.0 to 8.4. By our rule: **we could not show a difference.** That does not mean they are equal. No other pair is clearly different either. By task D - B goes from -18 (goal 6) to +20 points (object 7); that is 50 tests per task, so mostly luck is possible.
- **Next:** step 7, the world keeps moving while the robot thinks.

## Step 7, the world does not wait (done 2026-12-31, written up 2027-01-01)
- **Works:** 1,800 tests, no crash. **Looking again (B) beats imagining (D) when thinking is slow.** Over all fields D - B = -6.6 points (95% interval -11.4 to -1.7). Trend from small to large thinking time: -17.0 points (-26.7 to -7.0). With small and middle thinking time we could not show a difference (-4 to +1 points per field); with large thinking time D loses 11 to 27 points.
- **Does not work:** the speed axis is not clean. The object slides back and forth over 5 cm, so at 4 cm/s it is back at its start after 2.5 s, about when the gripper comes; at 2 cm/s it is then 5 cm away. Both robots are worst at 2 cm/s, and the reason is probably this and not the speed (`scripts/step7_position.py`). The speed trend (+2.0, -4.7 to 8.7) shows nothing. Our expected map was right about the direction with thinking time and wrong about speed; the drop came at the large time only and was bigger than expected.
- **Next:** find out if D loses at large thinking time because of the longer delay or because of its choices (extra check on tuning starts). Then step 8 and the README.

## Step 3, ACT and our own fine-tuned SmolVLA (done 2027-01-01, on the laptop)
- **Works:** both were trained for 20,000 steps on the 49 demonstrations of "put the bowl on the plate". ACT 48 of 50, SmolVLA 48 of 50 (96%, interval 87 to 99% for each). Same 50 starts. Training: ACT 29 minutes, SmolVLA 88 minutes.
- **Does not work:** the task is too easy to compare them. Each model fails on 2 starts, and not on the same ones. This says nothing about other tasks. The Kaggle training was dropped.
- **Next:** step 8.

## Offline run (prepared 2026-12-31 19:00)
- **Works:** all GPU jobs that are left run without internet with `./run_offline.sh start` (also `status` and `stop`). Every script was tried in a short form first. Finished jobs are skipped, half finished ones continue.
- **Changed:** no more Kaggle. ACT and SmolVLA (step 3) are now trained on the laptop: same task, demonstrations and options as in the Kaggle job.
- **Next:** when the run is over: write up steps 7, 3 and 8, then the README.

## Step 7, extra check (done 2027-01-01)
- **Works:** 720 tests, object at rest, large thinking time. B (8 steps per look) 42.8%, A with D's 12 steps 29.4%, C 22.8%, D 26.7%. The longer delay alone costs 13.3 points (95% interval 2.2 to 24.4). Picking does not win it back: D - A = -2.8 (-10.6 to 4.4).
- **Does not work:** we added this check after seeing the map and ran it on tuning starts, so it is only a hint. The first try crashed: two simulators ended together with one start left. The map did not have this problem (it would have crashed too).

## Step 8, learning from practice (done 2027-01-01, about 5 of 8 GPU hours)
- **Works:** the second SAC run did not collapse. Final test, 50 starts x 3 seeds: A 69.3%, A with learned noise 74.7%, A with LoRA from D 63.3%, A with LoRA from A 65.3%.
- **Does not work:** no clear gain. Learned noise - A = +5.3 points (-7.3 to 16.7). LoRA from D -6.0 (-14.7 to 2.0), LoRA from A -4.0 (-10.0 to 2.0). The LoRA loss went down, but success did not go up. SAC run 1 failed: values grew to 326 although the reward is at most 1, and success fell to 0%. Curves: `results/step8_rl_curves.png`.
- **Also:** the SAC agent was chosen by its best tuning test, 87%. On the final starts it got 75%. The best of many tests looks better than it is.

## Step 9, README and lessons (done 2027-01-01)
- **Works:** README, one film with A, B and D, 8 lessons in `LEARN.md`, versions in `requirements.txt`. The repo is private.
- **Next:** nothing is open. Before making the repo public, search the literature again. Good follow-ups: a clean speed test (object always at the same place when the gripper comes) and a world model that has seen sliding objects.
