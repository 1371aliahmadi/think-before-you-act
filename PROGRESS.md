# Progress

## Step 0, prior work (done 2026-12-31)
- **Works:** the env `thinkact`, the Kaggle login (30 free GPU hours left this week) and the private repo. We found nobody who did question 1 or 2.
- **Does not work:** Semantic Scholar refused the search. The ego2libero link in the plan is dead, so we do not use its numbers.
- **Next:** step 1, run SmolVLA in LIBERO on the laptop and measure times.

## Step 1, does it run? (done 2026-12-31)
- **Works:** LIBERO and SmolVLA run without a screen. Our SmolVLA code gives exactly the same numbers as LeRobot. A saved simulator state continues exactly as before. 20 of 20 successes on LIBERO-Object task 0.
- **Does not work:** 8 simulators at once need too much GPU memory, so we use 5. Task 0 is much too easy for our question.
- **Next:** step 2, find 5 tasks with room (30 to 80% success) and fix all start positions.
