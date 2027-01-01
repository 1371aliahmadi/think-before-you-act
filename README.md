# Think before you act?

A robot has a little time to think. Should it **imagine** several movements and pick the best one, or just **look again** more often?
We compare both at the **same measured thinking time**, in simulation (LIBERO), with the small robot model SmolVLA. Then we let the world keep moving while the robot thinks.

A learning project, built with AI assistance. Simulation only.

**Answer in two lines**
- The world waits: we could not show a difference (60.0% against 58.8%).
- The world does not wait: when thinking is slow, looking again is better. Imagining loses 11 to 27 points.

![Robots A, B and D on one start](results/robots.gif)

*One start, chosen before we saw the film. One film proves nothing; the table does.*

## The five robots
All use the same frozen SmolVLA. Imagining: 8 suggestions from one look, a small world model predicts what the robot will see after 10 steps, a judge says how likely success is.

| Robot | What it does |
|---|---|
| A plain | 1 suggestion, looks every 10 steps |
| B looks again | 1 suggestion, looks every 7 steps: same time per step as D |
| C dice | 8 suggestions, random pick |
| D imagines | 8 suggestions, world model and judge pick |
| E judges only | 8 suggestions, a judge picks without imagining |

## Result 1: the world waits
5 tasks x 50 starts, the same 250 starts for every robot. Time measured on one laptop (RTX 4060).

| Robot | Success | 95% interval | ms per look | ms per step |
|---|---|---|---|---|
| A plain | 56.4% | 50 to 62 | 194 | 19.4 |
| B looks again | 58.8% | 53 to 65 | 194 | 27.8 |
| C dice | 56.4% | 50 to 62 | 277 | 27.7 |
| D imagines | 60.0% | 54 to 66 | 279 | 27.9 |
| E judges only | 53.6% | 47 to 60 | 278 | 27.8 |

**D - B = +1.2 points, 95% interval -6.0 to 8.4.** This does not mean they are equal: 250 tests can show a difference of about 12 points, not 5.

Why so little? Even the best of 8 suggestions is only 3.8 points better than a random one (one choice, tested on fresh tries), and our judge can hardly tell the 8 apart, although it knows good from bad situations well.

![Thinking time and success](results/step6_final6.png)

## Result 2: the world does not wait
The arm finishes its old movement while the robot thinks, and the object slides slowly. 1,800 tests, 100 per field and robot.

![Map](results/step7_final7.png)

- All fields together: D - B = **-6.6 points** (-11.4 to -1.7).
- From small to large thinking time, D - B changes by **-17.0 points** (-26.7 to -7.0).
- Speed of the object: no trend shown (+2.0, -4.7 to 8.7), and our speed test is weak, see limit 2.

The expected results and the rules were written down and committed before each final run (`EXPECTED.md`).

**Why does D lose when thinking is slow?** A check added after we saw the map, so only a hint: object at rest, two tasks, 180 tests per robot. The delay alone (A with D's 12 steps, against B with 8) costs 13.3 points (2.2 to 24.4). Picking does not win it back: D - A = -2.8 (-10.6 to 4.4).

## Also in this project
- ACT and our own fine-tuned SmolVLA on one easy task: both 48 of 50. Too easy to compare them.
- Can the robot learn from practice instead of thinking longer? One task, 50 new starts x 3 seeds. **No clear gain:**

| Robot A with | Success | Difference to A, 95% interval |
|---|---|---|
| nothing | 69.3% | |
| learned starting noise (SAC) | 74.7% | +5.3 (-7.3 to 16.7) |
| LoRA on successes of D | 63.3% | -6.0 (-14.7 to 2.0) |
| LoRA on successes of A | 65.3% | -4.0 (-10.0 to 2.0) |

The first SAC run failed: its values grew to 326 although the reward is at most 1. We fixed that and ran it once more ([curves](results/step8_rl_curves.png)).

## Three limits
1. **Small and simulated.** One robot model, one simulator, five tasks (two in the map). Nothing here was tested on a physical robot.
2. **Speed is mixed with place.** The object slides back and forth. At 4 cm/s it is back at its start when the gripper comes, at 2 cm/s it is 5 cm away. So we cannot say what speed alone does.
3. **Our imagination is small.** The world model (5.2 million weights) learned from 1,000 episodes in which nothing slid. A better one could change the answer. Suggestions 2 to 8 also start from larger noise.

## Prior work
We did not find this comparison in our search (2026-12-31). That is no proof. Close work:
[DREAM-Chunk](https://arxiv.org/abs/2606.18589) (suggestions and a world model, also with moving objects),
[Verify, Act, Distill](https://arxiv.org/abs/2610.14885) (judge or world model picks),
[Refinement vs Replanning](https://arxiv.org/abs/2611.19034) (more steps or more looks),
[VLALagBench](https://arxiv.org/abs/2611.03103) (delay and object speed),
[LIBERO-Belt](https://arxiv.org/abs/2612.25945) (moving objects and measured delay). More in `PRIOR_WORK.md`.

Built on [LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and robosuite (MIT), and the model `HuggingFaceVLA/smolvla_libero`.
World model, judges, picking and evaluation are our own code in `tba/`.

## Run it
```
. ./env.sh
$PY -m pytest tests                      # checks
$PY scripts/step6_run.py final6          # the five robots
$PY scripts/step7_run.py final7          # the map
```
Versions: `requirements.txt`. Raw results: `results/*.csv`. Times and memory: `TIMES.md`. Diary: `PROGRESS.md`. Lessons: `LEARN.md`.
