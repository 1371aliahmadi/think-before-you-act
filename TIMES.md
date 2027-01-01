# Times

GPU memory is the highest total of the whole GPU, desktop included, sampled every 2 s.

| step | machine | start | end | minutes | highest GPU memory | note |
|---|---|---|---|---|---|---|
| 0 | laptop | 2026-12-31 11:49 | 2026-12-31 11:55 | 6 | not sampled (no GPU use) | prior work, env, repo |
| 1 | laptop | 2026-12-31 11:55 | 2026-12-31 12:10 | 15 | 5581 MiB | wrappers, tests, speed check. A first try with 8 simulators ran out of GPU memory; 5 is safe |
| 2 | laptop | 2026-12-31 12:10 | 2026-12-31 13:33 | 83 | 4973 MiB | 40 tasks screened twice, 8 confirmed, 2,000 starts checked. The first screening went to 7750 MiB for a moment and was stopped by our own guard |
| 4 | laptop | 2026-12-31 13:40 | 2026-12-31 13:55 | 16 | 4786 MiB | 100 runs to reach the moments, 720 tries |
| 5a | laptop | 2026-12-31 13:55 | 2026-12-31 15:10 | 74 | 5057 MiB | 1,000 practice episodes |
| 5b | laptop | 2026-12-31 15:10 | 2026-12-31 15:21 | 11 | 4001 MiB | world model and judges |
| 6a | laptop | 2026-12-31 15:24 | 2026-12-31 15:31 | 7 | 2734 MiB | thinking time of the five robots |
| 6b | laptop | 2026-12-31 15:31 | 2026-12-31 17:09 | 98 | 5095 MiB | the experiment, 1,250 tests, 4 simulators |
| 7a | laptop | 2026-12-31 17:14 | 2026-12-31 18:07 | 53 | 4778 MiB | 600 tuning runs of the plain robot; PyTorch aborted once (its own memory manager), finished blocks were kept |
| 7b | laptop | 2026-12-31 18:09 | 2026-12-31 22:52 | 283 | 5356 MiB | the map, 1,800 tests; stopped once for 20 minutes to test the offline jobs (one unfinished block was done again) |
| 3 | laptop | 2026-12-31 22:52 | 2026-12-31 23:21 | 29 | 1992 MiB | ACT training, 20,000 steps |
| 3 | laptop | 2026-12-31 23:21 | 2027-01-01 00:50 | 88 | 3268 MiB | SmolVLA training, 20,000 steps |
| 3 | laptop | 2027-01-01 00:50 | 2027-01-01 00:51 | 2 | 4375 MiB | 50 tests for each model (ACT was tested at 23:21) |
| 8a | laptop | 2027-01-01 00:51 | 2027-01-01 02:37 | 106 | 7325 MiB | SAC run 1: failed, and stopped by our memory guard (limit 7300) |
| 8b | laptop | 2027-01-01 02:37 | 2027-01-01 03:06 | 30 | 5062 MiB | LoRA on successes of D |
| 8b | laptop | 2027-01-01 03:06 | 2027-01-01 03:22 | 16 | 4788 MiB | LoRA on successes of A |
| 7d | laptop | 2027-01-01 03:34 | 2027-01-01 04:29 | 55 | 5090 MiB | why D loses, 720 tests (a first try stopped after 4 minutes: bug in our code) |
| 8a | laptop | 2027-01-01 04:29 | 2027-01-01 06:29 | 120 | 4872 MiB | SAC run 2 |
| 8c | laptop | 2027-01-01 06:29 | 2027-01-01 06:53 | 24 | 5706 MiB | final comparison of step 8, 600 tests |
| 3 | Kaggle | 2026-12-31 13:09 | not used | over 330 | not known | same training on two T4; dropped after 5.5 hours without a result, later cancelled |

## Measured in step 1 (laptop, RTX 4060, `results/step1_times.csv`, median of 60)
| Work | ms |
|---|---|
| look only (image, sentence, state) | 38.0 |
| 1 suggestion, look included (robots A, B) | 189.1 |
| 8 suggestions, look included (robot C) | 283.7 |
| 8 suggestions + world model + judge (robot D) | 286.6 |
| 8 suggestions + direct judge (robot E) | 285.9 |

World model (5.2 million weights) and judge (3.4 million) had random weights here: speed only.
Equal time: D needs 286.6 ms every 10 steps = 28.7 ms per step, so B may look every 189.1 / 28.7 = 6.6 steps.
One simulator needs about 660 MiB of GPU memory. One episode of robot A: 4.6 s with 1 simulator, 2.0 s with 5.

## New estimate for the whole plan
| Work | Plan, before | Now, from the measured speed |
|---|---|---|
| 5 robots x 250 tests | 2-7 h | about 1-2 h |
| Ceiling test, 720 short tries | 1-4 h | under 1 h |
| 1,000 practice episodes | 2-6 h | about 1 h |
| Map, 1,800 tests | 3-10 h | about 2-3 h |
| Training of ACT and SmolVLA | 3 h | 3 h, not measured again yet |
| World model and judge | 1-4 h | not measured yet |
| Part 4 | at most 8 h | at most 8 h |

Together far below the limit of 45 GPU hours, so no STOP. Failed episodes last longer than successful ones, so harder tasks will take more time.
