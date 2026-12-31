# Prior work (checked 2026-12-31)

**Question 1:** with the same measured thinking time, does imagining (8 suggestions, world model, judge) beat looking again more often?
**Question 2:** does the answer change when the world keeps moving while the robot thinks?

**Result: we did not find either comparison in our search (2026-12-31).** This is not a proof. We never write "novel" or "first".

How we searched: general web search (5 queries), OpenAlex (101 titles read as titles), GitHub search. We downloaded 20 papers and
searched their text for the parts that matter here; we did not read them in full. Semantic Scholar refused our request (rate limit).
Google Scholar and theses were not searched.

## Closest work
| Paper | What it compares | Why it is not our question |
|---|---|---|
| [ThinkTime-Bench, 2612.48092](https://arxiv.org/abs/2612.48092) | Language-model planners that think or not, while the clock runs. Within 60 s, deciding at once wins | Closest to question 2, but it chooses scripted skills. No world model, no action candidates |
| [Refinement vs Replanning, 2611.19034](https://arxiv.org/abs/2611.19034) | SmolVLA on LIBERO: more denoising steps or more looks, under a compute limit | No candidates, no world model; cost is counted arithmetic, not time |
| [Planning Limits, 2609.39235](https://arxiv.org/abs/2609.39235) | 8 candidates plus world model: 65 -> 77%; also against a baseline with the same number of looks (63.8%) | Equal looks, not equal time |
| [CheckVLA, 2607.26789](https://arxiv.org/abs/2607.26789) | World model decides when to look again, 36.1 vs 27.6% for periodic looks | Equal number of calls, no choice among candidates |
| [Verify, Act, Distill, 2610.14885](https://arxiv.org/abs/2610.14885) | 8 candidates, judge or world model: 54.1 -> 76.4% (judge) or 71.7% (world model) | Counts calls, not time |
| [LIBERO-Belt, 2612.25945](https://arxiv.org/abs/2612.25945) | Moving objects in LIBERO, each policy pays for its measured delay | Compares policies, not imagining with looking |
| [Scaling Gain Estimator, 2612.02941](https://arxiv.org/abs/2612.02941) | Learns when several candidates are worth the compute | No comparison with more looks at equal time |
| [What Makes a VLA Reactive, 2611.15491](https://arxiv.org/abs/2611.15491) | Ways to execute with moving objects | No candidates |
| [WM4VLA, 2612.17132](https://arxiv.org/abs/2612.17132) | World model predicts the image at execution time, moving objects | Forecasts for one plan, does not choose among candidates |

## Second search (2026-12-31, before the conclusions of step 7)
2 web searches on the question, 3 on single papers, OpenAlex (111 titles read as titles). 7 papers downloaded and searched for the parts that matter, not read in full;
of VeriVLA we read only the abstract. **We still did not find either comparison.** The closest new ones:

| Paper | What it does | Why it is not our question |
|---|---|---|
| [DREAM-Chunk, 2606.18589](https://arxiv.org/abs/2606.18589) | **Very close to question 2.** Many suggestions, a small world model picks among them while the robot moves; SmolVLA with a moving object 60 -> 80% (20 tries) | Tested at different numbers of steps between looks, but not against looking more often with the same measured time |
| [VLALagBench, 2611.03103](https://arxiv.org/abs/2611.03103) | Controlled delay x object speed for several policies | No suggestions, no world model |
| [ELASTIC, 2606.31132](https://arxiv.org/abs/2606.31132) | More denoising steps or more suggestions at matched compute | Looking more often is not one of the choices |
| [World-Value-Action, 2604.14732](https://arxiv.org/abs/2604.14732) | World model planning against best-of-N with matched compute | Not against more looks |
| [VeriVLA, 2610.21985](https://arxiv.org/abs/2610.21985) | World model ranks suggestions only at critical moments, +326 ms per use | Abstract names no comparison with more looks |
| [HDH, 2611.14834](https://arxiv.org/abs/2611.14834) | Small fast judge trained on the robot's own successes, four LIBERO-10 tasks | Like our robot E; accuracy against delay, no more looks |

For part 4: [smolvla-noise-rl](https://github.com/unichronic/smolvla-noise-rl) already trains a small SAC agent on the starting noise of a frozen
SmolVLA on LIBERO-Object: 62.5 -> 73.5% (200 episodes), and further training made it worse again. Our step 8a repeats this idea for learning.

## Corrections to the numbers in our plan
- DreamSteer: 23.75 -> 42.5% is right for choosing among policy suggestions only. With extra fixed movements added it reaches 66.25%.
- The ego2libero link in the plan does not open (404), so its numbers (73 -> 85%, 90%) are **not checked** and we do not use them.
- [smolvla-libero](https://github.com/exploreanand/smolvla-libero): 54% (every 10 steps) and 72% (every step) are from 100 episodes each, with wide intervals.
