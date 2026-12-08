## Purpose
I created this simulation to expose myself to how robotics companies use simulation data for making hardware decisions. An important topic of debate among hardware engineers at robotics companies is often what end-effector to use for what application. To answer this without simulation would require incredible monetary and time investment, which isn't possible for quickly growing startups dialed in on moving to production quickly.

This is the type of question which simulation can help answer. You can run hundreds of scenarios on hundreds of object geomtry in minutes. I chose to run this pick-and-place simulation in MuJoCo because for soft objects such as packaged sweaters and bubble wrapped items it's unrealistic to have a simulation treat the object as a rigid body. That is not how the object would behave in reality during contact with an end-effector, thus the simulation should mimic reality as closely as possible. The phyiscs engine behind MuJuCo considers this deformation and accounts for it. Moreover, the software doesn't require any GPU to run simulation which made it viable for me as a project on a laptop without a dGPU. 

## Plan
The simulation will compare two different end-effectors against many differnt objects with the goal of lifting and placing the object from point A to B along a fixed path. The fixed path ensured that the comparison was isolated to the performance of the end-effector and helped remove external influences. It's important to note that the distance the two tools went down to pick up the object was dynamic and a function of the object height itself. Without this there would be many undesireable interferences between the connecting geometry of the tool and the object, which wouldn't happen for a robot trained against a RL model. It's a small logic implementation that control another variable. 

The simulation has the end-effector(tool) pick and place the same object many times given randomized starting positions. The objects would be randomized to start at different locations from the ideal center-point of the tool, rotations, have different masses and moments of inertia's. The randomization were controlled with a "seed" variable which would allow me to replicate the trial again with the same object conditions. The pertabation for the object with a given seed was the same for both tools so that solely the tool performance is compared. 

## Results
Each tool picked and placed each of the 24 objects (9 rigid, 15 soft) 20 times, using seeds 0 to 19, for 960 trials in total. Every trial added small random changes to the object: its start position moved up to 3 mm in x and y, it was turned up to 10°, its mass was scaled by 0.8 to 1.2 and the friction was scaled by 0.7 to 1.0. I can easily modify these parameters to redefine what "pass" means.

Overall the fingers passed 210 of 480 trials (44%) and suction passed 115 of 480 (24%). On the rigid objects the fingers passed 145 of 180 (81%) and suction 92 of 180 (51%). On the soft objects the fingers passed 65 of 300 (22%) and suction 23 of 300 (8%). The 95% range is the Wilson confidence interval, which is the range the true pass rate most likely falls in. It matters because 20 passes out of 20 doesn't prove the tool never fails. It only shows the pass rate is at least about 84%. The full per-object results are in the [Index](#index) at the end.

Suction did well on five objects: the cube, the flat bottle, the candy box, the Lego figure 
and the sponge. For the sponge in particular the cups held a full 60 kPa in all 20 trials 
while the fingers crushed it every time. On the pill bottle, the dino toy and the mug the cups
read 0 kPa for the whole trial and the object moved less than 1 mm, meaning they never 
sealed. Because both tools got the same random changes for the same seed, I could compare them
trial by trial: on the rigid objects the fingers passed and suction failed in 61 trials, and 
the reverse happened only 8 times, so the gap comes from the tool and not from luckier 
starting conditions. The fingers outperformed on the pill bottle, the dino toy, the tall 
bottle, the rubber ball, the squeeze bottle and both water bottles. Neither tool could pick up the bags, the poly tube, the bubble mailer, the rice
bag, the slipper, the foam ball or the soft play ball.
### Limits
- 20 trials per object and tool, on 24 objects. That is enough to show the big differences above, but not to separate tool performance on objects that are close, like on the bottles.
- Each tool gets the object turned to suit it. For example, the lego figure is 21 mm wide between the fingers but 95 mm long under the suction cups. The random changes are added on top of that starting pose. A setup where objects arrive turned the wrong way for one tool would be a different test. The turned lego figure is demonstrated in the videos below.
  <p align="center">
    <img src="results/videos/finger_lego_figure.gif" width="340" alt="Finger gripper picking the Lego figure">
    <img src="results/videos/suction_lego_figure.gif" width="340" alt="Suction gripper successfully moving Lego figure">
  </p>
- The path is fixed with no robot arm, so arm error isn't included.
- The placement check measures distance from the target, so a start offset of up to 3 mm counts against the 10 mm tolerance. This can matter here: three of the finger tall_bottle failures were only 10.3 to 10.8 mm off target, so they may count as failures only because of where the bottle started.

### How to reproduce
```
python src/run_batch.py --n 20 --seed 0 --out results/robust.csv
python src/summarize.py results/robust.csv
```
To watch any single trial again, use its seed, for example:
`python src/run_batch.py --objects dino_toy --tools suction --seed 7 --show`

## Index 

#### Rigid objects
| Object | Finger (95% range) | Suction (95% range) | Most common failure |
|---|---|---|---|
| cube | 18/20 (70–97%) | 20/20 (84–100%) | finger: EXCESS_ROTATION (2) |
| flat_bottle | 19/20 (76–99%) | 20/20 (84–100%) | finger: EXCESS_ROTATION (1) |
| candy_box | 20/20 (84–100%) | 20/20 (84–100%) | none |
| lego_figure | 19/20 (76–99%) | 20/20 (84–100%) | finger: SLIP_OR_DROP (1) |
| tall_bottle | 16/20 (58–92%) | 6/20 (15–52%) | finger: FAILED_RELEASE (3), suction: INSUFFICIENT_LIFT (13) |
| pill_bottle | 20/20 (84–100%) | 0/20 (0–16%) | suction: INSUFFICIENT_LIFT (20) |
| dino_toy | 20/20 (84–100%) | 0/20 (0–16%) | suction: INSUFFICIENT_LIFT (20) |
| ink_box | 8/20 (22–61%) | 6/20 (15–52%) | finger: INSUFFICIENT_LIFT (9), suction: FAILED_RELEASE (8) |
| mug | 5/20 (11–47%) | 0/20 (0–16%) | finger: FAILED_RELEASE (10), suction: INSUFFICIENT_LIFT (20) |

#### Soft objects
| Object | Finger (95% range) | Suction (95% range) | Most common failure |
|---|---|---|---|
| sponge | 0/20 (0–16%) | 20/20 (84–100%) | finger: CRUSHED (20) |
| rubber_ball | 20/20 (84–100%) | 0/20 (0–16%) | suction: INSUFFICIENT_LIFT (20) |
| water_bottle_1l | 18/20 (70–97%) | 0/20 (0–16%) | finger: FAILED_RELEASE (1), suction: INSUFFICIENT_LIFT (20) |
| squeeze_bottle | 14/20 (48–85%) | 3/20 (5–36%) | finger: FAILED_RELEASE (6), suction: CUP_LOSS_OR_DROP (11) |
| water_bottle_500ml | 12/20 (39–78%) | 0/20 (0–16%) | finger: FAILED_RELEASE (3), suction: INSUFFICIENT_LIFT (20) |
| foam_ball | 1/20 (1–24%) | 0/20 (0–16%) | finger: FAILED_RELEASE (19), suction: INSUFFICIENT_LIFT (20) |
| soft_play_ball | 0/20 (0–16%) | 0/20 (0–16%) | finger: FAILED_RELEASE (13), suction: CUP_LOSS_OR_DROP (12) |
| slipper | 0/20 (0–16%) | 0/20 (0–16%) | finger: INSUFFICIENT_LIFT (9), suction: INSUFFICIENT_LIFT (20) |
| rice_bag | 0/20 (0–16%) | 0/20 (0–16%) | both: INSUFFICIENT_LIFT (20) |
| polybag_small | 0/20 (0–16%) | 0/20 (0–16%) | finger: INSUFFICIENT_LIFT (20), suction: CUP_LOSS_OR_DROP (20) |
| polybag_medium | 0/20 (0–16%) | 0/20 (0–16%) | both: INSUFFICIENT_LIFT (20) |
| polybag_large | 0/20 (0–16%) | 0/20 (0–16%) | both: INSUFFICIENT_LIFT (20) |
| polybag_lumpy | 0/20 (0–16%) | 0/20 (0–16%) | both: INSUFFICIENT_LIFT (20) |
| poly_tube | 0/20 (0–16%) | 0/20 (0–16%) | both: INSUFFICIENT_LIFT (20) |
| bubble_mailer | 0/20 (0–16%) | 0/20 (0–16%) | finger: INSUFFICIENT_LIFT (20), suction: CUP_LOSS_OR_DROP (20) |