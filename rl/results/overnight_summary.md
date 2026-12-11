# Overnight training summary

Finished 2026-12-11 06:30. Action mode: cartesian. Evaluation on stage 2 of each kind (60 episodes, randomized panel pose).

| Kind | Last stage trained | RL success | Scripted IK success | RL touches panel | RL disturbs others | RL mean action change | RL TCP speed p95 | RL mean TCP velocity change |
|---|---|---|---|---|---|---|---|---|
| breaker | 2 | 0.48 | 0.42 | 0.43 | 0.20 | 0.095 | 0.16 m/s | 0.025 m/s |
| rotary | 2 | 1.00 | 0.20 | 0.03 | 0.00 | 0.115 | 0.23 m/s | 0.035 m/s |
| toggle | 2 | 1.00 | 0.53 | 0.03 | 0.00 | 0.151 | 0.22 m/s | 0.040 m/s |

Peak motor torque of the RL policies (median over episodes / max), N*m:

| Joint | Limit | breaker | rotary | toggle |
|---|---|---|---|---|
| arm_mount_base_joint | 48 | 3.3 / 30.0 | 16.7 / 27.0 | 15.1 / 23.9 |
| arm_base_shoulder_joint | 48 | 12.7 / 40.1 | 17.7 / 20.6 | 14.1 / 27.9 |
| arm_shoulder_forearm_joint | 48 | 12.9 / 36.8 | 13.5 / 18.1 | 12.4 / 28.8 |
| arm_forearm_wrist_1_joint | 18 | 3.0 / 10.6 | 6.4 / 10.8 | 4.7 / 6.2 |
| arm_wrist_1_wrist_2_joint | 18 | 1.7 / 15.2 | 6.8 / 9.8 | 5.2 / 8.4 |
| arm_wrist_2_end_effector_joint | 18 | 1.1 / 13.0 | 0.9 / 1.3 | 1.1 / 1.7 |

Eval success during this run's training (env steps: success rate). Toggle and rotary continued from last night's
stage-2 models, the breaker from last night's best breaker model (trained from the toggle model):

- toggle s2: 2420k: 0.07, 2620k: 1.00, 2820k: 1.00, 3020k: 1.00, 3220k: 1.00, 3420k: 1.00, 3620k: 1.00, 3820k: 1.00, 4020k: 1.00, 4220k: 1.00, 4420k: 1.00
- rotary s2: 2840k: 0.00, 3040k: 1.00, 3240k: 1.00, 3440k: 1.00, 3640k: 1.00, 3840k: 1.00, 4040k: 1.00, 4240k: 1.00, 4440k: 1.00, 4640k: 1.00, 4840k: 1.00
- breaker s1: 2040k: 0.00, 2100k: 0.00, 2160k: 0.13, 2220k: 0.00, 2280k: 0.30, 2340k: 0.30, 2400k: 0.37, 2460k: 0.40, 2520k: 0.30, 2580k: 0.53, 2640k: 0.57, 2700k: 0.40
- breaker s2: 2560k: 0.17, 2680k: 0.10, 2800k: 0.33, 2920k: 0.20, 3040k: 0.27, 3160k: 0.33, 3280k: 0.47, 3400k: 0.23, 3520k: 0.53, 3640k: 0.57, 3760k: 0.60
- breaker s2, second run (straight to stage 2, 4 envs): 2040k: 0.00, 2120k: 0.03, 2200k: 0.10, 2280k: 0.10, 2360k: 0.20, 2440k: 0.30, 2520k: 0.33, 2600k: 0.27, 2680k: 0.27, 2760k: 0.50, 2840k: 0.47

The second breaker run reaches 0.50 on the same 60-episode evaluation (0.48 for the main one).

## Showcase

`results/showcase_rotary.mp4`: panel_main_switch_2_joint, mean action change 0.081
