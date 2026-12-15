# Final evaluation: SAC vs scripted IK, stage 2

n = 100 panel poses per kind (eval seeds in `eval_seeds.json`), the same for both methods; 95% Wilson intervals; 1 training seed per kind (spread between training runs not measured). Deterministic SAC policy. Time: median [IQR] over successful episodes.

| Kind | SAC | Scripted IK | McNemar (SAC only / IK only, p) | Time SAC | Time IK | Touched panel SAC / IK | Disturbed others SAC / IK |
|---|---|---|---|---|---|---|---|
| Rotary | 100% [96–100] | 25% [18–34] | 75 / 0, p = 5.3e-23 | 1.62 s [1.44–1.76] | 5.48 s [4.48–6.96] | 8% [4–15] / 65% [55–74] | 0% [0–4] / 0% [0–4] |
| Toggle | 100% [96–100] | 49% [39–59] | 51 / 0, p = 8.9e-16 | 1.50 s [1.36–1.69] | 4.80 s [3.60–5.56] | 2% [1–7] / 44% [35–54] | 0% [0–4] / 0% [0–4] |
| Breaker | 55% [45–64] | 35% [26–45] | 33 / 13, p = 0.0045 | 2.68 s [2.26–3.56] | 4.24 s [3.54–5.18] | 59% [49–68] / 68% [58–76] | 21% [14–30] / 29% [21–39] |

Success by the direction the target handle moves (start -> goal):

| Kind | SAC up | SAC down | Scripted IK up | Scripted IK down |
|---|---|---|---|---|
| Rotary | 100% [94–100] (58/58) | 100% [92–100] (42/42) | 38% [27–51] (22/58) | 7% [2–19] (3/42) |
| Toggle | 100% [93–100] (53/53) | 100% [92–100] (47/47) | 38% [26–51] (20/53) | 62% [47–74] (29/47) |
| Breaker | 98% [91–100] (55/56) | 0% [0–8] (0/44) | 41% [29–54] (23/56) | 27% [16–42] (12/44) |
