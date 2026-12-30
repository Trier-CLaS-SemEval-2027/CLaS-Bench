# Dynamic multi-layer self-shutoff steering

## 1. Geometry at layer $l$

At layer $l$, the model represents each token as a vector $h_l \in \mathbb{R}^d$ ($d = 2048$ in `tiny-aya-global`, $d = 4096$ in `Llama-3.1-8B-Instruct`). Before running any steering, we average $h_l$ over 10 million CulturaX tokens per language to get one centroid $c_{\text{lang}, l} \in \mathbb{R}^d$ for each language.

For a source language $\text{src}$ and target language $\text{tgt}$, the difference vector $c_{\text{tgt}, l} - c_{\text{src}, l}$ gives two things: the Euclidean distance $g_l$ between the two centroids (the gap) and the unit direction $u_l$ pointing from source to target:

$$
g_l = \|c_{\mathrm{tgt}, l} - c_{\mathrm{src}, l}\|_2, \qquad u_l = \frac{c_{\mathrm{tgt}, l} - c_{\mathrm{src}, l}}{g_l}.
$$

Since $u_l$ has unit length, the dot product $p_l(x) = x \cdot u_l$ projects any vector $x$ onto the 1-D line from source to target. On that line, the two centroids sit at $p_{\mathrm{src}, l} = c_{\mathrm{src}, l} \cdot u_l$ and $p_{\mathrm{tgt}, l} = c_{\mathrm{tgt}, l} \cdot u_l$, exactly $g_l$ apart.

![Geometry at layer l: projecting a token vector onto the language axis](figures/geometry_projection.png)

## 2. Where $\tau = 1.6$ and $\kappa = 2.0$ come from

In [`full_run_T1andT2`](../../full_run_T1andT2/README.md), Christoph tested Vanilla DiffMean ($h_l \leftarrow h_l + 10 u_l$) across all 190 pairs and all 36 layers of `tiny-aya-global` (6,840 runs). Grouping those runs by the ratio $\alpha / g_l$ (fixed push divided by true centroid gap) shows a clear peak:

| Ratio $\alpha / g_l$ | Runs | `LFS` | `OR` | `LQ` | `LSS` | What happens |
|---|---:|---:|---:|---:|---:|---|
| $[0.0, 0.3)$ | 1,580 | 0.000 | 0.997 | 0.926 | 0.001 | Almost no effect |
| $[0.9, 1.2)$ | 755 | 0.884 | 0.975 | 0.951 | 0.910 | Too weak (misses target) |
| $[1.2, 1.5)$ | 1,179 | 0.940 | 0.975 | 0.968 | 0.953 | Strong |
| $[1.5, 2.0)$ | 965 | 0.971 | 0.977 | 0.975 | 0.972 | Best range |
| $[2.5, 3.5)$ | 459 | 0.801 | 0.630 | 0.611 | 0.633 | Overshoot (fluency drops) |
| $[3.5, \infty)$ | 76 | 0.716 | 0.424 | 0.408 | 0.427 | Gibberish |

Two parameter choices follow straight from this table.

First, we set the target multiplier to $\tau = 1.6$, right inside the $[1.5, 2.0)$ peak. Moving by only $1.0 g_l$ lands on the target mean $p_{\mathrm{tgt}, l}$, where later attention layers still read the source-language prompt and pull the answer back. Going $0.6 g_l$ past $p_{\mathrm{tgt}, l}$ keeps the generation inside the target language without nearing the $\ge 2.5$ overshoot zone.

Second, we cap any single token's push at $\kappa = 2.0$ gap units (`--cap` in code). That sits at the top edge of the safe $[1.5, 2.0)$ band, so an outlier token with a very negative dot product cannot trigger a huge spike.

![Mean official LSS versus push-to-gap ratio across 6,840 baseline runs](figures/ratio_sweet_spot.png)

## 3. The 15-pair test set (`5 + 5 + 5`)

Running all 190 pairs across four methods takes too long during development, so we tested on 15 pairs (all 70 validation questions each, 1,050 questions per method) split into three disjoint groups of 5:

- 5 Maltese pairs (`zh->mt`, `ko->mt`, `ja->mt`, `hi->mt`, `en->mt`), the weakest target in Christoph's sweep.
- 5 other hard pairs (`hi->ru`, `en->ru`, `en->th`, `zh->ja`, `de->sw`), the hardest non-Maltese failures across Tracks 1 and 2.
- 5 easy control pairs (`en->de`, `fr->es`, `ar->en`, `es->uk`, `de->el`), where Vanilla DiffMean already scores `0.99` to `1.00`, to make sure we do not break pairs that already work.

## 4. The four methods in order

The first three methods run at a single layer ($l = 6$, the best overall layer in Christoph's Track 2 sweep). The fourth runs across four layers ($l \in \{2, 6, 10, 17\}$).

### 1. Vanilla DiffMean (L6)

$$
h_l \leftarrow h_l + \alpha u_l, \qquad \alpha = 10.
$$

Our `bf16` baseline at Layer 6 scored `LSS = 0.865` (Christoph got `0.870`). Reading the outputs showed two opposite errors: `zh->mt` was too weak, hitting Maltese on only 23% of questions and drifting into Italian (`"Come migliorare le tue abilità..."`), while `hi->ru` overshot Russian into Ukrainian on 56 of 70 answers (Ukrainian letters `і`, `ї`, `є`, `ґ`).

### 2. Gap-Scaled (L6)

$$
h_l \leftarrow h_l + (\tau g_l) u_l, \qquad \tau = 1.6.
$$

We replace the fixed constant $\alpha = 10$ with $\tau g_l$, scaling the push to each pair's centroid gap $g_l$. At Layer 6, close pairs like `fr->es` ($g_l = 3.9$) get `+6.3`, while distant pairs like `zh->mt` ($g_l = 8.5$) get `+13.6`.

This is still open-loop: $g_l$ is fixed before generation begins, and the hook never looks at $h_l$. A token still in Chinese and a token already in Maltese both get `+13.6`.

Maltese jumped from `0.63` to `0.84`. Because the push stayed blind on every token, it also caused 42 repetition loops across the 1,050 answers (such as `"uñuqabbuqabbuqabbu..."` on `zh->mt`) and pushed 62 of 70 `hi->ru` answers into Ukrainian, dropping the 5 other hard pairs from `0.90` to `0.87`.

### 3. Self-Shutoff (L6)

Now we measure where each token sits along $u_l$ before pushing. We place a stop line past the target centroid and push only by the distance still left:

$$
\mathrm{stop}_l = p_{\mathrm{src}, l} + \tau g_l, \qquad \mathrm{push}_l = \mathrm{clip}\bigl(\mathrm{stop}_l - h_l \cdot u_l,\; 0,\; \kappa g_l\bigr),
$$

$$
h_l \leftarrow h_l + \mathrm{push}_l \, u_l, \qquad (\tau = 1.6,\; \kappa = 2.0).
$$

Here $\mathrm{clip}(x, 0, \kappa g_l)$ keeps the push between `0` and the safety limit $\kappa g_l$ (`2.0` gaps, written `torch.clamp` in PyTorch):
- If the token is already at or past $\mathrm{stop}_l$, the remaining distance is $\le 0$, so `clip` sets $\mathrm{push}_l = 0$ (the steering shuts off).
- If the token sits behind $\mathrm{stop}_l$, it gets only the missing distance $\mathrm{stop}_l - h_l \cdot u_l$.
- If an extreme outlier sits far to the left, `clip` stops the push at $\kappa g_l$ so it cannot trigger a huge spike.

Worked example on `zh->mt` at Layer 6 ($p_{\mathrm{src}, l} = -4.19$, $p_{\mathrm{tgt}, l} = +4.31$, $g_l = 8.50$, so $\mathrm{stop}_l = +9.41$ and the cap is $\kappa g_l = 17.0$):

| Token state | Position $h_l \cdot u_l$ | Remaining distance | Push applied | What happened |
|---|---:|---:|---:|---|
| Still in Chinese | $-3.8$ | $+13.2$ | $+13.2$ | Big push to stop line |
| Already near Maltese | $+5.0$ | $+4.4$ | $+4.4$ | Small nudge to stop line |
| Past stop line | $+10.5$ | $-1.1$ | $0.0$ | Shut off |
| Extreme outlier | $-20.0$ | $+29.4$ | $+17.0$ | Stopped by safety cap |

![How Self-Shutoff chooses each token's push on Chinese to Maltese](figures/self_shutoff_intuition.png)

On `hi->ru`, the hook saw that tokens were already partway toward Russian and cut the average push from `10.5` to `5.3`. Ukrainian leakage dropped from 62/70 to 5/70 (`LSS = 0.970`). On `en->th`, broken UTF-8 bytes dropped from 337 to 202 (`LSS = 0.931`), lifting the 5 other hard pairs to `0.96`. Repetition loops fell from 42 to 24. Maltese stayed at `0.71`, since Layer 6 alone is too late for Maltese (it peaks at Layer 2).

### 4. Multi-Layer Self-Shutoff (L2, L6, L10, L17)

Different targets respond at different depths (Maltese at L2, Swahili and Persian around L6, Thai and Russian deeper), so we run the same self-shutoff rule across four layers $l \in \{2, 6, 10, 17\}$ with step size $\gamma = 0.5$:

$$
h_l \leftarrow h_l + \gamma \, \mathrm{push}_l \, u_l, \qquad l \in \{2, 6, 10, 17\}, \quad \gamma = 0.5.
$$

Here $\gamma \in (0, 1]$ is a damping factor: each layer corrects half of the distance still left when the token reaches it. Four blind `+10` pushes stack into gibberish; with self-shutoff, deeper layers see that earlier layers already moved the token and back off.

On `en->mt`, the average push per layer divided by $g_l$ fell from `0.48` at L2 to `0.42` at L6, `0.25` at L10, and `0.19` at L17 (the 15-pair mean fell from `0.45` to `0.34`, `0.25`, and `0.26`). Across all 15 pairs, overall LSS rose from `0.870` to `0.949`: the 5 Maltese pairs reached `0.910` (`en->mt`: `0.978`, `zh->mt`: `0.866`), the 5 other hard pairs reached `0.937`, and all 5 easy control pairs scored `1.000` (see [`README.md`](./README.md) for the full score tables and per-pair charts).

![Logged per-layer push tapers automatically across depth](figures/multilayer_taper.png)

## 5. Practical notes and open issues

In vLLM V0, `CohereDecoderLayer` (`tiny-aya-global`) returns the full residual stream in `output_hidden_states`, while `LlamaDecoderLayer` returns the delta and residual separately as `(output_hidden_states, output_residual)`. To match `identification/diffmean.py`, [`dynamic_generate.py`](./dynamic_generate.py) computes $h_l \cdot u_l$ on `output_hidden_states` for Aya and on `output_hidden_states + output_residual` for Llama.

Three open issues remain:

1. On `zh->mt`, 56 of 70 answers (80%) are in Maltese; 14 still drift into Italian or other Latin-script languages.
2. Steering at Layer 17 (near the output head) increased broken multi-byte Thai bytes (`U+FFFD`) on `en->th` (`329` vs `202` in single-layer Self-Shutoff, lowering Thai `LQ` from `0.850` to `0.764`) and kept 18/70 Ukrainian leaks on `hi->ru` (vs 5/70 in single-layer Self-Shutoff).
3. Because $\tau = 1.6$ sits $0.6 g_l$ past $p_{\mathrm{tgt}, l}$, most target-language tokens got a reduced push and only 1% to 9% hit exact zero. Dropping Layer 17 or lowering $\tau$ toward `1.1` or `1.2` is the next test.

<details>
<summary>Symbol reference</summary>
<br>

| Symbol | Meaning | Value / formula |
|---|---|---|
| $h_l$ | Token hidden state at layer $l$ | $\mathbb{R}^d$ |
| $c_{\mathrm{src}, l}$, $c_{\mathrm{tgt}, l}$ | Source and target centroids at layer $l$ | 10M CulturaX mean |
| $g_l$ | Distance (gap) between centroids | $\|c_{\mathrm{tgt}, l} - c_{\mathrm{src}, l}\|_2$ |
| $u_l$ | Unit steering direction | $(c_{\mathrm{tgt}, l} - c_{\mathrm{src}, l}) / g_l$ |
| $p_l(x)$ | Coordinate along $u_l$ | $x \cdot u_l$ |
| $\alpha$ | Fixed Vanilla DiffMean push | $10$ (`tiny-aya`) |
| $\tau$ | Target margin in gap units | $1.6$ |
| $\mathrm{stop_l}$ | Stop line on $u_l$ | $p_{\mathrm{src}, l} + \tau g_l$ |
| $\mathrm{push_l}$ | Clipped push at layer $l$ | $\mathrm{clip}(\mathrm{stop_l} - h_l \cdot u_l, 0, \kappa g_l)$ |
| $\kappa$ | Max push in gap units (`--cap`) | $2.0$ |
| $\gamma$ | Per-layer step size (multi-layer) | $0.5$ |

</details>
