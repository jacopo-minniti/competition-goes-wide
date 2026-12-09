# Retention after matched exposure

[Absence update and proof](../theory/retention.md) · [Commands and data](reproduce.md#retention)

## Ordinary SGD with matched exposure benefit

Use $M=128$, expected activity 3, independent power-law masks, and active amplitudes uniform on $[1/2,1]$. Each width uses a prefix of the same Gaussian draw with per-entry scale $0.34/\sqrt N$, zero initial biases, batch size 128, and 2,400 ordinary SGD updates. Step size is 0.06 for the batch-mean, coordinate-sum loss. Each rank and seed shares its batches and probes across widths. The exposed and sham models start from the same pretrained weights. They train for 20 pulse updates on shared backgrounds, with the focal feature present only in the exposed branch according to a tuned probability. Every subsequent gap input has the focal feature absent in both copies.

Use 4,096 fitting probes to choose the pulse probability independently by width. The target within a seed and rank is the smaller of 0.06 and 68% of the smallest best grid improvement across widths. Report benefit $D(t)=A_{\rm sham}(t)-A_{\rm exposed}(t)$ on an independent set of 8,192 active probes. Retained fraction is $\mathbb E_{\rm seeds}D(t)/\mathbb E_{\rm seeds}D(0)$ over the same matched seeds. The run starts with seeds 61329–61340. Two rank-120 seeds on exponent 0.9 and one on exponent 2 had no positive common target and were excluded before scoring.

Each table entry lists widths 24, 48, and 96 in that order.

| Exponent | Rank | Absent updates | Initial active benefit | Remaining active benefit | Retained |
| ---: | ---: | ---: | --- | --- | --- |
| 0.9 | 104 | 128 | 0.02827, 0.02811, 0.02806 | 0.00743, 0.01811, 0.02423 | 26.3%, 64.4%, 86.3% |
| 0.9 | 120 | 128 | 0.04149, 0.04259, 0.04255 | 0.01237, 0.02751, 0.03500 | 29.8%, 64.6%, 82.3% |
| 2 | 104 | 18 | 0.05889, 0.05747, 0.06005 | 0.04047, 0.04707, 0.04307 | 68.7%, 81.9%, 71.7% |
| 2 | 120 | 24 | 0.05534, 0.06025, 0.05986 | 0.03792, 0.04878, 0.04168 | 68.5%, 81.0%, 69.6% |

Two gap interventions use exact copies of the post-exposure states and the same absent batches. Keeping only the focal output loss reproduces ordinary mean retention within one percentage point in these comparisons. Dropping that loss and keeping all others leaves about 99–102% of the initial benefit. On exponent 0.9 this increases the exposed model's absent MSE roughly three- to sixfold at step 128. Ordinary SGD trades some active reconstruction for fewer false positives.

Width changes what a matched exposure buys. At exponent 0.9 and rank 104, the bias shift accounts for 64% of the immediate improvement at width 24 versus 31% at width 96. The own gain accounts for 22% versus 61%. Mean exposed gain just after the pulse is 0.19 versus 0.95. At exponent 2, the exposed gains are closer. Width 96 opens on about 40–49% of absent examples just after the pulse, compared with about 11–14% at width 48. Suppressing those false positives can erase more of the wider model's benefit.

## A checkpoint forecast with sparse backgrounds

Predict each branch from its post-exposure state and an independent pool of 8,192 absent backgrounds. Use only its absent-output loss during the forecast, as motivated by the intervention. Order the focal column first and write the Gram matrix as $G=\left(\begin{smallmatrix}q&g^\top\\g&P\end{smallmatrix}\right)$, where $P=U^\top U$. Let $u=\mathbb E_x[x(g^\top x+b)_+]$ and set $S=\left(\begin{smallmatrix}0&u^\top\\u&0\end{smallmatrix}\right)$. The exact gradient step for this loss and background pool is

$$
G^+=(I-2\eta S)G(I-2\eta S),\qquad b^+=b-2\eta\mathbb E_x f.
$$

Apply this update with only the diagonal of $P$ retained, and keep every entry of $g$. This lets all background gains and focal overlaps change. With the sparse input pool, mean absolute error in per-seed retention is **0.59–1.58 percentage points** at exponent 0.9 and **0.74–3.44 points** at exponent-2 median gaps across the six groups in each profile. Retaining full $P$ on the same pool changes those errors by at most 0.65 points.

A comparison replaces the sparse input law by independent Gaussians with the same coordinate means and variances, keeping full $P$ and the same sparse evaluation probes. The Gaussian formula for the update is $u_j=\mathbb E[x_j]\mathbb E f+\operatorname{Var}(x_j)g_j\Pr(g^\top x+b>0)$ by integration by parts. Its group errors rise as high as 12.8 percentage points. Specific sparse backgrounds can dominate the false-positive gradient even when a Gaussian matches the first two moments of the preactivation.

![Ordinary retention and the sparse diagonal checkpoint forecast on the two frequency profiles.](figures/width-and-retention.png)
