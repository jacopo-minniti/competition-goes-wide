# Width law in SGD

[Theorem and certificate](../theory/false-positive-width-law.md) · [Commands and data](reproduce.md#width-law)

## Controlled split initialization

Use four independent common masks at rates $(0.52,0.75,0.30,0.10)$ and total rare activity $10^{-8}$. Common Gaussian scale is 0.34 and rare scale is 0.07 at inventory 128, both divided by $\sqrt N$. Halve the rare gain when doubling the inventory. Use 64 paired seeds starting at 87623, batch size 128, step 0.06, and full coordinate-sum loss. All weights and biases move, and all absent outputs are scored. No rare input appears in these runs. Set the mean false-output budget to $0.03v$.

| Inventory and widths | Reference weakest gain / updates | Narrow-minus-wide cutoff gap, forecast / observed |
| --- | --- | ---: |
| 128, widths 24 and 96 | 0.90 / 169 | 0.00669 / 0.00681 |
| 256, widths 48 and 192 | 0.90 / 169 | 0.00334 / 0.00318 |
| 128, widths 24 and 96, rates $(0.80,0.50,0.20,0.05)$ | 0.90 / 318 | 0.00595 / 0.00621 |
| 128, widths 24 and 96 | 0.99 / 278 | 0.00656 / 0.00662 |

At the last endpoint common held-out summed MSE is about $10^{-5}$. One pulse of step 0.03 gives width gaps in active-MSE improvement of 0.0167 at inventory 128 and 0.0230 at 256. The limiting prediction gives 0.0149 and 0.0151. A finite focal reference gives 0.0173 and 0.0172.

## Transfer forecast

Use the isolated population gain path in [the reference implementation](../../src/competition_goes_wide/reference.py) for each background rank. Match the reference to the same common loss target as SGD. The Gaussian cutoff forecast scales initial projections by the gains and $\sqrt{v/N}$. The absence-only forecast also evolves the focal bias and projection on synthetic backgrounds, holding focal gain at its initialization. Both forecasts use only input rates, initialization, and schedule. The diagonal background kernel and fixed focal gain are approximations outside the controlled theorem.

## Ordinary SGD test

Use 24 new paired seeds starting at 96417, widths 24, 48 and 96, focal ranks 104 and 120, and both exponents. Initial Gaussian draws and training batches are shared across widths within a seed. Train with both tied gradients, with every output and natural exposure included. The two profiles share a preselected target of 0.003 summed reconstruction MSE on the three most frequent coordinates. The steep profile also uses 0.0006. Select the first crossing on a 4,096-example matching set every eight updates for the steep profile and every update for the less skewed profile. Measure common loss independently from this set. Fixed-step checks at 512 and 2,400 use equal training time, so common reconstruction can differ by width. Use separate 8,192-example backgrounds for the cutoff and for evaluation. Each active pulse and sham is a single 128-example SGD update at step size 0.06 with a common background. Evaluate active MSE on 4,096 fresh present examples. Compare forecasts and ordinary SGD on the same measurement definitions. [Reproduction and raw data](reproduce.md#width-law)

The table gives the width 24 minus 96 cutoff gap and width 96 minus 24 supervision and acquisition gaps. Average both focal ranks inside each seed. Uncertainty intervals are pointwise percentiles from 10,000 resamples of the 24 whole seeds.

| Profile at common loss 0.003 | Centered cutoff gap, Gaussian / replay / SGD | Available supervision gap, replay / SGD | One-exposure benefit gap, replay / SGD |
| --- | ---: | ---: | ---: |
| Steep, exponent 2 | 0.0612 / 0.0548 / 0.0637 [0.0563, 0.0711] | 32.4 / 46.7 pp [39.1, 54.2] | 0.0686 / 0.1216 [0.1001, 0.1430] |
| Less skewed, exponent 0.9 | 0.0356 / 0.0321 / 0.0379 [0.0347, 0.0408] | 24.0 / 21.8 pp [18.2, 25.5] | 0.0349 / 0.0379 [0.0302, 0.0461] |

Every width reaches the shared target in all 24 seeds. Held-out common losses average 0.002964, 0.002947 and 0.002939 for exponent 2, and 0.002952, 0.002940 and 0.002925 for exponent 0.9. The baseline takes 356, 258 and 221 updates on average for the steep profile, versus the reference's shared 183. On the less skewed profile the corresponding observed counts are 212, 136 and 114, versus 95. The test matches common fidelity at evaluation, and the reference has a substantial error in absolute time to that fidelity.

The theorem's ratio of background score standard deviations between widths 96 and 24 is 0.50. At the shared target the measured ratios are 0.46 and 0.44 for exponents 2 and 0.9. Bias magnitude ratios are 0.39 and 0.17, respectively. Raw bias scaling transfers less cleanly than background-score dispersion. The centered Gaussian cutoff can capture the width gap while overestimating absolute cutoffs, as in the plotted width-48 and width-96 points.

![Width forecasts and measurements at the shared common reconstruction target.](figures/slow-wave-transfer.png)

At the tighter steep-profile target, the Gaussian cutoff gap is 0.0703 versus 0.0707 in SGD, with measured interval [0.0635, 0.0777]. The absence-only forecast gives 0.0610. Rare gains in this comparison average 0.110, 0.118, and 0.117. They remain near their shared initial value of 0.1156 even though the focal rank appears an average of 18 to 35 times, depending on width and thus the number of updates to reach the match. The actual acquisition gap is 0.172 versus 0.103 predicted. A close score-tail prediction can coexist with a sizable error in the improvement from one exposure.

At update 2,400 on exponent 0.9, the focal rank has appeared about 1,938 times on average. Its mean gains are 0.207, 0.625, and 0.836 at widths 24, 48, and 96. The width 96 minus 24 acquisition gap is **−0.034** with interval [−0.047, −0.021], while absence-only predicts **+0.049**. The wider model still has more available supervision, 100% versus 55% at width 24. The centered cutoff also loses its monotone ordering at the middle width at this checkpoint, where common reconstruction differs across widths. After many focal exposures, the fixed-gain and matched-background approximations can both fail. The earlier population forecast that lets every feature learn from its own exposures captures the late reversal on a separate seed ensemble. [Fully coupled forecast](acquisition.md#coupled-population-forecast)
