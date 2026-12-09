# Acquisition interventions

## Ordinary training and pulse

Use the tied model with 128 features, widths 24, 48, and 96, expected activity three, and power-law exponents 2 and 0.9. Gaussian entry scale is $0.34/\sqrt N$ and initial biases are zero. Ordinary training uses the batch-mean, coordinate-sum loss, step 0.06, and batches of 128. Use 16 paired seeds starting at 71623 and focal ranks 104 and 120. Acquisition is the reduction in active MSE from one exposure update relative to an otherwise identical sham. Score on 4,096 fresh present probes. [Commands and data](reproduce.md#acquisition)

## Gate and false-positive correction

On exponent 2 after 2,400 updates, the focal gate typically opens on 18–19% of present pulse examples at width 24 and about 95% at width 96. Restore the focal residual gradient on closed, present examples without changing the forward prediction. This removes 73–76% of the acquisition gap, and increases false predictions on absent probes. For rank 104, the width-24 benefit rises from 0.0304 to 0.1981, while width 96 rises from 0.2372 to 0.2473.

In a separate intervention, omit only the focal output loss on absent examples during pretraining and use an ordinary, unmodified pulse. After 2,400 updates the steep-profile width gap falls from 0.2039 to 0.0061, averaged across both focal ranks. The two interventions address different times: updating the rare readout during earlier absence and getting a learning signal during the exposure. [Width law after common learning](../theory/false-positive-width-law.md)

## Geometry and weight tying

Project the background weights away from the focal direction during pretraining and release the projection for the pulse. This geometry intervention reduces the steep-profile gap from 0.2039 to 0.0019. On exponent 0.9 at update 512, it reduces the gap from 0.0410 to 0.0028. The projection reserves a direction and changes baseline geometry. Systematic overlap and co-occurrence sweeps are open.

Initialize an untied encoder and decoder from the same matrix. The final steep-profile gap is 0.1606 and falls to 0.0032 under the pretraining absence-loss mask. The two architectures use the same per-parameter step, which can differ in its effective size in output space.

## Coupled population forecast

A fully coupled reference trains on independent synthetic batches, integrating over the two natural focal masks according to their exact probabilities. It uses no learned SGD parameters. At update 2,400, the forecast and ordinary SGD gaps are 0.1847 and 0.2039 on exponent 2, and −0.0436 and −0.0438 on exponent 0.9. It recovers the late reversal when the wide rare feature has already gained strength. The integration step groups four SGD steps, so absolute errors also reflect discretization.
