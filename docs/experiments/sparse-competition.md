# Competition through the shared encoder

[Finite-training limit and proof](../theory/sparse-competition.md)

## Check with recurrent features and no power law

Use three independent common masks at rates $0.8$, $0.65$, and $0.4$, plus a diffuse tail giving three active features per example on average. Condition the focal input on absence outside the pulse. All outputs are scored. Use Gaussian scale $0.34$ on all columns, batch size four, 16 ordinary pretraining steps and four absent updates, both at step size $0.06$. One exposed and sham batch measures acquisition at the same step size. For retention both pulse steps are tuned together within each width to match an active-MSE improvement of $0.035$ on separate fitting probes. The limit and finite SGD use the same training inputs and are matched separately. The limit evaluates fresh probes on their common inputs since their diffuse background contributions vanish in the dimension limit.

| Inventory | Width | Acquisition in SGD | Acquisition from limit | Retained in SGD | Retained from limit |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 128 | 0.1612 | 0.1590 | 68.2% | 56.6% |
| 1,024 | 256 | 0.1684 | 0.1663 | 66.2% | 54.9% |
| 1,024 | 512 | 0.1716 | 0.1699 | 63.3% | 53.9% |
| 4,096 | 512 | 0.1570 | 0.1553 | 68.2% | 55.7% |
| 4,096 | 1,024 | 0.1644 | 0.1628 | 62.3% | 54.0% |
| 4,096 | 2,048 | 0.1679 | 0.1665 | 60.3% | 53.1% |

These are pilot means over 10 paired seeds per inventory. Active benefit compares exposed and sham on fresh probes. Retained fraction is the ratio of the two mean benefits before and after the gap. Every focal pulse example opened in the finite models. The limit gives the direction of both effects in this regime. Adding width improves immediate acquisition and reduces the fraction of a matched improvement that survives. The acquisition means are within $0.0023$ MSE. The retention approximation is lower by about 7–12.5 percentage points. At inventory 4,096 the increase in mean false output after the matched pulse grows from 0.0161 to 0.0192 across widths in SGD. The limit predicts 0.0224 to 0.0227, which puts too much pressure on the exposed bias during absence. Before the pulse, the predicted and measured mean dormant-output biases multiplied by $\sqrt N$ are within 0.001 at all six sizes. Carrying that finite-width score through the pulse and gap is a concrete remaining step. No fitted decay rate or measured weights enter the predictions.

[Commands and data](reproduce.md#sparse-training)
