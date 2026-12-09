# Absence updates and retention

## The exact absence update

For the focal feature write $w$ for its column, $U$ for the matrix of the other columns, $q=\|w\|^2$, and $b$ for its bias. Its active output with amplitude $a$ and background $x$ is $[qa+C(x)+b]_+$, where $C(x)=w^\top Ux$. In an absent batch, let $f=[C(x)+b]_+$ be the false prediction and $h=Ux$. Because the focal input is zero, the encoder contributes no other-output gradient to $w$. Ordinary SGD gives $\Delta w=-2\eta\,\overline{fh}$ and $\Delta b=-2\eta\,\overline f$, with bars denoting batch means. Since $C f=f^2-bf$,

$$
\boxed{\Delta(q+b^2)=-4\eta\,\overline{f^2}
         +4\eta^2\big(\|\overline{fh}\|^2+(\overline f)^2\big).}
$$

In population gradient flow this gives $\frac{d}{dt}(q+b^2)=-4F$ for absent MSE $F=\mathbb E f^2$. If $b\le0$, gain also decreases under gradient flow whenever $F>0$. The finite-step quantity decreases whenever there is a false positive and $\eta(1+\overline{\|h\|^2})<1$, by Cauchy–Schwarz. These identities allow every weight and bias to move. They apply to gain and bias, while actual active MSE depends on the evolving signed background contribution and on whether the output opens.

### How overlap scale can enter retention

Suppose a controlled gap starts with $g=U^\top w$ and $b$ of order $s$, and with $q$ bounded away from zero. Keep the data and finite horizon fixed, and the weights and biases bounded. Such a starting family is feasible, for example, by rotating the focal column towards a spare perpendicular direction at fixed length. On each absent batch, $f=O(s)$. The bias increment is $O(s)$, and the gain increment is $O(s^2)$ because $w^\top\overline{fh}=\overline{Cf}=O(s^2)$. The overlap increment is $O(s)$: the common gradients multiply the current overlaps, and the focal update moves both $w$ and $U$ by terms proportional to $\overline{xf}=O(s)$. Iterating for a fixed number of updates preserves these orders with freely moving weights.

The amplitude floor opens every active gate for small enough $s$. Changes in active MSE can be of order $s$ through the output offset. When both probes are active on the same background, the error for their output difference is exactly $(a_+-a_-)^2(1-q)^2$, so its change is only $O(s^2)$. These statements also bound changes in the paired exposure benefits whenever both branches start in the stated regime. If learned interference and bias scale as $N^{-1/2}$ at comparable gains, the corresponding orders are $N^{-1/2}$ and $N^{-1}$. Ordinary training need not produce those starting scales, and the sign and size of the benefits depend on the trained state.

[Matched-benefit SGD test](../experiments/retention.md)
