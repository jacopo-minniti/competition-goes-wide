# Frequency and reconstruction at a population optimum

The loss reduction from one extra dimension bounds each feature’s error at an optimum. Across most widths in a specified range, a band of frequent features has lower **actual active errors** than part of the tail for any positive power-law exponent. A rate cap alone cannot give a pairwise ordering, even at large width with several features active per example.

Use the [tied ReLU autoencoder](../modeling.md) with $M$ independent features, width $N$, and active amplitudes uniform on $[1/2,1]$. At a global optimum of the population loss summed over outputs, write $A_i$ for conditional active MSE and $F_i$ for conditional absent MSE. All weights and biases are free. The results concern the optimum, so initialization and optimizer are inapplicable.

## What width and frequency certify

Let $U$ be the summed loss of a feasible model at the same width, let $p_i$ be the firing rate, and set $v_i=\operatorname{Var}(z_i)=7p_i/12-(3p_i/4)^2$. At every optimum,

$$
p_i A_i+(1-p_i)F_i\le \min\{U,v_i\}.
$$

For $p_i=1$ the absent error is undefined and the statement concerns $A_i$. In particular, $A_i\le U/p_i$. For an unclipped power law $p_i=c i^{-\beta}$, this ceiling grows as $i^\beta$. For joint tolerances $(\alpha,\phi)$, a failing feature with $0<p_i<1$ costs more than $\min\{p_i\alpha,(1-p_i)\phi\}$ in summed loss. Adding the smallest such costs bounds how many features can fail.

**Proof.** Each feature's loss is at most the model's total loss. To get the additional ceiling $v_i$, clamp input $z_i$ at one value drawn from its law. Independence implies there is a clamp that gives the remaining outputs at most their original loss. Set column $w_i$ to zero and absorb the clamped input's old readout contributions into the other biases. Give output $i$ the constant prediction $\mathbb E z_i$. This feasible comparison costs $v_i$ on output $i$, so optimality gives the bound.

The comparison also proves existence for positive rates. A minimizing sequence within $\delta$ of the infimum obeys the same coordinate ceiling with an additive $\delta$. For small enough $\delta$, each active loss is uniformly below the zero predictor's $7/12$. At a fixed background a gain $q_i$ can improve over zero only on amplitudes where the preactivation lies in $(0,2]$. That interval has length at most $2/q_i$ for positive $q_i$. Since the amplitude density is two and the improvement at any point is at most one, the strict improvement bounds $q_i$. It also supplies a preactivation in $(0,2]$, which bounds the bias given the bounded weights and inputs. A bounded minimizing sequence has a convergent subsequence, and loss is continuous.

### A finite certificate on the experiment's rates

Write $\Delta=M-N$ and suppose $1\le\Delta\le N/2$. Give the first $h=N-2\Delta$ ranks individual unit directions and divide the remaining $3\Delta$ into triples. In each triple use three unit vectors at $120^\circ$ in a plane. Use perpendicular planes and axes and zero biases. The overlap within a triple is $-1/2$. This arrangement gives a feasible loss bound for the unrestricted optimum. [Elhage et al., The Geometry of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)

Absent MSE is zero in this comparison. With exactly two features active in a triple the summed loss conditional on that mask is $7/24$. With all three active, output $i$ incurs $\min(a_i,(a_j+a_k)/2)^2$. For $v\in[1/2,1]$, $\mathbb E_a\min(a,v)^2=2v^2-4v^3/3-1/12$. Substituting $v=(a_j+a_k)/2$ gives $15/32$ per output. Thus the loss of a triple is

$$
L_{ijk}=\frac7{24}(p_i p_j+p_j p_k+p_k p_i)+\frac{17}{32}p_i p_j p_k.
$$

At $M=128$, $N=96$, $\beta=0.9$, and expected activity $3$, use triples $(33+t,96-t,128-t)$ for $t=0,\ldots,31$. The resulting $U\approx0.00240770$ puts every absent MSE below $0.00430$ and each of the first four active MSEs below $0.01907$. Any 21 active errors above $0.02$ would cost at least $0.02\sum_{i=108}^{128}p_i\approx0.00252809>U$. **At least 108 features meet active tolerance $0.02$ and absent tolerance $0.005$ at every optimum.** The active tolerance is below the best constant active MSE $1/48$, so these features have nonzero columns and some must share dimensions.

## The loss reduction from one extra dimension

Let $L_N^\star$ be the optimal summed loss at width $N$. For any set $S$ of features of size $k$, every width-$N$ optimum satisfies

$$
\sum_{i\in S}\big[p_i A_i+(1-p_i)F_i\big]\le L_N^\star-L_{N+k}^\star .
$$

Omit the absent term for $p_i=1$. To prove the bound, clamp the inputs in $S$ to constants that do not increase the total error on the other outputs. Such a choice exists by independence and averaging. Absorb the old contributions of the clamped inputs into the corresponding biases. In the width-$N+k$ comparison, give each feature in $S$ a unit column on its own new axis and zero bias. The other columns stay in their original space. The new outputs in $S$ reconstruct exactly, and the remaining loss is at most the original loss outside $S$. This proves the inequality. In particular with $d_N=L_N^\star-L_{N+1}^\star$, each active MSE at width $N$ is at most $d_N/p_i$. For $p_i<1$ its absent MSE is at most $d_N/(1-p_i)$.

## An ordering of actual errors on power laws

Fix expected activity $\kappa>1$, a clipped power law $p_i=\min\{1,c i^{-\beta}\}$ with $\beta>0$, and two width fractions $1/2<\lambda_-<\lambda_+<1$. Consider the integer widths in $[\lambda_- M,\lambda_+ M]$. For any fixed $\delta\in(0,1)$, at least a fraction $1-\delta$ of those widths have the following property for all sufficiently large $M$. **At every optimum, a fixed positive fraction of the highest-frequency ranks has active MSE at most $e/2$, and a fixed positive fraction of lower ranks has active MSE above $e$, where $e$ is a constant times $p_M$.** The constants can depend on $\beta,\kappa,\lambda_-,\lambda_+,\delta$ and do not depend on $M$. The identities of the lower ranks can vary across optima. The conclusion covers exponent 0.9 and clipped exponent 2 in this width range. The error scale vanishes with $p_M$.

### A limit on how many features can have very small active error

Take any model, fix the active amplitude of feature $i$, and draw two independent backgrounds $Z,Z'$ without feature $i$. The difference of its preactivations is $Y=\sum_{j\ne i}g_{ij}(Z_j-Z'_j)$. If both readouts open, $Y^2$ is at most twice the sum of their squared active errors. If either closes, that squared error is at least $1/4$. Thus $\mathbb E\min(Y^2,1/2)\le4 A_i$ after averaging over the shared amplitude. For $0\le t\le2\sqrt2$ this gives $\mathbb E\cos(tY)\ge1-16 A_i$.

Independence gives $\mathbb E\cos(tY)=\prod_{j\ne i}f_j(t)$ with $f_j(t)=|\mathbb E e^{it g_{ij} Z_j}|^2$. For $A_i<1/16$, $\sum_j(1-f_j(t))\le-\log(1-16 A_i)$. Average over $t\in[0,2\sqrt2]$. For a realized difference $Z_j-Z'_j$ the contribution is $1-\sin x/x$ with $|x|=2\sqrt2|g_{ij}|\,|Z_j-Z'_j|$. For $|x|\le\sqrt2$, it is at least $3x^2/20$ by the sine series. For $|x|\ge\sqrt2$ it is at least $3/10$ by monotonicity of $\sin x/x$ up to $\pi$ and the bound $1/|x|$ thereafter. The event $|Z_j-Z'_j|\ge1/4$ has probability $2p_j(1-p_j)+p_j^2/4\ge p_j/4$. The second term uses the amplitude difference when both are active, so the estimate also applies when $p_j=1$. On that event the contribution is at least $(3/40)\min(1,g_{ij}^2)$. It follows that

$$
\sum_{j\ne i} p_j\min\{1,g_{ij}^2\}
\le \frac{160}{3}[-\log(1-16 A_i)].
$$

If $A_i\le e\le1/192$, then $q_i=\|w_i\|^2\ge1/2$. For $q_i\le1$, the prediction is $q_i$-Lipschitz in the active amplitude. The residual difference between two amplitudes has magnitude at least $(1-q_i)$ times their difference, so its variance is at least $(1-q_i)^2/48$. For features meeting $e$, the squared normalized overlap is therefore at most $4\min(1,g_{ij}^2)$. With $p_j\ge p_M$ and $-\log(1-16e)\le32e$, each row has off-diagonal squared normalized overlaps summing to at most $C e/p_M$ for $C=20480/3$. The Gram matrix of $s$ unit columns has squared Frobenius norm at least $s^2/N$ since its trace is $s$ and its rank is at most $N$. Combining these bounds gives $s\le N(1+C e/p_M)$. Set $e=(1-\lambda_+)p_M/(2C\lambda_+)$. Then at least $(1-\lambda_+)M/2$ features miss the tolerance at every width in the interval. Even after excluding the first $\lfloor(1-\lambda_+)M/4\rfloor$ ranks, a positive fraction misses it.

### A prefix that beats this limit

At width $N$, a feasible model gives ranks $1,\ldots,2N-M$ their own directions and puts the remaining features in opposite-direction pairs on perpendicular axes, with zero biases. Each pair contributes $(11/12)p_i p_j$ to summed loss and has zero absent error. The pair loss follows from $\mathbb E[\min(a,a')^2]=11/24$ for independent active amplitudes. Since $2N-M$ grows proportionally to $M$ in the interval, every paired rate is $O(p_M)$. Therefore $L_N^\star=O(M p_M^2)$ uniformly there.

The sum of $d_N$ over the width interval telescopes and is at most the optimal loss at its narrowest width. There are order $M$ widths, so for a suitable constant $D_\delta$, a fraction $1-\delta$ or more satisfy $d_N\le D_\delta p_M^2$. At each such width and optimum,

$$
A_i \le D_\delta p_M \max\{p_M,(i/M)^\beta\},
\qquad
F_i \le \frac{D_\delta p_M^2}{1-p_i}\quad(p_i<1).
$$

The maximum accounts for clipping, since $p_M/p_i=\max\{p_M,(i/M)^\beta\}$. As $p_M\le\kappa/M$, choosing a sufficiently small fixed prefix fraction gives $A_i\le e/2$ throughout the prefix. This proves the separation in actual active errors. For every fixed rate cap $\bar p<1$, those prefix features with $p_i\le\bar p$ also have $F_i=o(e)$. The theorem controls the fraction of excluded widths and leaves their identities open.

**Every width for steeper profiles.** If $\beta>1$, the same argument using the total loss bound instead of $d_N$ gives a prefix of order $M^{1-1/\beta}$ with $A_i\le e/2$ at every width in the interval. Indeed $p_M=\Theta(M^{-\beta})$ since $c$ is bounded above by a constant depending on $\kappa,\beta$ and below by $\kappa/\sum_{j\ge1}j^{-\beta}$. At a sufficiently small constant times $M^{1-1/\beta}$, the factor $M\max\{p_M,(i/M)^\beta\}$ in the total-loss bound is sufficiently small. This conclusion also allows clipping.
