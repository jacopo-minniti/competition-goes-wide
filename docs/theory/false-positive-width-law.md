# The width law after the slow common directions learn

A split Gaussian initialization gives a width law after all common directions converge. Give the common columns a fixed initial gain and keep the rare columns at gain $v=\gamma/M$. For general unequal rates, an initialization sufficiently close to unit gain for the common columns guarantees convergence from the input law alone. For a four-feature unequal-rate profile, a finite certificate gives the same guarantee from the more moderate common scale of 0.34. The cutoff, supervision and exposure predictions use a single reference that is independent of width and contains no learned weights from the model being evaluated. [Ordinary SGD tests](../experiments/width-law.md)

## Theorem with a fixed common initialization scale

Use the [ordinary tied ReLU autoencoder](../modeling.md) and its squared error on every output, summed across coordinates and averaged over a batch. Let $H$ common inputs, fixed as the inventory grows, have bounded nonnegative values in $\{0\}\cup[a_0,1]$ for $a_0>0$. Write $X$ for their vector and $\bar X=(X,1)$. Assume that each matrix

$$
A_j=\mathbb E[\bar X\bar X^\top\mathbf1_{X_j>0}]
$$

is positive definite. Independent Bernoulli masks of unequal fixed positive rates with independent continuous amplitudes satisfy this condition. The covariance of $X$ need not be isotropic. The tail has strictly positive rates with total $O(M^{-1})$. Its inputs are mutually independent and independent of $X$, as in the main model. Allow all columns and biases to move. Set all biases to zero and draw the common and tail columns independently, with Gaussian entry variances $g/N$ and $v/N$ respectively, where $g\in(0,1)$ is fixed and sufficiently close to one and $v=\gamma/M$. The width is proportional to $M$ with a fraction strictly below one. Use a sufficiently small fixed learning rate $\eta$, batch size of order $M^\beta$ with $0<\beta<1$, and pretrain for any $T_M\to\infty$ with $T_M=o(\log M)$. With high probability the pretraining tape contains no tail inputs. Every tail output can make false predictions and contributes to the loss.

Construct a deterministic common population reference with $H$ hidden coordinates, starting at $L_0=\sqrt g I_H$ and zero bias. It uses the full common objective, including absent outputs. The reference converges to $L_\infty$ with $L_\infty^\top L_\infty=I_H$ and zero common bias. In the limit all common directions have unit gain. The convergence condition is checked from the initialization and the data law, and common fidelity in ordinary SGD follows in the stated limit. The same conclusions hold for the certified scale and rate profile below.

The rare reference starts at $Y_0\sim\mathcal N(0,I_H)$ and $u_0=0$ in units of $\sigma_N=\sqrt{v/N}$. For $h_t=L_tX$ it follows

$$
(Y_{t+1},u_{t+1})=(Y_t,u_t)-2\eta\,\mathbb E\left[(Y_t^\top h_t+u_t)_+(h_t,1)\right].
$$

This reference converges to $(Y_\infty,u_\infty)$ and its law is shared across widths. The ordinary rare gain is $v(1+o_{\mathbb P}(1))$. Writing $\mu=\mathbb E X$, the centered ordinary context score is

$$
\sigma_N Y_\infty^\top L_\infty(X-\mu)+o_{\mathbb P}(\sigma_N)
$$

in probe mean absolute error. The rare bias is $\sigma_N u_\infty+o_{\mathbb P}(\sigma_N)$. These statements hold after the slowest common direction converges. They follow from the initialization and data law with no assumptions about the measured SGD trajectory.

### Scaling consequences

- **Cutoff.** If $T_\tau$ solves $\mathbb E(S-T_\tau)_+=\tau$ for the centered score $S$, then $T_\tau=\sigma_N T_{\tau/\sigma_N}(Y_\infty^\top L_\infty(X-\mu))+o_{\mathbb P}(\sigma_N)$ at shared budgets of order $v$. For a centered $Z$, $s\mapsto\mathbb E[(sZ-t)_+]$ is nondecreasing for $s\ge0$ at any fixed $t$, by convexity and Jensen's inequality. Inverting at the same budget gives the larger cutoff at smaller width in the reference coupling.
- **Present gate and supervision.** A focal present amplitude $a$ opens its readout according to $a\sqrt{Nv}+Y_\infty^\top L_\infty X+u_\infty>0$. This gives the amplitude-weighted supervision by integration over $a,X$. At fixed inventory it increases with width in the common reference coupling. The amplitude law only needs to have no atoms for this gate convergence.
- **Supervision lost specifically to false-positive correction.** On a focal-only probe, masking the focal absent-output loss during pretraining leaves its bias zero and its gate open. With the ordinary loss, the smallest amplitude that opens the gate is $(-u_\infty)/\sqrt{Nv}$ in the limit. The amplitude-weighted fraction lost to correction is therefore $\mathbb E[a\mathbf1\{a\sqrt{Nv}\le-u_\infty\}]/\mathbb E[a]$. This is larger at smaller width in the reference coupling. The comparison is strict with positive probability. Initial Gaussian projections that make false positives have a negative first bias update and the bias can only decrease afterward. The reference recurrence is positively homogeneous, so varying the Gaussian radius gives positive probability that the narrow and wide thresholds straddle part of the active amplitude distribution.
- **Acquisition from a pulse after common convergence.** For a pulse of step size $\epsilon$, let $b_G=\overline{a\mathbf1_G}$ and $r_G=\overline{a\mathbf1_G X}$, where $G$ is the predicted present gate and bars average the pulse examples. On a fresh present probe $(a',X')$, the limiting focal prediction after the pulse is

$$
\hat z'_i=2\epsilon(b_G+r_G^\top X')+4\epsilon^2\|r_G\|^2a'.
$$

The sham focal prediction tends to zero, so active MSE benefit is $\mathbb E[2a'\hat z'_i-(\hat z'_i)^2]$. In particular its leading term is $4\epsilon\,\mathbb E[a'](b_G+r_G^\top\mu)$. The limiting pulse weight update is $2\epsilon L_\infty r_G$, and its bias update is $2\epsilon b_G$. The common residual and the aggregate tail encoder term vanish in the limit. The pulse prediction is nonnegative because inputs are nonnegative, and the term quadratic in $\epsilon$ comes from the new focal gain. This formula applies to finite pulse batches with the indicated averages, using continuous independent present amplitudes.

At a fixed width fraction, doubling the inventory and the width together leaves $Nv$ unchanged, halves $\sigma_N$, and halves $v$. At a budget proportional to $v$ it therefore halves the centered cutoff and the bias, leaves the predicted gate unchanged, and preserves the limiting pulse benefit. With a fixed inventory, going wider instead reduces the context scale and increases the gate's normalized own signal.

## Why all common directions catch up

Let $G=L^\top L$, $D=G-I_H$, and $F$ be the common population objective. In a neighborhood of $(D,b)=(0,0)$ all present targets have strictly positive scores. In this neighborhood $F$ is the following function of $(D,b)$, with $D$ symmetric,

$$
\Phi(D,b)=\mathbb E\sum_j\left[\mathbf1_{X_j>0}(D_jX+b_j)^2+\mathbf1_{X_j=0}(D_jX+b_j)_+^2\right].
$$

Its expression extends to a globally convex smooth function in these variables. Let $\lambda=\min_j\lambda_{\min}(A_j)>0$, $K_* = \|\mathbb E[\bar X\bar X^\top]\|_{\rm op}$, and $K=H+1$. The present terms give strong convexity with parameter $2\lambda$. The gradient Lipschitz constant is at most $2K_*$ because every row's second derivative is bounded by the full input moment matrix times two. In particular $\Phi\ge\lambda\|(D,b)\|^2$ and $\|\nabla\Phi\|^2\ge4\lambda\Phi$. These estimates hold as well when the first argument is restricted to symmetric matrices.

For specificity take $r=\min(1/4,a_0/(4\sqrt K))$. The ball $\|(D,b)\|\le r$ keeps every present gate open and the common Gram spectrum inside $[3/4,5/4]$. In this ball the gradient of $F(L,b)$ is $(2L\nabla_D\Phi,\nabla_b\Phi)$, so its squared norm is at least $4\lambda F$. The entry condition is $F_{\rm entry}\le\lambda r^2/16$ with the present gates open. For a near-unit diagonal start, use $F_{\rm entry}=(1-g)^2\mathbb E\|X\|^2$. The loss bound puts the state inside radius $r/4$ in Gram and bias coordinates. Use a step size satisfying $\eta(8+12r)K_*\le3/2$. For the empirical rare comparison it also suffices to have $\eta[1+(1+r)H]<1$.

Inside radius $r/4$ the factorized step length is at most $\eta K_*\sqrt{1+r/4}\,r<0.194r$. Along the step segment $\|L\|_{\rm op}$ stays below $\sqrt{1+r}$ by the triangle inequality. The derivative norm of the Gram-and-bias map is then at most $2\sqrt{1+r}$, so the segment stays inside radius $r$. The composite gradient has Lipschitz bound $(8+12r)K_*$ on the segment. The Gram-and-bias derivative contributes $8(1+r)K_*$ and changing the prefactor $2L$ contributes at most $4K_*r$. Descent gives $F_t-F_{t+1}\ge\eta\|\nabla F_t\|^2/4$ and hence $F_{t+1}\le(1-\eta\lambda)F_t$. This closes the induction. The drop in $\sqrt F$ is at least $\eta\sqrt\lambda\|\nabla F_t\|/4$, so the total movement in $(L,b)$ is at most $4\sqrt{F_{\rm entry}/\lambda}$. Thus $L_t\to L_\infty$ and all the common gains tend to one. A small moment eigenvalue can delay convergence while keeping the convergence schedule independent of width.

The frozen rare map at $L_\infty$ is gradient descent for squared positive-part loss. It is averaged under the step bound, with zero as a fixed point. Changing $L_\infty$ to $L_t$ adds summable perturbations because $L_t$ converges geometrically and the rare state has nonincreasing norm along the actual reference sequence. To see convergence, the squared distance to any fixed point obeys the averaged-map descent inequality up to a summable error. The squared update residuals of the frozen map are therefore summable. Cluster points are fixed points by continuity, and distance to each fixed point has a limit. This yields convergence of the rare reference. A strict cutoff and gate gap occurs with positive probability for sufficiently close common initialization. In that case $\sup_t\|L_t-I\|_{\rm op}$ can be made smaller than $1/(4\sqrt H)$ by the step-length bound. A cone of initial rare projections near the negative all-ones vector then makes no false positives, keeps its projection, and has nonzero centered score variance. Varying the radius on this cone gives positive probability of a strict cutoff difference for a common normalized budget, and of a gate difference on a present probe.

With independent intermittent masks of full support and active amplitudes reaching one, the fixed-point constraint on the rare bias is $u_\infty\le -\sum_j[(L_\infty^\top Y_\infty)_j]_+$. This is the largest background score over the possible co-activations, with a minus sign. The law of $(Y_\infty,u_\infty)$ still depends on the absence dynamics. Its width scaling follows without finding a closed-form distribution for that law.

## Why ordinary minibatch SGD follows the reference

Use the polar span $Q$ of the actual initial common Gaussian columns to embed the reference. Its initial Gram error is $O_{\mathbb P}(N^{-1/2})$. The initial tail operator norm is $O_{\mathbb P}(\sqrt v)$. On a tail-free tape the head update is a right multiplication of the head columns plus the force from tail false positives. With bounded common hidden norm, the tail operator norm grows by at most a fixed factor per step and tail force is bounded by the squared tail operator norm. Only this force can move the common columns outside $Q$. Thus over $T_M$ steps the total off-span head error is bounded by $v\exp(O(T_M))$, with deterministic constants on a high-probability event. With the uniform reference present margin, the head weight and bias errors are bounded by

$$
\exp(O(T_M))\left(N^{-1/2}+\sqrt{\log(T_M+2)/B}+v\right)=o_{\mathbb P}(1).
$$

The bound follows by comparing each empirical step at the reference to its bounded population expectation and applying a fixed Lipschitz estimate to the actual and reference head updates. Absent residuals are Lipschitz even at zero. The estimate closes the bounded-head and margin assumptions by induction. For the rare comparison, embed the ideal focal column as $w_{0,\perp}+\sigma_N QY_t$, with bias $\sigma_N u_t$. The parallel head error acts on the reference projection of size $\sigma_N$. The off-span error acts on the initial perpendicular norm of size $\sqrt v$. Nonexpansiveness along the actual absent tape gives a weight-and-bias error in rare reference units bounded by $\exp(O(T_M))(N^{-1/2}+\sqrt{\log(T_M+2)/B}+\sqrt N v)=o_{\mathbb P}(1)$. Polynomial factors in the number of steps can be absorbed in the exponential. The gain follows because the reference's perpendicular length stays at its initial value $\sqrt v(1+o_{\mathbb P}(1))$. Fresh tail contributions to scores vanish by the small tail rate and the same tail operator norm bound. These comparisons hold uniformly through $T_M$. At a finite step $t$ in this period, the score, bias and gain laws use the reference at $t$ in place of its limit. The pulse formula above uses common convergence.

The same comparison holds for a fixed finite horizon from any fixed common gain, provided the reference is bounded and the step is nonexpansive for the absent focal update. A positive common present margin suffices for the empirical head comparison. With bounded conditional active-amplitude densities it can be replaced by positive reference diagonal gains, by controlling the probability of a present score near the gate. The terminal comparison extends to any fixed common scale whose population reference has a bounded initial segment with positive margins and nonexpansive rare steps and then satisfies the entry condition.

## A certificate from common scale 0.34

For independent common masks at rates $(0.52,0.75,0.30,0.10)$ with amplitudes uniform on $[1/2,1]$, take $L_0=0.34I$, zero bias, and step size $0.06$. Directed interval arithmetic certifies the exact population reference through update 500. The minimum present score through this segment is at least $0.0578$, the maximum common Gram operator norm is at most $1.0296414842$, and the terminal common loss is below $9.637\times 10^{-9}$. The Gram bound gives slack for nonexpansive rare steps throughout the initial segment.

Conditional on $X_i>0$, the signal covariance is diagonal with entries at least $1/48$, and its mean has squared norm at most four. Writing $(w,c)\cdot\bar X$ as a centered term plus $w^\top\mathbb E[X\mid X_i>0]+c$ gives $\lambda\ge1/4800$ using $p_i\ge0.10$ and the inequality $\|w\|^2+c^2\le 2(1+\|\mathbb E[X\mid X_i>0]\|^2)(\|w\|^2+(w^\top\mathbb E[X\mid X_i>0]+c)^2)$. Also $K_*\le\operatorname{tr}\mathbb E[\bar X\bar X^\top]<1.975$. With $a_0=0.5$ these bounds satisfy the entry and step conditions at update 500. They give an absolute upper bound of $0.028$ on all subsequent movement of $L$, so every column sum remains positive from its certified minimum of $0.34$. The open cone of rare projections around the negative all-ones vector again yields strict cutoff and gate comparisons with positive probability.

The [certificate](../../src/competition_goes_wide/experiments/common_basin_certificate.py) enumerates four-feature masks and integrates ReLU moments exactly on each active uniform box. For $s+c^\top U$ with $d$ nonzero coefficients, the $k$th positive-part moment is the alternating endpoint sum of $[s+c^\top U]_+^{k+d}$ divided by $[(k+d)!/k!]\prod_jc_j$. First moments weighted by $U_j$ follow by integration by parts. The implementation then propagates rounding error for 500 steps in the sum of the weight Frobenius and bias Euclidean norms. On the compact region $\|L\|_{\rm op}\le2$, $\|b\|\le1$ with positive present scores, two states have score difference at most $8\|\Delta L\|_F+\|\Delta b\|$ and residual norm at most 11. For $A=\mathbb E[Xr^\top+rX^\top]$ with residual $r$, these bounds give $\|A\|_{\rm op}\le44$ and $\|\Delta A\|_F$ at most four times the score difference. The population step therefore has Lipschitz constant below 32 in the error norm. The script encloses each step at its rounded state and adds that rounding error to 32 times the previous error. It checks compactness and present margins with this error included. The calculation uses input moments and initialization alone. [Reproduction command](../experiments/reproduce.md#width-law)
