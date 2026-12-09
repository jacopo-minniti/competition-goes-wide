# Width in sparse ordinary training with recurring features

A finite sequence of sparse SGD batches has an exact large-dimension limit for the outputs used in that sequence. The limit starts at Gaussian initialization, allows input features to recur, and keeps the force from every unused output. It predicts acquisition and retention using the realized batches or by averaging over batches drawn from the data law. Width enters through the feature inventory divided by width. The derivation works with arbitrary firing probabilities.

## Regime and scope

Use the [tied autoencoder](../modeling.md) with active amplitudes uniform on $[1/2,1]$, independent masks, freely trained weights and biases, and minibatch SGD on the batch-mean, coordinate-sum loss. All columns start independently at entry variance $v/N$ with zero biases, where $v$ is fixed. Take $M,N\to\infty$ with $M/N\to\alpha\in(1,\infty)$. Hold the batch sizes, number of updates, and step sizes fixed in this limit.

Condition on a finite list of input examples, including any probes whose outputs are being predicted. Let $J$ be the set of feature indices used in that list. A feature can be used on many of the examples, and multiple features can be active on the same example. Independence of initialization and data allows conditioning on the whole list. When $\sum_i p_i$ is bounded, a fixed list has a bounded expected number of active indices. The fixed-list conclusions therefore extend to sampling such lists, by truncating their size and conditioning on the co-activation pattern. An active target must have nonzero preactivation in the limiting training state for the gradient to converge at that sample. For a fresh continuously distributed active amplitude this holds almost surely if the corresponding own gain is positive. Absence poses no such condition because its gated residual is continuous at zero.

This is a finite-training result. Its exactness does not control how quickly the limit applies as the number of examples and recurring directions approaches or exceeds width. For $L$ ordinary iid examples the expected number of distinct input features is $\sum_i[1-(1-p_i)^L]$. This is a more direct way to assess the regime than a power-law exponent. After the earlier 2,400 batches of 128 at either frequency profile, essentially all 128 inputs have appeared even though only three are active per example on average. Applying this approximation to those widths would require control in that longer-history regime.

## Predicting the trained state

Start with the orthonormal span of the initial columns indexed by $J$. Their coordinate matrix $W$ converges to $\sqrt v I$ there. Extend this span during training when encoder updates create new directions. Represent an unused output by random variables $(y,c)$, its projection onto that span and its bias, both multiplied by $\sqrt N$. Initially $y$ is a vector of independent $\mathcal N(0,v)$ coordinates and $c=0$. The expectation over $(y,c)$ below describes the distribution of unused columns, including how they have moved under earlier batches.

Given one example $x$ on $J$, set $h=Wx$. The residual $r$ on used outputs is the ordinary gated residual and the scaled residual on the unused output is $\rho_x=[h^\top y+c]_+$. The encoder force in the current span is

$$
e(x)=Wr+\alpha\,\mathbb E[y\rho_x].
$$

For each $\rho_x$ in the batch, take its residual after projection onto the span of earlier requests in $L^2$ of the unused-output distribution. A nonzero residual gives a new direction. Write $u$ for the residual normalized to $\mathbb E[u^2]=1$. Extend each unused output by the coordinate

$$
y_{\rm new}=\sqrt{v/\alpha}\,u+\sqrt v\,Z,
\qquad Z\sim\mathcal N(0,1)\text{ independent of the previous coordinates}.
$$

In this direction the encoder force on any example in the batch is $\sqrt{\alpha v}\,\mathbb E[\rho_x u]$. Pad the pre-update $h$ and $W$ with zeros in the new directions. With bars denoting batch means and $b$ the biases of the used outputs, the updates are

$$
\begin{aligned}
W^+&=W-2\eta\,\overline{hr^\top+e(x)x^\top},&
b^+&=b-2\eta\,\overline r,\\
y^+&=y-2\eta\,\overline{h\rho_x},&
c^+&=c-2\eta\,\overline{\rho_x}.
\end{aligned}
$$

The resulting predictions on the used outputs converge in probability to the ordinary full SGD predictions conditional on the list. This is a limit of full training. The unused outputs are active in the gradient even though their targets on the list are zero.

**Proof.** Write $m=M-|J|$ and let $\mathcal G$ be the initial matrix of standard Gaussian entries for those $m$ columns, before multiplying by $\sqrt{v/N}$. Updates to an unused column come only from the decoder and are combinations of past hidden vectors. Its component outside the currently revealed hidden span therefore comes entirely from initialization. Conditional on the projections into that span and on previously revealed encoder forces, the remaining Gaussian map has standard independent entries between the two orthogonal complements. One complement is in hidden space, outside the revealed directions. The other is in the space of the $m$ unused outputs, perpendicular to the earlier request vectors. Initially this follows by independence of the Gaussian used and unused columns.

At a new request, remove its component in the already revealed output subspace. Call the remainder $r_\perp\in\mathbb R^m$ and write $u_{\rm fin}=r_\perp/\|r_\perp\|$. Applying the unrevealed Gaussian matrix to this unit vector gives a fresh standard Gaussian vector $z$ in the remaining hidden directions. The perpendicular encoder force is $\sqrt v\,\|r_\perp\|z/N$. Its length converges to $\sqrt{\alpha v}(\mathbb E[(\rho_x-\operatorname{proj}\rho_x)^2])^{1/2}$. Normalize $z$ to get the new hidden direction. The newly revealed scaled row across unused outputs has conditional distribution

$$
\sqrt v\left(\|z\|u_{\rm fin}+P_{\rm rem}Z_{\rm row}\right).
$$

Here $P_{\rm rem}$ projects off the earlier output queries and $u_{\rm fin}$, and $Z_{\rm row}$ is an independent vector of $m$ standard normals. This follows by splitting a Gaussian matrix into its action along $u_{\rm fin}$ and its independent orthogonal part, then revealing one row of that remaining part. The still-unseen block retains the Gaussian law on the two smaller complements, closing the induction. Because $\|z\|/\sqrt N\to1$ and $m/N\to\alpha$, the first term gives $\sqrt{v/\alpha}\,u$ in empirical distribution. Removing finitely many directions from $Z_{\rm row}$ has vanishing empirical mean squared cost. The current-span force converges by empirical averaging, as do the inner products used to project requests. ReLU is Lipschitz, so this finite sequence of projections, residual evaluations, and linear updates propagates the empirical convergence and the used-column limits.

If a request has zero limiting residual, its unrevealed contribution to the encoder has vanishing norm since $\|r_\perp\|=o_{\mathbb P}(\sqrt m)$ and the Gaussian matrix has operator norm $O_{\mathbb P}(\sqrt N+\sqrt m)$. Skip that reveal in an auxiliary sequence. The resulting difference from full SGD vanishes over the fixed horizon. The initial operator norm is bounded in probability, the sparse examples have bounded norms on a fixed list, and each SGD update is locally Lipschitz along the comparison when positive-target logits are away from zero. The zero-target residual is already Lipschitz. This justifies skipping requests with zero limiting residual without imposing any constraint on ordinary training.

## A clean width term for acquisition

Consider a focal feature that has yet to appear before the exposure. Although it can receive an absence gradient, in the unscaled limit its column retains gain $v$, and its bias and overlaps with all current background inputs vanish. To see this in the recursion, include the focal column in $J$ from the beginning. All pretraining hidden vectors are perpendicular to its initial axis. That coordinate of the unused-output distribution is a centered independent Gaussian and does not enter the pretraining requests. The projected encoder force in the focal axis is therefore zero. The updates preserve these facts by induction.

The focal readout opens on its first active input because its logit tends to $va>0$. Width can still affect learning from that input. Let $a$ be its pulse amplitude and $h_x$ the background hidden vector at pulse start. Define $s_x=h_x^\top y+c$ from an unused output. Encoding the focal input adds $vaZ$ to this output's scaled logit, with $Z$ independent standard normal. For a pulse of size $\epsilon$ and a same-background sham, the difference in focal own gain at the end of the pulse is $\epsilon Q_\alpha+O(\epsilon^2)$ in the dimension limit, with

$$
Q_\alpha=8v(1-v)\,\overline{a^2}-4\alpha v^2\Gamma_\alpha,
\qquad
\Gamma_\alpha=\overline{a^2\mathbb E\Phi(s_x/(va))}.
$$

Here $\Phi$ is the standard normal CDF. The first term comes equally from the two paths of the focal reconstruction loss. The second comes from the many unused outputs whose targets are zero. Gaussian integration by parts gives $\mathbb E[Z(s_x+vaZ)_+]=va\,\mathbb E\Phi(s_x/(va))$, which supplies the projection of their joint encoder force onto the focal column. At initialization $\Gamma_\alpha=\overline{a^2}/2$. After pretraining the recursion determines $\Gamma_\alpha$ from the inputs and schedule. It can itself vary with width, so a fixed $1/N$ penalty after pretraining would require further control of that coefficient.

There is a strict ordering of **active-MSE acquisition** at the start of training. Put $K_\alpha=8v(1-v)-2\alpha v^2$. At initialization the first-order exposed-minus-sham change in the focal logit on a probe $(a',x')$ is

$$
K_\alpha\left(a'\overline{a^2}+x'^\top\overline{a x}\right)+2(1-v)\overline a
$$

per unit pulse step, where $x$ is the pulse background. Indeed, the used columns start orthogonal, and the unused encoder contribution in their span is $\alpha v h/2$ by Gaussian symmetry. Any newly created perpendicular directions have no first-order effect on the Gram entries. Since the probe is active, its leading MSE improvement averages the displayed expression times $2(1-v)a'$. For $0<v<1$ this strictly increases with width for any fixed sparse, co-active pulse and probe list. For two fixed aspect ratios and a fixed pretraining list it remains strict at sufficiently small total pretraining step size. The finite sequence of updates and the pulse derivative are continuous there, since all positive-target logits start strictly open, and the zero-target residual is Lipschitz. This ordering concerns a short training budget.

## What survives a gap

For the same pulse about an unseen focal feature, the exposed bias and its overlaps on the fixed background list are $O(\epsilon)$ away from the sham throughout a fixed absent gap in the dimension limit. The sham keeps the focal column isolated in that limit. The $O(\epsilon)$ bound follows by comparing the paired ordinary updates, which are locally Lipschitz on the fixed gap trajectory at positive-target logits away from zero. Thus both the signed background contribution $C$ and the false output $f=[C+b]_+$ in the exposed branch are $O(\epsilon)$. The exact SGD gain update is

$$
\Delta q=-4\eta\,\overline{Cf}+4\eta^2\|\overline{hf}\|^2=O(\epsilon^2).
$$

The pulse's gain change survives the gap at order $\epsilon$. Active reconstruction can still lose an order-$\epsilon$ benefit through the bias and overlaps. The recursion follows these jointly, so a gain law alone does not impose a ranking on retained active MSE.

There is also a smaller, finite-width scale. Before first exposure, the dormant-output distribution predicts the law of the focal bias multiplied by $\sqrt N$, together with its background score on the same scale. Conditional on the pretraining inputs, a column unused during pretraining has the empirical law of the other unused columns by permutation symmetry. The empirical mean squared convergence applies to its scaled projections and bias. A weak pulse can be comparable to this $N^{-1/2}$ offset in a finite model. Taking the dimension limit at fixed pulse size discards that scale from the unscaled retention prediction.

[Ordinary SGD check](../experiments/sparse-competition.md)
