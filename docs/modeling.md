# Sparse-feature autoencoder

## Data

An example is a vector $z\in\mathbb R^M$ of nonnegative feature amplitudes. Let $N$ be the hidden width and $\kappa=\mathbb E\lVert z\rVert_0$ the expected number of active features per example. Several features can be active together. The finite experiments so far use $1<\kappa\ll N<M$. The planned shared-capacity benchmark uses $N\ge M$.

Draw masks $m_i\sim\operatorname{Bernoulli}(p_i)$ and amplitudes $a_i\sim\operatorname{Uniform}(a_{\min},1)$ independently across features and examples. Set $z_i=m_i a_i$. Rank 1 is the most frequent feature, with

$$
p_i=\min\{1,c\,i^{-\beta}\},\qquad \sum_{i=1}^{M}p_i=\kappa,\qquad \beta\ge0.
$$

Choose $c$ to hold $\kappa$ fixed when changing the skew. At $\beta=0$ the rates are uniform. The power law gives a broad range of frequencies without dividing the inventory into two groups. Results may also be stated for a general vector of feature probabilities. [Liu, Liu, and Gore, Section 3](https://arxiv.org/html/2505.10465#S3)

The reported results use $a_{\min}=1/2$. With this positive amplitude floor, $q_i a_{\min}+C_i+b_i>0$ suffices to open the readout for every active amplitude on a given background.

## Competition controls

- **Co-occurrence.** The default has independent masks, so $\Pr(m_i=m_j=1)-p_ip_j=0$ for distinct features. Co-activations still occur. Planned tests will vary the joint mask law while holding the marginal rates fixed.
- **Overlap.** Independent Gaussian columns have zero mean signed overlap initially. Individual overlaps are generally nonzero and evolve freely. Planned tests will vary the distribution of signed overlaps at initialization or use a labeled geometry intervention to isolate their effects.
- **Width.** Vary $N$ at fixed feature inventory and data law by default. Keep the scope of each theorem explicit. Changing the co-occurrence or overlap regime may require a separate proof.

## Architecture and ordinary training

Use a tied-weight autoencoder with a linear bottleneck and a ReLU readout. [Elhage et al., *Toy Models of Superposition*](https://transformer-circuits.pub/2022/toy_model/index.html)

$$
h=Wz,\qquad \hat z=[W^\top h+b]_+,\qquad
W\in\mathbb R^{N\times M},\quad b\in\mathbb R^M.
$$

Here $[\cdot]_+$ is elementwise ReLU. Train $W$ and $b$ by minibatch SGD on the per-example sum of squared reconstruction errors, averaged over the batch. All output coordinates contribute, including those with zero targets. Every entry of $W$ is trainable and its gradient includes both the encoder and the decoder paths. The normalized population MSE is $M^{-1}\mathbb E\lVert\hat z-z\rVert_2^2$. The results use the sum across coordinates, which differs by a constant factor in the learning rate or gradient-flow time. The baseline uses zero initial biases and entries of $W(0)$ drawn independently from $\mathcal N(0,\sigma^2/N)$ within a width. Pairing across widths reuses prefixes of one Gaussian draw and rescales them.

Orthogonality of input means that the $M$ feature coordinates are distinct standard basis vectors. Independence of the masks is a separate assumption about which coordinates fire together. Learned feature vectors are the columns $w_i$ of $W$ in $\mathbb R^N$. They are unconstrained and their overlaps evolve during training. For each readout,

$$
\hat z_i=[q_i z_i+C_i+b_i]_+,\qquad
q_i=\lVert w_i\rVert^2,\qquad
C_i=\sum_{j\ne i}g_{ij}z_j,\qquad g_{ij}=w_i^\top w_j.
$$

The own gain $q_i$ multiplies the feature's amplitude. The signed learned overlap $g_{ij}$ is how much a unit of feature $j$ contributes to output $i$ before rectification. Cross-talk $C_i$ sums those contributions for the background on a given example. For a measure of direction independent of column length, use $g_{ij}/\sqrt{q_iq_j}$ when both norms are positive. Exposure frequency, co-occurrence, and the ReLU gate determine how much a given overlap matters for learning. Squared overlap alone loses the sign and cannot tell us whether the readout will activate.

We call it **superposition** when multiple recoverable features share directions in the hidden representation. One direct way to demonstrate storage in superposition is to find more than $N$ features meeting a stated reconstruction or response criterion while controlling false activations. Nonzero overlap can drive interference even before a feature meets that criterion.

Full exact reconstruction is impossible for $N<M$. Since all $p_i>0$, there is a continuous all-active region with positive probability. If reconstructed exactly there, all output gates are open and the affine map must have slope $W^\top W=I_M$. Individual features can still be recovered well at multiple widths.

For $N\ge M$, orthonormal columns and zero bias achieve zero loss on this input law. The shared-capacity comparison across such widths is planned. [Capacity guarantees](theory/capacity.md)

## Gap experiments and readouts

An exposure is an update whose batch contains feature $i$. An absence gap consists of consecutive batches with $z_i=0$ for every example. For iid training and a batch of size $B$, the probability of such a batch is $(1-p_i)^B$. State both the sample and batch scale when translating a controlled gap into a natural exposure schedule. With independent masks, conditioning on absence leaves the background distribution unchanged.

Use paired exposed and sham models with identical initial parameters and backgrounds. The rare coordinate differs during the pulse. The models then receive identical gap batches. Across widths, reuse the background examples and held-out probes. The matched-retention experiment also clones the post-pulse states to isolate the loss on the absent focal output. [Retention experiment](experiments/retention.md)

| Measure | What it tests |
| --- | --- |
| Active MSE, $A_i=\mathbb E[(\hat z_i-z_i)^2\mid z_i>0]$ | Actual reconstruction when the feature is present, including background and bias. |
| Absent MSE, $F_i=\mathbb E[\hat z_i^2\mid z_i=0]$ | False activation when the feature is absent. |
| Unconditional coordinate MSE, $p_iA_i+(1-p_i)F_i$ | Combined error for output $i$. Total model MSE averages this across outputs. |
| Paired active response | On the same background $x$, compare $\hat z_i(a_+,x)-\hat z_i(a_-,x)$ with $a_+-a_-$, for two distinct active amplitudes. When both readouts are open the difference equals $q_i(a_+-a_-)$. Report gate failures as part of the evaluation. |

For a chosen probe error, define the exposure benefit as control error minus exposed error. Acquisition concerns the benefit just after the exposure or the exposures needed to reach a fidelity criterion. Retention concerns the benefit left after a gap relative to its immediate post-exposure value. Always report the absolute initial and remaining benefits. A retained fraction is unstable if the initial benefit is near zero.
