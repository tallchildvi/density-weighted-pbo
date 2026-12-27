# Density-Weighted Preferential Bayesian Optimization

Preferential Bayesian optimization (PBO) for cold-start ranking over a finite catalog of items embedded on the unit hypersphere $\mathbb{S}^{d-1}$, given a small budget of pairwise comparisons ($T \le 30$).

## Problem Formulation

Let $\mathcal{X} = \{x_1, \dots, x_N\} \subset \mathbb{S}^{d-1}$ denote $L_2$-normalized item embeddings and $f : \mathcal{X} \to \mathbb{R}$ an unknown latent user utility. At each step, the learner queries a pair $(a, b) \in \mathcal{X}^2$ and observes a noisy binary preference $y \in \{+1, -1\}$ under the probit likelihood:

$$P(a \succ b \mid f) = \Phi\!\left(\frac{f(a) - f(b)}{\sqrt{2}\,\sigma}\right).$$

With a Gaussian process prior $f \sim \mathcal{GP}(0, k)$ and Laplace posterior approximation,

$$f \mid \mathcal{D} \approx \mathcal{N}(\hat{f}, \Sigma), \qquad \Sigma = \bigl(K^{-1} + H_{\text{lik}}(\hat{f})\bigr)^{-1},$$

the objective is to recover the global ranking of $\mathcal{X}$ across the catalog.

## Acquisition Criterion (DW-EIVR)

For a candidate pair $p = (a, b)$ with latent difference $d = f(a) - f(b) \sim \mathcal{N}(\mu_d, s^2)$, noise scale $\sigma_n = \sqrt{2}\,\sigma$, and $z = \mu_d / \sqrt{\sigma_n^2 + s^2}$, the Density-Weighted Expected Integrated Variance Reduction criterion over representatives $\{x_m\}_{m=1}^M$ with cluster-mass weights $w_m > 0$ and exponent $\alpha \in [0, 1]$ is:

$$\operatorname{DW\text{-}EIVR}_{\alpha}(p) = \sum_{m=1}^{M} w_m^{\alpha}\,\frac{c_m^2}{\sigma_n^2 + s^2}\,\frac{\varphi(z)^2}{\Phi(z)\bigl(1 - \Phi(z)\bigr)}, \qquad c_m = \Sigma_{x_m, a} - \Sigma_{x_m, b}.$$

## License

[MIT](LICENSE)
