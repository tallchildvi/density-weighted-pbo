# Embedding Space Diagnostics

Diagnostic checks for $L_2$-normalized item embeddings on the unit hypersphere $\mathbb{S}^{d-1}$ prior to running preferential Bayesian optimization experiments.

## Scope

- Structural integrity (finite values, unit-norm compliance, exact and near-duplicate pairs)
- Hyperspherical geometry and anisotropy (PCA spectrum and random-pair cosine distribution)
- Local neighborhood scale (chordal $k$-NN distance quantiles for GP lengthscale selection)
- Prior kernel conditioning and cluster-mass distribution
