# Embedding Space Diagnostics

Diagnostic checks for $L_2$-normalized item embeddings on the unit hypersphere $\mathbb{S}^{d-1}$ prior to running preferential Bayesian optimization experiments.

## Scope

- Structural integrity and metadata alignment (finite values, unit-norm compliance, exact and normalized duplicate counts)
- Hyperspherical geometry and isotropy (PCA explained variance spectrum and random-pair cosine distribution)
- Semantic coherence (same-artist vs. random pairwise cosine similarity)
- Full-catalog 2D visualization (`openTSNE`, cosine metric, PCA initialization)
- Density heterogeneity, RBF kernel coverage/conditioning, and cluster-mass skew on the deduplicated 8D catalog

## 1. Integrity and Alignment

Catalog metadata (`186,174` rows) aligns one-to-one with all three embedding matrices (`8D`, `12D`, `16D`).

| Space | Rows | Dim | Non-finite | Zero-norm | Norm (min / med / max) | Exact vector duplicates |
| --- | ---: | ---: | ---: | ---: | :---: | ---: |
| 8D | 186,174 | 8 | 0 | 0 | 1.0 / 1.0 / 1.0 | 4 |
| 12D | 186,174 | 12 | 0 | 0 | 1.0 / 1.0 / 1.0 | 4 |
| 16D | 186,174 | 16 | 0 | 0 | 1.0 / 1.0 / 1.0 | 4 |

In the metadata, **30,972 rows (16.6%)** are normalized `(artist_0, title)` duplicates (e.g., remixes, remasters, or alternate versions of the same song after stripping parenthetical tags and trailing version suffixes). Candidate pools should be deduplicated on this key in downstream experiments.

## 2. Isotropy and PCA Spectrum

Computed over all `186,174` clean shared rows and `50,000` shared random pairs (`seed = 42`).

| Space | PC max (%) | PC min (%) | Participation ratio | Effective dim fraction | Cosine mean | Cosine std | q05 | q50 | q95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **8D** | **32.44** | **5.38** | **5.59** | **0.698** | **0.027** | **0.420** | **-0.637** | **0.009** | **0.745** |
| 12D | 36.43 | 0.72 | 5.38 | 0.449 | 0.198 | 0.385 | -0.488 | 0.235 | 0.783 |
| 16D | 39.12 | 0.02 | 5.03 | 0.314 | 0.186 | 0.403 | -0.548 | 0.238 | 0.780 |

![PCA explained variance and random-pair cosine similarity](figures/pca_and_cosine.png)

- Adding dimensions beyond 8 does **not** increase effective dimensionality: the participation ratio actually *decreases* (`5.59 → 5.38 → 5.03`), while the trailing components collapse (`0.72%` in 12D and `0.02%` in 16D).
- Random-pair cosine similarities in `8D` are approximately symmetric, bell-shaped, and centered near zero (`mean = 0.027`, `median = 0.009`), whereas `12D` and `16D` drift toward positive values (`median = 0.235` and `0.238`), indicating mild cone collapse.

## 3. Same-Artist vs. Random Similarity

Pairwise cosine similarity comparing `10,000` same-`artist_0` pairs (distinct normalized titles to exclude duplicate/remix versions of the same track, sampled uniformly across eligible artists) against `10,000` random different-artist pairs (shared pair indices across all three spaces, `seed = 42`).

| Space | Pairs / group | Same-artist median (IQR) | Random median (IQR) | ROC-AUC |
| --- | ---: | :---: | :---: | ---: |
| 8D | 10,000 | 0.761 (0.397) | -0.0001 (0.631) | 0.883 |
| 12D | 10,000 | 0.813 (0.272) | 0.223 (0.554) | 0.895 |
| 16D | 10,000 | 0.805 (0.284) | 0.225 (0.581) | 0.888 |

![Same-artist vs random cosine similarity histograms](figures/artist_coherence.png)

All three spaces strongly separate same-artist tracks from random pairs (`ROC-AUC = 0.883–0.895`). Although `12D` shows a slightly higher AUC (`+0.012` over `8D`) due to tighter intra-artist spread, `8D` preserves a wider median gap (`0.761` vs. `0.590`) without positive cone collapse.

**Caveat:** `genre_0` was included as an encoder input, and tracks by the same artist typically share a genre. This check therefore measures combined artist + genre coherence rather than pure artist identity; it is still retained as a baseline sanity check confirming that semantically similar tracks receive high cosine similarity.

## 4. Full-Catalog 2D t-SNE (`8D`)

Based on the geometry checks above, **`8D` is selected as the primary embedding space** for downstream experiments. We project all `186,174` tracks with `openTSNE` (`perplexity = 30`, `metric = "cosine"`, `initialization = "pca"`, `seed = 42`).

![Full 8D t-SNE log-density and top-8 genre_0](figures/tsne_density_and_genres.png)

![Full 8D t-SNE colored by raw audio features](figures/tsne_audio_features.png)

- **Global structure and density:** The projection forms a single, largely continuous manifold rather than isolated, sharply separated clusters. The 2D log-density map indicates relatively even coverage with modest local density variation (dense peaks alongside sparser pockets and crevices).
- **Genre alignment:** Related genres occupy coherent neighboring regions (e.g., `classical` and `baroque` on the upper left; `hip hop` and `atl hip hop` on the upper right; `album rock` toward the bottom), while broader categories such as `pop` and `dance pop` remain more dispersed.
- **Audio-feature gradients:** Smooth global gradients appear across `acousticness`, `loudness`, `energy`, and `danceability`, while `valence` and `tempo` form medium-scale local patches. This confirms that the embeddings capture continuous acoustic properties beyond discrete `genre_0` labels alone.
- **Caveat:** t-SNE is a 2D nonlinear projection that preserves local neighborhoods and does **not** preserve global distances, true ambient density, or relative cluster sizes. It is interpreted qualitatively alongside the quantitative checks above rather than as standalone proof of isotropy.

## 5. Deduplication, Density Heterogeneity, and Kernel Conditioning (`8D`)

After deterministic deduplication on normalized `(artist_0, title)` (preferring higher `track_popularity`, then shorter raw `track_name`, preserving rows with empty keys), the cleaned `8D` catalog contains **`157,308` tracks** (`28,866` duplicates removed; `2,446` empty-key rows preserved; `1` exact vector duplicate remaining).

### Chordal Distance Scale and Consolidation Check

Measured on `50,000` random pairs and `2,000` random query tracks (`seed = 42`):

- **Random-pair chordal distances** `[q05, q25, q50, q75, q95]`: `[0.7024, 1.1444, 1.4085, 1.6146, 1.8124]` (orthogonal reference on $\mathbb{S}^7$: $\sqrt{2} \approx 1.4142$).
- **BoTorch consolidation check (`consolidate_atol = 1e-4`):** `0 / 2,000` (`0.000%`) tracks have a nearest neighbor closer than `1e-4`.
- **20-NN chordal radius (`r20`):** `q05 = 0.0842`, `q50 = 0.2148`, `q95 = 0.3497` (**`q95 / q05 = 4.15×`**).

### RBF Kernel Coverage and Conditioning

Mean kernel coverage $\bar{k}(x_i) = \frac{1}{|\mathcal{S}|} \sum_{x_j \in \mathcal{S}} k(x_i, x_j)$ against a `5,000`-track reference sample, and prior RBF kernel spectrum on a `1,000`-track pool (`jitter = 1e-6`):

| Lengthscale $\ell$ | $\bar{k}$ q05 | $\bar{k}$ q50 | $\bar{k}$ q95 | $\bar{k}$ q95/q05 | $\lambda_{\min}$ | $\lambda_{\max}$ | $\kappa(K)$ | off-diag q50 / q95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.45 | 0.0285 | 0.0483 | 0.0870 | **3.05×** | 1.05e-05 | 78.94 | 7.54e+06 | 0.007 / 0.313 |
| 0.70 | 0.1667 | 0.1961 | 0.2323 | 1.39× | 1.16e-06 | 204.74 | 1.77e+08 | 0.130 / 0.619 |
| 1.00 | 0.3826 | 0.4134 | 0.4428 | 1.16× | 1.00e-06 | 415.24 | 4.13e+08 | 0.367 / 0.790 |

### Cluster-Mass Skew (`MiniBatchKMeans`, `n_init = 3`, `batch_size = 4,096`)

| $M$ | min | median | max | max/min | Gini | Bottom 10% share | Top 10% share |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 670 | 1,440 | 4,094 | 6.1× | 0.194 | 5.6% | 19.4% |
| 250 | 177 | 581 | 1,947 | 11.0× | 0.230 | 4.7% | 20.0% |
| 500 | 70 | 287 | 1,364 | 19.5× | 0.252 | 4.3% | 21.4% |

### Takeaways for DW-EIVR

- The catalog satisfies the **necessary precondition** for density-weighted acquisition: substantial density variation (`r20 q95/q05 = 4.15×`; at `M = 500`, the top 10% of clusters hold `21.4%` of tracks vs. `4.3%` for the bottom 10%, a **`5.0×`** imbalance).
- This yields a testable hypothesis for downstream `PairwiseGP` benchmarks: density weighting in DW-EIVR should show its strongest contrast against unweighted criteria at narrower lengthscales (`ell = 0.45`, where $\bar{k}$ varies `3.05×` and $K$ is better conditioned) and diminish as `ell` increases (`0.70` → `1.39×`, `1.00` → `1.16×`).
- These geometry checks do **not** by themselves prove DW-EIVR outperforms BALD or EUBO; empirical comparison is deferred to closed-loop `PairwiseGP` evaluation.