# Ten Digits, or Fewer?

**Can unsupervised learning discover the ten handwritten digits without knowing their labels?**

This project explores the structure of 1,797 handwritten digit images. Rather than imposing ten clusters, we investigate which groups emerge from the data, how reproducible they are, and how closely they correspond to the actual digits.

> The completed experiment selected nine clusters. K-means produced the most stable partition among the pipelines compared at k = 9, while Gaussian Mixture Models agreed more closely with the true digit labels. Stability is not the same as semantic correctness.

## Results at a glance

| Metric | Completed experiment |
| --- | ---: |
| Images | 1,797 |
| Original features | 64 |
| Non-constant features | 61 |
| Principal components | 21 |
| Explained variance retained | ≥90% |
| Selected clusters | **9** |
| K-means stability (mean subsampling ARI) | **0.956** |
| Gaussian null stability | 0.394 |
| Silhouette | 0.217 |
| External ARI | 0.597 |
| NMI | 0.719 |
| Well-recovered digit categories | **6 out of 10** |

**Repository status:** The [committed notebook](notebooks/digits_clustering.ipynb) contains the preliminary 16-cell exploration of pixel activity, scaling and K-means. The completed 51-cell project notebook is a separate version. The completed-experiment results below come from its saved outputs and are not all reproducible from the preliminary notebook alone.

## Dataset

We use the [Scikit-learn Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html): 1,797 grayscale images, each represented by 64 pixel intensities (8 × 8), ranging from 0 to 16. Ground-truth digit labels are withheld during preprocessing, clustering, model selection and cluster naming.

## Experimental pipeline

```mermaid
flowchart TD
    A["Digits dataset: 1797 x 64"] --> B["EDA and pixel activity"]
    B --> C["Feature selection: 61 features"]
    C --> D["Unscaled: PCA 21 components"]
    C --> E["Standardised: PCA 31 components"]
    D --> F["K-means, GMM, Ward: k = 2 to 20"]
    E --> G["Scaling comparison"]
    F --> H["Elbow, Silhouette, BIC"]
    H --> I["Subsampling stability and Gaussian null"]
    G --> I
    I --> J["K-means: 9 clusters"]
    J --> K["Profile and name clusters"]
    K --> L["Reveal labels: ARI, NMI, purity"]
    L --> M["Post-hoc comparison and limitations"]
```

### 1. Exploration and feature selection

Approximately 49% of all pixel values are zero. Three constant pixels (0, 32 and 39) are removed, leaving 61 features. Eleven near-blank pixels are retained because they may still contain information in a small number of images.

### 2. Scaling

All features share the same original intensity scale. Standardisation increases the relative contribution of near-blank pixels from about 0.18% to 18% of total variance, potentially amplifying rare edge-pixel variations.

The preliminary notebook's K-means scan (k = 2–25, without PCA) gives:

| Representation | Best k | Silhouette |
| --- | ---: | ---: |
| Raw pixels | 9 | 0.1891 |
| Standardised pixels | 21 | 0.1614 |

The completed experiment compares both representations after PCA:

| K-means pipeline, k = 9 | Stability | External ARI |
| --- | ---: | ---: |
| Unscaled, 21 PCs | **0.956** | **0.597** |
| Standardised, 31 PCs | 0.749 | 0.446 |

This supports the unscaled pipeline, though the differing PCA dimensions mean the comparison does not isolate scaling alone.

### 3. PCA

Principal Component Analysis creates new features as linear combinations of the original pixels. Retaining at least 90% of variance requires 21 components in unscaled data and 31 in standardised data.

For full-covariance GMM, reducing 61 dimensions to 21 reduces the unique covariance entries per component from 1,891 to 231. K-means partitions before and after PCA remain similar at k = 5, 10 and 15 (ARI 0.973, 0.971 and 0.930 respectively).

### 4. Clustering algorithms

| Algorithm | Approach |
| --- | --- |
| K-means | Nearest centroid; minimises within-cluster squared distances. |
| Gaussian Mixture Model (GMM) | Probabilistic membership using Gaussian components and Expectation-Maximization. |
| Ward agglomerative clustering | Bottom-up hierarchical merging that minimises the increase in within-cluster sum of squares. |

All three algorithms are evaluated for k = 2–20 in the completed experiment.

### 5. Selecting k

| Criterion | Suggested k |
| --- | ---: |
| Elbow | 9 |
| Maximum K-means silhouette | 9 |
| Minimum GMM BIC | 10 |
| K-means stability tie-break | **9** |

We resolve the disagreement using the predefined stability-based rule: if candidates are within 0.03 of the highest stability, select the smaller k. Here, k = 9 has stability 0.956 compared with 0.916 for k = 10.

### 6. Validation

For each of 20 trials, two independently drawn 80% subsamples are clustered separately. Adjusted Rand Index (ARI) compares cluster assignments for the observations shared between the samples.

| Pipeline | k = 8 | k = 9 | k = 10 |
| --- | ---: | ---: | ---: |
| K-means unscaled | 0.870 | **0.956** | 0.916 |
| K-means standardised | 0.689 | 0.749 | 0.783 |
| GMM | 0.787 | 0.787 | 0.770 |
| Ward | 0.761 | 0.838 | 0.805 |
| Single-Gaussian null | 0.382 | 0.394 | 0.373 |

The Gaussian reference is sampled from a single normal distribution with the mean and covariance estimated from the PCA data. K-means with nine clusters and 21 unscaled PCA components is selected. Its stability substantially exceeds the reference, supporting a reproducible partition under the tested methodology rather than proving a unique natural number of categories.

### 7. Cluster profiling

We reconstruct centroids with inverse PCA, inspect sample images, measure ink distribution and use t-SNE for visualisation only. Groups are named before revealing true labels.

| Group | Visual name | Images | Jaccard stability |
| --- | --- | ---: | ---: |
| G1 | Right-hand curls | 406 | 0.987 |
| G2 | Thick upright bar | 222 | 0.960 |
| G3 | Bar on top, stroke down | 213 | 0.941 |
| G4 | Loop at the bottom | 184 | 0.996 |
| G5 | Flat base | 181 | 0.983 |
| G6 | Ring | 180 | 0.996 |
| G7 | Open top, crossbar | 168 | 0.974 |
| G8 | Flag on top, belly below | 151 | 0.945 |
| G9 | Thin stroke with a hook | 92 | 0.925 |

G1 largely splits at k = 10. G9 disperses at k = 8; this warrants careful interpretation, but does not establish that G9 is noise.

## What did we discover?

Only after model selection and cluster naming do we reveal the true labels.

- **Well-recovered digits:** 0, 2, 4, 5, 6 and 7. The project's criterion requires both at least 75% coverage of a digit and at least 75% cluster purity for that digit.
- **Merged digits:** 3 and 9 in G1; 1 and 8 in G2.
- **Split digits:** 1, 5 and 8, using the project's 20% secondary-cluster criterion.
- **Especially pure cluster:** G6 contains 177 zeros among 180 images (98.3% purity).

This is a clustering investigation, not a digit recognition system.

## Stability versus correctness

| Algorithm at k = 9 | Original stability | ARI against true labels |
| --- | ---: | ---: |
| K-means | **0.956** | 0.597 |
| GMM | 0.787 | **0.750** |
| Ward | 0.838 | 0.696 |

An algorithm can repeatedly discover the same groups even when those groups merge different digit categories.

Post-hoc evaluation reveals better agreement with true labels for other cluster counts:

| Algorithm | Best k in range 7–13 | External ARI |
| --- | ---: | ---: |
| K-means | 12 | 0.711 |
| GMM | 13 | 0.777 |
| Ward | 11 | **0.808** |

Ward at k = 11 increases external ARI from 0.597 to 0.808. This retrospective result uses ground truth and therefore does not replace the original unsupervised selection.

## Additional robustness checks

The extended notebook includes separate label-free follow-up tests.

| Check | Mean stability | Trial SD |
| --- | ---: | ---: |
| GMM, one initialisation | 0.787 | 0.114 |
| GMM, eight initialisations | 0.877 | 0.097 |
| K-means, fixed PCA, k = 9 | 0.956 | 0.056 |
| K-means, refit unscaled preprocessing per subsample | 0.970 | 0.011 |
| K-means, refit standardised preprocessing per subsample | 0.775 | 0.089 |

Five independent Gaussian null datasets yield mean stability between 0.366 and 0.455. Using more GMM initialisations improves the fairness of the comparison. Refitting preprocessing tests the stability of the full pipeline. These descriptive statistics are not confidence intervals or measures of classification accuracy.

## Limitations and future work

- Low-resolution images and pixel distances are sensitive to position and writing style.
- PCA preserves variance, not necessarily all information relevant to digit identity.
- A silhouette of 0.217 indicates modest separation, despite high stability.
- Compare different PCA thresholds and equal-dimensional scaled/unscaled representations.
- Investigate different GMM covariance types, spectral clustering, density-based clustering and shape features such as HOG.

These alternative methods are proposed experiments, not reported results. Use label-free criteria for model selection and reserve labels for external evaluation.

## Repository structure

```text
.
├── notebooks/
│   └── digits_clustering.ipynb   # Preliminary analysis
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/saritakoci2026/Unsupervised-Learning---Ten-Digits-or-Fewer-.git
cd Unsupervised-Learning---Ten-Digits-or-Fewer-
python -m pip install -r requirements.txt
jupyter notebook notebooks/digits_clustering.ipynb
```

Run the committed notebook from top to bottom to reproduce the preliminary analyses. The extended notebook is required to reproduce the completed-experiment metrics above. Its saved follow-up checks use Python 3.13.5 and scikit-learn 1.8.0. Results may vary with library versions.

## Conclusion

There are ten digit classes, but our tested representation and stability-based selection favour nine clusters. Six categories are well recovered, while others are merged or split. **Reproducible clustering is not equivalent to semantic correctness.**

---

*Collaborative Project 5 — Unsupervised Learning.*
