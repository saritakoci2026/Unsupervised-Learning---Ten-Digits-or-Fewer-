# Ten Digits, or Fewer?

## Project Overview

This project explores unsupervised learning using the handwritten digits dataset from Scikit-learn.

The goal is to investigate whether clustering algorithms can discover meaningful groups in handwritten digit images without using their true labels during model selection.

The project compares two clustering approaches:

- K-Means
- Gaussian Mixture Models (GMM)

## Dataset

We use the `load_digits` dataset from Scikit-learn.

- 1,797 handwritten digit images
- 64 features per image
- Each image is 8 × 8 pixels
- Pixel values range from 0 to 16

## Project Objectives

1. Explore the dataset and pixel activity.
2. Compare raw and standardized data.
3. Select a suitable number of clusters using unsupervised evaluation metrics.
4. Apply K-Means and Gaussian Mixture Models.
5. Visualize cluster centers as 8 × 8 images.
6. Compare discovered clusters with the true digit labels after model selection.
7. Analyze which digits are correctly identified, merged, or split.

## Evaluation Metrics

- Elbow method (Inertia)
- Silhouette Score
- Bayesian Information Criterion (BIC)
- Cluster-to-digit cross-tabulation

## Project Structure

```text
project-5/
├── notebooks/
├── src/
├── images/
├── README.md
└── requirements.txt
```

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Jupyter Notebook

## Team Project

This project is developed collaboratively as part of an unsupervised learning assignment.