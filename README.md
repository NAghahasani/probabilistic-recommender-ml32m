# Probabilistic Recommender System (Matchbox)

A PyTorch implementation of the probabilistic matrix factorization recommender system from **Chapter 5 ("Making Recommendations")** of *Model-Based Machine Learning* (John Winn et al.), evaluated on the **MovieLens Latest Small** dataset.

This project follows an iterative model-based machine learning workflow—starting from exploratory data analysis and a binary preference model, then progressively extending it to ordinal star-rating prediction and feature-augmented cold-start resolution.

---

## Repository Structure

```text
ml-recommender-ch5/
├── data/                        # MovieLens CSV files (excluded via .gitignore)
├── data_utils.py                # Reproducible 70/30 per-user train/validation split
├── metrics.py                   # Accuracy, MAE, and Average NDCG@5 implementations
├── part1_binary.ipynb           # EDA, binary model, symmetry breaking (2D trait space), evaluation
├── part2_stars_features.ipynb   # Ordinal star-rating model, cold-start diagnosis, feature model
├── part1_results.json           # Saved binary model metrics for cross-model comparison
└── README.md
```

---

## Methodology

All models are trained via **Maximum A Posteriori (MAP)** estimation in PyTorch using Gaussian priors on user/movie biases and latent factors (with trait prior variance $\sigma^2 = 1/\sqrt{T}$ scaled for MAP regularization), evaluated across latent dimensions $T \in \{0, 1, 2, 4, 8, 16\}$.

1. **Binary Recommender (`part1_binary.ipynb`)**
   - Binarizes ratings into *Like* ($\ge 3.0$) and *Dislike* ($\le 2.5$) with a probit likelihood.
   - Demonstrates **symmetry breaking** for $T=2$ by anchoring two reference movies at $(1, 0)$ and $(0, 1)$ to visualize the learned 2D movie trait space.
   - Highlights why binary accuracy saturates and why ranking metrics (`NDCG@5`) motivate using full star ratings.

2. **Ordinal Star-Rating Recommender (`part2_stars_features.ipynb`)**
   - Models all 10 half-star rating levels ($0.5$ to $5.0$) using 9 ordered probit thresholds, fixing the $3.0$-star threshold at $0$ to eliminate translation symmetry with user/movie biases.
   - Evaluates performance using both **MAE** (expected star rating) and **Average NDCG@5**.

3. **Feature-Augmented Ordinal Model & Cold-Start Resolution (`part2_stars_features.ipynb`)**
   - Diagnoses the **cold-start problem** by stratifying validation MAE across movie training-rating counts (`0`, `1`, `2–7`, `8+`).
   - Extracts content features from `movies.csv` (constant term, release-year bins, and normalized multi-hot genres) to predict movie prior means (`traitMean` and `biasMean`), substantially reducing error on unseen and sparsely rated movies.

---

## Experimental Results

### Model Comparison on Seen Validation Movies (`val_seen_df`)

| Latent Traits ($T$) | Binary Accuracy | Binary NDCG@5 | Star-Rating MAE | Star-Rating NDCG@5 | Star + Features MAE | Star + Features NDCG@5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0.8357 | 0.8508 | 0.6584 | 0.8601 | 0.6559 | 0.8585 |
| **1** | 0.8356 | **0.8550** | 0.6564 | 0.8695 | 0.6492 | 0.8691 |
| **2** | 0.8350 | 0.8514 | 0.6586 | 0.8716 | 0.6454 | 0.8766 |
| **4** | 0.8339 | 0.8544 | 0.6544 | 0.8749 | 0.6367 | 0.8796 |
| **8** | **0.8374** | 0.8515 | 0.6501 | **0.8766** | **0.6329** | **0.8849** |
| **16** | 0.8364 | 0.8515 | **0.6489** | 0.8697 | 0.6377 | 0.8791 |

### Cold-Start Resolution on All Validation Movies (`val_all_df`, $T = 16$)

| Training Ratings per Movie | Validation Samples | MAE (Without Features) | MAE (With Features) | Improvement |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 1,322 | 0.8068 | **0.7190** | -0.0878 |
| **1** | 1,051 | 0.7745 | **0.7102** | -0.0643 |
| **2–7** | 4,653 | 0.6896 | **0.6703** | -0.0193 |
| **8+** | 23,498 | 0.6353 | **0.6280** | -0.0073 |

### Key Takeaways
- **Ordinal over Binary:** Moving from binary like/dislike to full ordinal star ratings improved peak `NDCG@5` from `0.8550` to `0.8766`.
- **Content Features Solve Cold Start:** Incorporating release year and genre priors improved overall peak performance (`MAE: 0.6329`, `NDCG@5: 0.8849` at $T=8$) and delivered the largest gains on unseen movies (`0` training ratings: `0.8068` $\rightarrow$ `0.7190`).

---

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/NAghahasani/ml-recommender-ch5.git](https://github.com/NAghahasani/ml-recommender-ch5.git)
   cd ml-recommender-ch5
   ```

2. **Download the dataset:**
   Download the [MovieLens Latest Small](https://grouplens.org/datasets/movielens/) dataset (`ml-latest-small.zip`), extract it, and place `ratings.csv` and `movies.csv` inside a `data/` directory at the repository root.

3. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install numpy pandas matplotlib scipy jupyter
   pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
   ```

4. **Run the notebooks in order:**
   - Open and execute `part1_binary.ipynb` (generates `part1_results.json` and EDA/binary plots).
   - Open and execute `part2_stars_features.ipynb` (trains the ordinal and feature-augmented models and reproduces all comparison plots).