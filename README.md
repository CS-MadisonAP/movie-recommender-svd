# movie-recommender-svd
Predicting movie ratings using SVD and low-rank matrix approximations

# Movie Recommendation System Using SVD

MATH 344L — Applied Linear Algebra Lab  
Fall 2026  
Group Member: Madison Putman

## Overview
The purpose of this project is to investigate how singular value
decomposition (SVD) and low-rank matrix approximations can be used
to predict missing movie ratings.

Our best observed model was iterative SVD at a rank of 5, which
produced an RMSE of 0.9206. This was approximately a 3.55%
improvement over our strongest baseline.

![Model Comparison](figures/hero.png)

## Dataset
We used the MovieLens 100K dataset, which contains:

- 943 users
- 1,682 movies
- 100,000 known ratings
- Approximately 93.70% missing matrix entries
- 90,032 training ratings
- 9,968 testing ratings

Missing ratings were represented using NaN rather than zero.

## Methodology

We first created a ratings matrix and separated the known
ratings into training and testing sets. We then constructed
baseline models to establish a benchmark for prediction accuracy.

Three SVD-based models were investigated:

1. Model 1: Fill missing ratings with movie averages.
2. Model 2: Subtract the baseline before applying SVD.
3. Model 3: Iteratively update missing residuals using SVD.

Root mean squared error (RMSE) was used to compare the
accuracy of the models. A lower RMSE indicates more accurate
predictions.

## Results
| Model | Test RMSE |
|---|---:|
| Always 3 stars | 1.251564 |
| Overall average | 1.134885 |
| User average | 1.042573 |
| Movie average | 1.028426 |
| User + movie baseline | 0.954489 |
| Model 1 (k = 10) | 0.972571 |
| Model 2 (k = 10) | 0.925637 |
| Iterative SVD (k = 5) | 0.920599 |

## Effect of Rank on Prediction Accuracy

![Rank and Prediction Error](figures/rmse_vs_k.png)

Increasing the rank did not necessarily improve prediction
accuracy. Higher ranks can capture unnecessary details and
noise within the ratings matrix, resulting in overfitting.

## Hidden Factors and Recommendations
SVD was also used to investigate underlying patterns in user
preferences and generate personalized movie recommendations.

Using Model 2 at a rank of 10, the system recommended five
movies for User 1 that were not rated in the training matrix.

## Repository Organization

- notebooks/01_ratings_matrix.ipynb
- notebooks/02_baselines.ipynb
- notebooks/03_low_rank.ipynb
- notebooks/04_hidden_factors.ipynb
- notebooks/05_hero_figure.ipynb
- src/evaluate.py
- src/models.py
- figures/hero.png
- figures/rmse_vs_k.png

## How to Run
1. Open the notebooks in Google Colab.
2. Run the notebooks in numerical order.
3. Select Runtime > Run all for each notebook.
4. Review the generated results and visualizations.

The MovieLens dataset is downloaded automatically and is not
distributed within this repository.

## Conclusion
Our results suggest that low-rank matrix approximations can
improve movie rating predictions when combined with appropriate
baseline models. Iterative SVD produced the lowest observed
prediction error among the models tested.

One limitation is that different ranks were compared using the
test set. A separate validation set would allow for a more
independent evaluation of the selected model.

## References
- GroupLens Research. MovieLens 100K Dataset.
  https://grouplens.org/datasets/movielens/100k/
- MATH 344L course notes and project milestone instructions.
- NumPy, Pandas, and Matplotlib documentation.
