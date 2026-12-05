# Movie Recommendation Systems

This Python case study compares four models that predict how a user would rate a movie. It uses the [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) dataset and the Surprise library.

## Models

| Model | How it predicts ratings |
| --- | --- |
| Random baseline (`NormalPredictor`) | Draws predictions from a distribution estimated from the training ratings. |
| User-based collaborative filtering (`KNNBasic`) | Uses ratings from users with similar rating patterns. |
| Item-based collaborative filtering (`KNNBasic`) | Uses the user's ratings for similar movies. |
| Matrix factorization (`SVD`) | Represents users and movies with latent factors learned from observed ratings. |

## Evaluation

The notebook compares root mean squared error (**RMSE**) using five-fold cross-validation. Lower RMSE means predicted ratings are closer to observed ratings.

| Model | Approximate RMSE in the notebook |
| --- | ---: |
| Random baseline | 1.50 |
| User-based collaborative filtering | 0.98 |
| Item-based collaborative filtering | 0.97 |
| Matrix factorization | **0.93** |

The notebook also computes **precision and recall at k** using a relevance threshold of 3.5. It ranks predictions for user–movie pairs in the test set and shows up to five movies per user.

## Run the notebook

1. Download [`4_1_CM.ipynb`](4_1_CM.ipynb). Before opening it in Jupyter or Colab, use a text editor to remove the trailing comma immediately after the closing brace of the `metadata` object with ID `THOxwxcBkpzV`. This fixes the notebook's JSON syntax.
2. For local use, install Jupyter and the dependencies in a Python 3 environment.

   ```bash
   python -m pip install jupyter pandas matplotlib scikit-surprise
   ```

   In Colab, install the dependencies from a notebook cell. Once `scikit-surprise` is installed, skip the original setup cell that installs `surprise==0.1`.
3. Run the cells in order through the top-N predictions section to reproduce the main comparison. Surprise downloads MovieLens 100K the first time it loads `ml-100k`.

The final exploration varies `cv`, the number of cross-validation folds. Set the number of neighbors with the `k` argument to `KNNBasic`.
