import numpy as np

def split_ratings(ratings, test_frac=0.10, seed=0):
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(ratings), dtype=bool)
    users = ratings.groupby("user").size().to_dict()
    items = ratings.groupby("item").size().to_dict()
    for pos in rng.permutation(len(ratings)):
        row = ratings.iloc[pos]
        u, i = row["user"], row["item"]
        if rng.random() < test_frac and users[u] > 1 and items[i] > 1:
            mask[pos] = True
            users[u] -= 1
            items[i] -= 1
    return ratings.iloc[~mask].copy(), ratings.iloc[mask].copy()

def to_matrix(df):
    R = np.full((943, 1682), np.nan)
    R[df.user.to_numpy()-1, df.item.to_numpy()-1] = df.rating.to_numpy()
    return R

def rmse(pred, truth):
    return np.sqrt(np.mean((pred-truth)**2))
