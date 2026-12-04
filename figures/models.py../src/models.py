import numpy as np

def baseline(R):
    mu = np.nanmean(R)
    b_user = np.nanmean(R-mu, axis=1)
    b_user = np.nan_to_num(b_user)
    residual = R-mu-b_user[:, None]
    count = (~np.isnan(R)).sum(axis=0)
    b_item = np.divide(np.nansum(residual, axis=0), count,
                       out=np.zeros(R.shape[1]), where=count>0)
    return mu, b_user, b_item

def baseline_matrix(R):
    mu, bu, bi = baseline(R)
    return mu+bu[:, None]+bi[None, :]

def rank_k(U, s, Vt, k):
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

def iterative_svd_predict(R, k, n_iter=15):
    known = ~np.isnan(R)
    B = baseline_matrix(R)
    X = np.where(known, R-B, 0.)
    for _ in range(n_iter):
        U,s,Vt = np.linalg.svd(X, full_matrices=False)
        L = rank_k(U,s,Vt,k)
        X = np.where(known,R-B,L)
    return B+L
