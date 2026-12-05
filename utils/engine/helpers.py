"""Diagnostics shared by more than one model."""
import numpy as np
from sklearn.decomposition import PCA


def support_vector_pca(ctx, est, X_train):
    """2-D PCA of the balanced training set with the support vectors marked."""
    pca = PCA(n_components=2, random_state=42)
    projected = pca.fit_transform(X_train)
    is_sv = np.zeros(len(projected), dtype=bool)
    is_sv[est.support_] = True
    ctx.write_npz(
        "support_vectors_pca",
        X_train_pca=projected,
        is_support_vector=is_sv,
        y_train=np.asarray(ctx.split.y_train),
        explained_variance_ratio=pca.explained_variance_ratio_,
        n_support=est.n_support_,
    )
