"""KNN on PCA(95%) of robust-scaled, clipped features.

Tuning fits PCA once on the tuning split's training set and searches over KNN on
the projection (as the notebook did); each sweep seed fits a PCA+KNN pipeline.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from utils.data.transforms import LEGACY_CLIP_QUANTILES, LOG_COLS_STANDARD
from utils.engine.spec import ModelSpec, PreprocessingSpec
from utils.engine.tuning import grid_search, grid_tuning_result

MESH_STEP = 0.1


def _pca():
    return PCA(n_components=0.95, random_state=42)


class KNNSpec(ModelSpec):
    key = "knn"
    display_name = "KNN"
    short_name = "KNN"
    family = "basic"
    preprocessing = PreprocessingSpec(
        log1p_cols=LOG_COLS_STANDARD, clip_quantiles=LEGACY_CLIP_QUANTILES,
        scaler="robust", smote_variant="borderline")
    param_grid = {
        "n_neighbors": [3, 5, 7, 9, 11, 15, 21],
        "weights": ["uniform", "distance"],
    }

    def build(self, params, class_weight):
        return Pipeline([("pca", _pca()), ("knn", KNeighborsClassifier(**params))])

    def tune(self, ctx):
        projected = _pca().fit_transform(ctx.split.X_train)
        grid = grid_search(KNeighborsClassifier(), self.param_grid, projected, ctx.split.y_train)
        return grid_tuning_result(grid, note="Grid search on PCA(0.95) of the tuning split.")

    def fit_tuned(self, split, params):
        self._pca_model = _pca()
        X_train = self._pca_model.fit_transform(split.X_train)
        X_test = self._pca_model.transform(split.X_test)
        est = KNeighborsClassifier(**params)
        est.fit(X_train, split.y_train)
        return est, X_train, X_test

    def model_diagnostics(self, ctx, est, X_train, X_test):
        y_pred = np.asarray(est.predict(X_test))
        y_train = np.asarray(ctx.split.y_train)

        # 2-D slice of the decision regions: PC1/PC2 vary, the other components are 0.
        x_min, x_max = X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5
        y_min, y_max = X_test[:, 1].min() - 0.5, X_test[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.arange(x_min, x_max, MESH_STEP),
                             np.arange(y_min, y_max, MESH_STEP))
        mesh = np.zeros((xx.size, X_train.shape[1]))
        mesh[:, 0] = xx.ravel()
        mesh[:, 1] = yy.ravel()
        regions = est.predict(mesh).reshape(xx.shape)
        ctx.write_npz("decision_boundary", xx=xx, yy=yy, regions=regions,
                      test_points=X_test[:, :2], y_true=np.asarray(ctx.split.y_test),
                      y_pred=y_pred,
                      explained_variance_ratio=self._pca_model.explained_variance_ratio_,
                      n_neighbors=est.n_neighbors, weights=np.array(est.weights))

        _, indices = est.kneighbors(X_test)
        purity = np.array([(y_train[indices[i]] == y_pred[i]).mean() for i in range(len(X_test))])
        ctx.write_npz("neighbourhood_purity", purity=purity,
                      y_true=np.asarray(ctx.split.y_test), y_pred=y_pred,
                      n_neighbors=est.n_neighbors)
