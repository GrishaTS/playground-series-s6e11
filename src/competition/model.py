import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from competition.features import ALL_COLS, CatBoostInput, FeatureBuilder


def build_hgb(features: pd.DataFrame, config: dict) -> Pipeline:
    params = {k: v for k, v in config["model"].items() if k != "kind"}
    categorical = [c for c in features if c not in features.select_dtypes(include="number")]
    preprocess = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical,
            )
        ],
        remainder="passthrough",
    )
    mask = [True] * len(categorical) + [False] * (features.shape[1] - len(categorical))
    model = HistGradientBoostingClassifier(
        random_state=config["seed"], categorical_features=mask, **params
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


class GLMBoostClassifier(BaseEstimator, ClassifierMixin):
    """Logistic regression on logit-TE features, then LightGBM boosted from its logit."""

    def __init__(self, C: float = 0.05, lgbm_params: dict | None = None, seed: int = 42):
        self.C = C
        self.lgbm_params = lgbm_params
        self.seed = seed

    @staticmethod
    def _glm_input(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        te = [c for c in X if c.startswith("te__")]
        clipped = X[te].clip(1e-5, 1 - 1e-5)
        X[te] = np.log(clipped / (1 - clipped))
        return X

    def fit(self, X, y):
        from lightgbm import LGBMClassifier

        self.classes_ = np.unique(y)
        self.scaler_ = StandardScaler().fit(self._glm_input(X))
        self.glm_ = LogisticRegression(C=self.C, max_iter=3000)
        self.glm_.fit(self.scaler_.transform(self._glm_input(X)), y)
        base = self._glm_logit(X)
        params = self.lgbm_params or {}
        self.gbm_ = LGBMClassifier(random_state=self.seed, verbose=-1, n_jobs=-1, **params)
        self.gbm_.fit(X, y, init_score=base)
        return self

    def _glm_logit(self, X):
        return self.glm_.decision_function(self.scaler_.transform(self._glm_input(X)))

    def predict_proba(self, X):
        z = self._glm_logit(X) + self.gbm_.predict(X, raw_score=True)
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])


NEW_KINDS = {"realmlp", "glmboost", "lgbm", "xgb", "catboost", "logreg", "extratrees", "hgb"}


def build_featured(config: dict) -> Pipeline:
    kind = config["model"]["kind"]
    params = {k: v for k, v in config["model"].items() if k != "kind"}
    seed = config["seed"]
    pre = config.get("preprocess") or {}
    if kind == "catboost":
        from catboost import CatBoostClassifier

        steps = [
            (
                "features",
                CatBoostInput(
                    cat_cols=config.get("model_cat_features", list(ALL_COLS)),
                    freq=pre.get("freq", False),
                    digits=pre.get("digits", False),
                    flag_count=pre.get("flag_count", False),
                ),
            ),
        ]
        cat_cols = config.get("model_cat_features", list(ALL_COLS))
        model = CatBoostClassifier(
            random_seed=seed,
            verbose=0,
            thread_count=-1,
            allow_writing_files=False,
            cat_features=list(cat_cols),
            **params,
        )
        return Pipeline([*steps, ("model", model)])
    steps = [("features", FeatureBuilder(**pre, seed=seed))]
    if kind == "realmlp":
        from pytabkit import RealMLP_TD_Classifier

        model = RealMLP_TD_Classifier(random_state=seed, verbosity=0, **params)
    elif kind == "glmboost":
        model = GLMBoostClassifier(
            C=params.pop("C", 0.05), lgbm_params=params.pop("lgbm", None), seed=seed
        )
    elif kind == "lgbm":
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(random_state=seed, verbose=-1, n_jobs=-1, **params)
    elif kind == "xgb":
        from xgboost import XGBClassifier

        model = XGBClassifier(random_state=seed, tree_method="hist", n_jobs=-1, **params)
    elif kind == "logreg":
        steps.append(("scale", StandardScaler()))
        model = LogisticRegression(max_iter=2000, **params)
    elif kind == "extratrees":
        model = ExtraTreesClassifier(random_state=seed, n_jobs=-1, **params)
    else:
        model = HistGradientBoostingClassifier(random_state=seed, **params)
    return Pipeline([*steps, ("model", model)])


def build_model(features: pd.DataFrame, config: dict) -> Pipeline:
    kind = config["model"].get("kind")
    if kind in NEW_KINDS and (kind != "hgb" or "preprocess" in config):
        return build_featured(config)
    if kind == "hgb":
        return build_hgb(features, config)
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in features if column not in numeric]
    preprocess = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler())]),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent", missing_values=pd.NA)),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LogisticRegression(random_state=config["seed"], **config["model"])),
        ]
    )
