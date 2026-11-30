from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from competition.features import ALL_COLS, BOOL_COLS, FLOAT_COLS, INT_COLS, STR_COLS, FeatureBuilder
from competition.model import build_model


def make_frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    data = {c: np.round(rng.uniform(0, 100, n), 2) for c in FLOAT_COLS}
    data.update({c: rng.integers(0, 6, n) for c in INT_COLS})
    data.update({c: rng.choice(["a", "b", "c"], n) for c in STR_COLS})
    data.update({c: rng.random(n) < 0.3 for c in BOOL_COLS})
    frame = pd.DataFrame(data)[ALL_COLS]
    y = (rng.random(n) < 0.1 + 0.3 * frame["is_new_merchant"]).astype(int)
    return frame, y


def test_feature_builder_shapes_and_unseen():
    X, y = make_frame()
    pairs = [["velocity_score", "auth_method"]]
    fb = FeatureBuilder(freq=True, digits=True, flag_count=True, te=True, te_pairs=pairs)
    out = fb.fit_transform(X, y)
    assert len(out) == len(X)
    assert not out.isna().any().any()
    assert all(dt == "float64" for dt in out.dtypes)
    assert out.shape[1] == 24 + 24 + 24 + 1 + 24 + 1
    assert "te__velocity_score__auth_method" in out and "dig__amount_usd__cents" in out
    assert out["freq__card_type"].between(0, 1).all()
    assert out["freq__card_type"].groupby(X["card_type"]).first().sum() == pytest.approx(1)
    test = X.head(5).copy()
    test["card_type"] = "zzz"
    test["amount_usd"] = -1.234
    res = fb.transform(test)
    assert (res["card_type"] == -1).all()
    assert (res["freq__card_type"] == 0).all() and (res["freq__amount_usd"] == 0).all()
    assert not res.isna().any().any()
    assert res.shape[1] == out.shape[1]


def test_feature_builder_plain():
    X, y = make_frame(300)
    assert FeatureBuilder().fit(X, y).transform(X).shape == (300, 24)


CONFIGS = [
    "lgbm_p1",
    "lgbm_p2",
    "xgb_p2",
    "catboost_raw",
    "logreg_p2",
    "extratrees_p2",
    "glmboost_p2",
]


@pytest.mark.parametrize("name", CONFIGS)
def test_new_kinds_fit(name):
    lib = {
        "lgbm": "lightgbm",
        "glmboost": "lightgbm",
        "xgb": "xgboost",
        "catboost": "catboost",
    }.get(name.split("_")[0])
    if lib:
        pytest.importorskip(lib)
    config = yaml.safe_load((Path(__file__).parents[1] / f"configs/{name}.yaml").read_text())
    params = config["model"]
    for section in (params, params.get("lgbm") or {}):
        for key in ("n_estimators", "iterations"):
            if key in section:
                section[key] = 20
    X, y = make_frame()
    model = build_model(X, config).fit(X, y)
    proba = model.predict_proba(X.head(50))
    assert proba.shape == (50, 2) and np.isfinite(proba).all()
