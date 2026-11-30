import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

FLOAT_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]
INT_COLS = [
    "txn_count_last_24h",
    "card_age_months",
    "customer_age",
    "cvv_retry_count",
    "time_of_day_hour",
    "day_of_week",
    "prior_disputes",
]
STR_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
ALL_COLS = FLOAT_COLS + INT_COLS + STR_COLS + BOOL_COLS
NUMERIC_COLS = FLOAT_COLS + INT_COLS + BOOL_COLS


DIGIT_KEYS = ["int", "r1", "cents", "sig1", "sig2", "len"]


def _digit_key(values: pd.Series, kind: str) -> pd.Series:
    x = values.to_numpy(dtype="float64")
    cents = np.round(np.abs(x) * 100).astype("int64")
    if kind == "int":
        out = cents // 100
    elif kind == "r1":
        out = np.round(x, 1)
    elif kind == "cents":
        out = cents % 100
    elif kind in ("sig1", "sig2"):
        text = pd.Series(cents.astype(str)).str.lstrip("0")
        return text.str[: 1 if kind == "sig1" else 2].set_axis(values.index)
    else:
        return values.astype(str).str.len().astype(str)
    return pd.Series(out, index=values.index).astype(str)


def _key(X: pd.DataFrame, item: str) -> pd.Series:
    if "__" in item:
        col, kind = item.split("__")
        return _digit_key(X[col], kind)
    return X[item].astype(str)


def _keys(X: pd.DataFrame, cols) -> pd.Series:
    key = _key(X, cols[0])
    for item in cols[1:]:
        key = key + "|" + _key(X, item)
    return key


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Numeric feature frame; everything target-dependent is fit on the fit rows only."""

    def __init__(
        self,
        freq: bool = False,
        digits: bool = False,
        flag_count: bool = False,
        te: bool = False,
        te_pairs: list[list[str]] | None = None,
        te_digits: bool = False,
        freq_digits: bool = False,
        seed: int = 42,
    ):
        self.freq = freq
        self.digits = digits
        self.flag_count = flag_count
        self.te = te
        self.te_pairs = te_pairs
        self.te_digits = te_digits
        self.freq_digits = freq_digits
        self.seed = seed

    def _te_specs(self) -> list[tuple[str, list[str]]]:
        if not self.te:
            return []
        specs = [(f"te__{c}", [c]) for c in ALL_COLS]
        specs += [(f"te__{a}__{b}", [a, b]) for a, b in (self.te_pairs or [])]
        if self.te_digits:
            specs += [(f"te__{c}__{k}", [f"{c}__{k}"]) for c in FLOAT_COLS for k in DIGIT_KEYS]
        return specs

    def _fit(self, X: pd.DataFrame, y) -> pd.DataFrame | None:
        self.ordinal_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.ordinal_.fit(X[STR_COLS].astype(str))
        self.n_fit_ = len(X)
        self.freq_ = {}
        if self.freq:
            for col in ALL_COLS:
                self.freq_[col] = X[col].value_counts() / len(X)
        if self.freq_digits:
            for col in FLOAT_COLS:
                for kind in DIGIT_KEYS:
                    self.freq_[f"{col}__{kind}"] = _digit_key(X[col], kind).value_counts() / len(X)
        self.te_ = []
        columns = {}
        for name, cols in self._te_specs():
            enc = TargetEncoder(
                target_type="binary",
                smooth="auto",
                cv=StratifiedKFold(5, shuffle=True, random_state=self.seed),
            )
            values = enc.fit_transform(_keys(X, cols).to_frame("k"), y)
            columns[name] = values[:, 0]
            self.te_.append((name, cols, enc))
        return pd.DataFrame(columns, index=X.index) if columns else None

    def fit(self, X, y):
        self._fit(X, y)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        te_train = self._fit(X, y)
        return self._build(X, te_train)

    def transform(self, X):
        te = None
        if self.te_:
            te = pd.DataFrame(
                {
                    name: enc.transform(_keys(X, cols).to_frame("k"))[:, 0]
                    for name, cols, enc in self.te_
                },
                index=X.index,
            )
        return self._build(X, te)

    def _build(self, X: pd.DataFrame, te: pd.DataFrame | None) -> pd.DataFrame:
        parts = {col: X[col].to_numpy(dtype="float64") for col in NUMERIC_COLS}
        codes = self.ordinal_.transform(X[STR_COLS].astype(str))
        for i, col in enumerate(STR_COLS):
            parts[col] = codes[:, i].astype("float64")
        if self.freq:
            for col in ALL_COLS:
                values = X[col].map(self.freq_[col]).fillna(0.0)
                parts[f"freq__{col}"] = values.to_numpy(dtype="float64")
        if self.freq_digits:
            for col in FLOAT_COLS:
                for kind in DIGIT_KEYS:
                    key = _digit_key(X[col], kind).map(self.freq_[f"{col}__{kind}"])
                    parts[f"freq__{col}__{kind}"] = key.fillna(0.0).to_numpy(dtype="float64")
        if self.digits:
            for col in FLOAT_COLS:
                cents = np.round(np.abs(X[col].to_numpy(dtype="float64")) * 100).astype("int64")
                parts[f"dig__{col}__cents"] = (cents % 100).astype("float64")
                parts[f"dig__{col}__dec1"] = ((cents // 10) % 10).astype("float64")
                parts[f"dig__{col}__int10"] = ((cents // 100) % 10).astype("float64")
                parts[f"dig__{col}__int100"] = ((cents // 100) % 100).astype("float64")
        if self.flag_count:
            total = X[BOOL_COLS].to_numpy(dtype="float64").sum(axis=1)
            total += (X["cvv_retry_count"].to_numpy() > 0) + (X["prior_disputes"].to_numpy() > 0)
            parts["flag_count"] = total.astype("float64")
        out = pd.DataFrame(parts, index=X.index)
        if te is not None:
            out = pd.concat([out, te], axis=1)
        return out


class CatBoostInput(BaseEstimator, TransformerMixin):
    """Raw columns for CatBoost: cat_cols as strings, the rest numeric, plus optional extras."""

    def __init__(
        self,
        cat_cols: list[str] | None = None,
        freq: bool = False,
        digits: bool = False,
        flag_count: bool = False,
    ):
        self.cat_cols = cat_cols
        self.freq = freq
        self.digits = digits
        self.flag_count = flag_count

    def fit(self, X, y=None):
        self.cat_cols_ = list(ALL_COLS if self.cat_cols is None else self.cat_cols)
        self.extra_ = None
        if self.freq or self.digits or self.flag_count:
            self.extra_ = FeatureBuilder(
                freq=self.freq, digits=self.digits, flag_count=self.flag_count
            ).fit(X, y)
        return self

    def transform(self, X):
        out = {}
        for col in ALL_COLS:
            if col in self.cat_cols_:
                out[col] = X[col].astype(str).astype(object)
            elif col in STR_COLS:
                out[col] = X[col].astype(str).astype(object)
            else:
                out[col] = X[col].to_numpy(dtype="float64")
        frame = pd.DataFrame(out, index=X.index)
        if self.extra_ is not None:
            built = self.extra_.transform(X)
            extra = [c for c in built if c.startswith(("freq__", "dig__")) or c == "flag_count"]
            frame = pd.concat([frame, built[extra]], axis=1)
        return frame
