import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


class Cleaning(BaseEstimator, TransformerMixin):
    def __init__(self, track):
        self.track = track

    def fit(self, X, y=None):
        return self

    def _numeric(self, s):
        s = s.astype("string").str.strip().str.replace(",", "", regex=False)
        s = s.replace({"": pd.NA, "NA": pd.NA, "N/A": pd.NA, "null": pd.NA, "None": pd.NA, "--": pd.NA, "unknown": pd.NA, "Unknown": pd.NA, "error": pd.NA, "ERR_READ": pd.NA, "corrupt_sensor": pd.NA})
        extracted = s.str.extract(r"([-+]?(?:\d+\.?\d*|\.\d+))", expand=False)
        return pd.to_numeric(extracted, errors="coerce")

    def _category(self, s):
        s = s.astype("string").str.strip().str.lower()
        s = s.replace({"": pd.NA, "na": pd.NA, "n/a": pd.NA, "null": pd.NA, "none": pd.NA, "--": pd.NA, "unknown": pd.NA})
        return s.astype(object).where(s.notna(), np.nan)

    def transform(self, X):
        X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if self.track == "gridvolt":
            num = ["ambient_temp_c", "relative_humidity_pct", "solar_irradiance_wm2", "industrial_activity_index", "voltage_kv", "power_factor", "hour_of_day"]
            for c in num:
                X[c] = self._numeric(X[c]) if c in X else np.nan
            X["substation_zone"] = self._category(X["substation_zone"]) if "substation_zone" in X else np.nan
            if "is_weekend" in X:
                b = self._category(X["is_weekend"])
                X["is_weekend"] = b.map({"yes": 1, "true": 1, "1": 1, "1.0": 1, "no": 0, "false": 0, "0": 0, "0.0": 0})
            else:
                X["is_weekend"] = np.nan
            X["hour_sin"] = np.sin(2 * np.pi * X["hour_of_day"] / 24)
            X["hour_cos"] = np.cos(2 * np.pi * X["hour_of_day"] / 24)
            X["temp_squared"] = X["ambient_temp_c"] ** 2
            X["temp_humidity"] = X["ambient_temp_c"] * X["relative_humidity_pct"]
            cols = num + ["is_weekend", "hour_sin", "hour_cos", "temp_squared", "temp_humidity", "substation_zone"]
            return X.reindex(columns=cols)
        if self.track == "payshield":
            num = ["txn_amount_usd", "txn_velocity_1h", "txn_velocity_24h", "geo_distance_km", "device_trust_score", "ip_proxy_risk_index", "account_age_days", "failed_auth_attempts"]
            for c in num:
                X[c] = self._numeric(X[c]) if c in X else np.nan
            X["is_cross_border"] = self._category(X["is_cross_border"]) if "is_cross_border" in X else np.nan
            X["is_cross_border"] = X["is_cross_border"].map({"yes": 1, "true": 1, "1": 1, "1.0": 1, "no": 0, "false": 0, "0": 0, "0.0": 0})
            X["merchant_category"] = self._category(X["merchant_category"]) if "merchant_category" in X else np.nan
            X["velocity_ratio"] = X["txn_velocity_1h"] / (X["txn_velocity_24h"] + 1)
            X["amount_log"] = np.log1p(X["txn_amount_usd"].clip(lower=0))
            X["auth_amount_interaction"] = X["failed_auth_attempts"] * X["amount_log"]
            X["device_proxy_interaction"] = (100 - X["device_trust_score"]) * X["ip_proxy_risk_index"]
            cols = num + ["is_cross_border", "velocity_ratio", "amount_log", "auth_amount_interaction", "device_proxy_interaction", "merchant_category"]
            return X.reindex(columns=cols)
        num = ["annual_spend_usd", "purchase_frequency_yr", "avg_basket_size_usd", "days_since_last_order", "discount_affinity_pct", "return_rate_pct", "app_session_mins_wk"]
        for c in num:
            X[c] = self._numeric(X[c]) if c in X else np.nan
        X["preferred_channel"] = self._category(X["preferred_channel"]) if "preferred_channel" in X else np.nan
        X["loyalty_tier"] = self._category(X["loyalty_tier"]) if "loyalty_tier" in X else np.nan
        X["annual_spend_log"] = np.log1p(X["annual_spend_usd"].clip(lower=0))
        X["basket_log"] = np.log1p(X["avg_basket_size_usd"].clip(lower=0))
        cols = num + ["annual_spend_log", "basket_log", "preferred_channel", "loyalty_tier"]
        return X.reindex(columns=cols)


class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.columns_ = list(X.select_dtypes(include=np.number).columns)
        self.lower_ = X[self.columns_].quantile(self.lower)
        self.upper_ = X[self.columns_].quantile(self.upper)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns_:
            X[c] = X[c].clip(self.lower_[c], self.upper_[c])
        return X


def _make_preprocessor(numeric_cols, categorical_cols):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols)
    ], remainder="drop", sparse_threshold=0)


def _grid_pipeline():
    numeric = ["ambient_temp_c", "relative_humidity_pct", "solar_irradiance_wm2", "industrial_activity_index", "voltage_kv", "power_factor", "hour_of_day", "is_weekend", "hour_sin", "hour_cos", "temp_squared", "temp_humidity"]
    categorical = ["substation_zone"]
    return Pipeline([
        ("clean", Cleaning("gridvolt")),
        ("clip", QuantileClipper(0.005, 0.995)),
        ("prep", _make_preprocessor(numeric, categorical)),
        ("model", ExtraTreesRegressor(n_estimators=350, min_samples_leaf=2, max_features=0.9, random_state=42, n_jobs=-1))
    ])


def train_gridvolt(X_train: pd.DataFrame, y_train: pd.Series):
    y = Cleaning("gridvolt")._numeric(pd.Series(y_train, index=X_train.index))
    valid = y.notna()
    X = X_train.loc[valid].copy()
    y = y.loc[valid].astype(float)
    if len(y) == 0:
        raise ValueError("No valid numeric target values in y_train")
    lo, hi = y.quantile(0.005), y.quantile(0.995)
    y = y.clip(lo, hi)
    model = _grid_pipeline()
    model.fit(X, y)
    return model


def predict_gridvolt(model, X_test: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(X_test), dtype=float).reshape(-1)


def _pay_pipeline():
    numeric = ["txn_amount_usd", "txn_velocity_1h", "txn_velocity_24h", "geo_distance_km", "device_trust_score", "ip_proxy_risk_index", "account_age_days", "failed_auth_attempts", "is_cross_border", "velocity_ratio", "amount_log", "auth_amount_interaction", "device_proxy_interaction"]
    categorical = ["merchant_category"]
    return Pipeline([
        ("clean", Cleaning("payshield")),
        ("clip", QuantileClipper(0.005, 0.995)),
        ("prep", _make_preprocessor(numeric, categorical)),
        ("model", RandomForestClassifier(n_estimators=350, max_features=0.9, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1))
    ])


def train_payshield(X_train: pd.DataFrame, y_train: pd.Series):
    y = pd.to_numeric(pd.Series(y_train, index=X_train.index), errors="coerce")
    valid = y.isin([0, 1])
    X = X_train.loc[valid].copy()
    y = y.loc[valid].astype(int)
    if y.nunique() < 2:
        model = _pay_pipeline()
        model.fit(X, y)
        return {"pipeline": model, "threshold": 0.5}
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    candidate = _pay_pipeline()
    candidate.fit(X_fit, y_fit)
    probs = candidate.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.15, 0.61, 0.025)
    scores = [f1_score(y_val, (probs >= t).astype(int), zero_division=0) for t in thresholds]
    threshold = float(thresholds[int(np.argmax(scores))])
    final_model = _pay_pipeline()
    final_model.fit(X, y)
    return {"pipeline": final_model, "threshold": threshold}


def predict_payshield(model, X_test: pd.DataFrame) -> np.ndarray:
    probs = model["pipeline"].predict_proba(X_test)[:, 1]
    return (probs >= model["threshold"]).astype(int).reshape(-1)


def _shop_pipeline():
    numeric = ["annual_spend_usd", "purchase_frequency_yr", "avg_basket_size_usd", "days_since_last_order", "discount_affinity_pct", "return_rate_pct", "app_session_mins_wk", "annual_spend_log", "basket_log"]
    categorical = ["preferred_channel", "loyalty_tier"]
    return Pipeline([
        ("clean", Cleaning("shopsphere")),
        ("clip", QuantileClipper(0.01, 0.99)),
        ("prep", _make_preprocessor(numeric, categorical)),
        ("model", KMeans(n_clusters=5, n_init=20, max_iter=400, random_state=42, algorithm="lloyd"))
    ])


def train_shopsphere(X_train: pd.DataFrame):
    model = _shop_pipeline()
    model.fit(X_train, None)
    return model


def predict_shopsphere(model, X_test: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(X_test), dtype=int).reshape(-1)


# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX #

import re
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score



def _clean_numeric_series(series):

    s = series.astype("string").str.strip()

    missing_tokens = {
        "": pd.NA,
        "na": pd.NA,
        "n/a": pd.NA,
        "null": pd.NA,
        "none": pd.NA,
        "--": pd.NA,
        "unknown": pd.NA,
        "error": pd.NA,
        "err_read": pd.NA,
        "corrupt_sensor": pd.NA,
    }
    s = s.mask(s.str.lower().isin(missing_tokens), pd.NA)

    def normalize_commas(value):
        if pd.isna(value):
            return value

        value = str(value).replace("$", "").replace("₹", "").replace("€", "")
        value = value.replace("£", "").replace(" ", "")


        if "," in value and "." in value:
            value = value.replace(",", "")
        elif "," in value:
          
            if re.search(r",\d{1,2}$", value):
                value = value.replace(",", ".")
            else:
                value = value.replace(",", "")

        return value

    s = s.map(normalize_commas).astype("string")


    extracted = s.str.extract(
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
        expand=False
    )
    return pd.to_numeric(extracted, errors="coerce")


def _clean_category_series(series):
    s = series.astype("string").str.strip().str.lower()
    invalid = ["", "na", "n/a", "null", "none", "--", "unknown"]
    s = s.mask(s.isin(invalid), pd.NA)
    return s.astype(object).where(s.notna(), np.nan)


def _clean_binary_series(series):
    s = _clean_category_series(series)
    mapping = {
        "yes": 1, "true": 1, "1": 1, "1.0": 1,
        "no": 0, "false": 0, "0": 0, "0.0": 0
    }
    return s.map(mapping)



class FeatureCleaner(BaseEstimator, TransformerMixin):

    def __init__(self, track):
        self.track = track

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        if self.track == "gridvolt":
            numeric = [
                "ambient_temp_c",
                "relative_humidity_pct",
                "solar_irradiance_wm2",
                "industrial_activity_index",
                "voltage_kv",
                "power_factor",
                "hour_of_day",
            ]

            for col in numeric:
                if col in X:
                    X[col] = _clean_numeric_series(X[col])
                else:
                    X[col] = np.nan

            if "substation_zone" in X:
                X["substation_zone"] = _clean_category_series(X["substation_zone"])
            else:
                X["substation_zone"] = np.nan

            if "is_weekend" in X:
                X["is_weekend"] = _clean_binary_series(X["is_weekend"])
            else:
                X["is_weekend"] = np.nan

            hour = X["hour_of_day"]
            X["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
            X["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
            X["temp_squared"] = X["ambient_temp_c"] ** 2
            X["temp_humidity"] = (
                X["ambient_temp_c"] * X["relative_humidity_pct"]
            )
            X["temp_solar_interaction"] = (
                X["ambient_temp_c"] * X["solar_irradiance_wm2"]
            )

            columns = numeric + [
                "is_weekend",
                "hour_sin",
                "hour_cos",
                "temp_squared",
                "temp_humidity",
                "temp_solar_interaction",
                "substation_zone",
            ]
            return X.reindex(columns=columns)

        if self.track == "payshield":
            numeric = [
                "txn_amount_usd",
                "txn_velocity_1h",
                "txn_velocity_24h",
                "geo_distance_km",
                "device_trust_score",
                "ip_proxy_risk_index",
                "account_age_days",
                "failed_auth_attempts",
            ]

            for col in numeric:
                if col in X:
                    X[col] = _clean_numeric_series(X[col])
                else:
                    X[col] = np.nan

            if "is_cross_border" in X:
                X["is_cross_border"] = _clean_binary_series(X["is_cross_border"])
            else:
                X["is_cross_border"] = np.nan

            if "merchant_category" in X:
                X["merchant_category"] = _clean_category_series(X["merchant_category"])
            else:
                X["merchant_category"] = np.nan

            X["velocity_ratio"] = (
                X["txn_velocity_1h"] /
                (X["txn_velocity_24h"].abs() + 1.0)
            )
            X["amount_log"] = np.log1p(
                X["txn_amount_usd"].clip(lower=0)
            )
            X["auth_amount_interaction"] = (
                X["failed_auth_attempts"] * X["amount_log"]
            )
            X["device_proxy_interaction"] = (
                (100.0 - X["device_trust_score"]) *
                X["ip_proxy_risk_index"]
            )
            X["cross_border_amount"] = (
                X["is_cross_border"] * X["amount_log"]
            )

            columns = numeric + [
                "is_cross_border",
                "velocity_ratio",
                "amount_log",
                "auth_amount_interaction",
                "device_proxy_interaction",
                "cross_border_amount",
                "merchant_category",
            ]
            return X.reindex(columns=columns)

        if self.track == "shopsphere":
            numeric = [
                "annual_spend_usd",
                "purchase_frequency_yr",
                "avg_basket_size_usd",
                "days_since_last_order",
                "discount_affinity_pct",
                "return_rate_pct",
                "app_session_mins_wk",
            ]

            for col in numeric:
                if col in X:
                    X[col] = _clean_numeric_series(X[col])
                else:
                    X[col] = np.nan

            for col in ["preferred_channel", "loyalty_tier"]:
                if col in X:
                    X[col] = _clean_category_series(X[col])
                else:
                    X[col] = np.nan

            X["annual_spend_log"] = np.log1p(
                X["annual_spend_usd"].clip(lower=0)
            )
            X["basket_log"] = np.log1p(
                X["avg_basket_size_usd"].clip(lower=0)
            )
            X["orders_per_month"] = X["purchase_frequency_yr"] / 12.0
            X["spend_per_order"] = (
                X["annual_spend_usd"] /
                (X["purchase_frequency_yr"].abs() + 1.0)
            )

            columns = numeric + [
                "annual_spend_log",
                "basket_log",
                "orders_per_month",
                "spend_per_order",
                "preferred_channel",
                "loyalty_tier",
            ]
            return X.reindex(columns=columns)

        raise ValueError("track must be 'gridvolt', 'payshield', or 'shopsphere'")



class QuantileClipper(BaseEstimator, TransformerMixin):

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        if not 0 <= self.lower < self.upper <= 1:
            raise ValueError("Require 0 <= lower < upper <= 1")

        values = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(values, self.lower, axis=0)
        self.upper_ = np.nanquantile(values, self.upper, axis=0)
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.clip(values, self.lower_, self.upper_)

def _make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _build_pipeline(track, estimator):
    if track == "gridvolt":
        numeric = [
            "ambient_temp_c", "relative_humidity_pct",
            "solar_irradiance_wm2", "industrial_activity_index",
            "voltage_kv", "power_factor", "hour_of_day",
            "is_weekend", "hour_sin", "hour_cos",
            "temp_squared", "temp_humidity", "temp_solar_interaction",
        ]
        categorical = ["substation_zone"]

    elif track == "payshield":
        numeric = [
            "txn_amount_usd", "txn_velocity_1h", "txn_velocity_24h",
            "geo_distance_km", "device_trust_score",
            "ip_proxy_risk_index", "account_age_days",
            "failed_auth_attempts", "is_cross_border",
            "velocity_ratio", "amount_log", "auth_amount_interaction",
            "device_proxy_interaction", "cross_border_amount",
        ]
        categorical = ["merchant_category"]

    else:
        numeric = [
            "annual_spend_usd", "purchase_frequency_yr",
            "avg_basket_size_usd", "days_since_last_order",
            "discount_affinity_pct", "return_rate_pct",
            "app_session_mins_wk", "annual_spend_log", "basket_log",
            "orders_per_month", "spend_per_order",
        ]
        categorical = ["preferred_channel", "loyalty_tier"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clipper", QuantileClipper(lower=0.01, upper=0.99)),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", _make_one_hot_encoder()),
    ])

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop"
    )

    return Pipeline([
        ("features", FeatureCleaner(track)),
        ("preprocessing", preprocessing),
        ("model", estimator),
    ])




def train_gridvolt(X_train: pd.DataFrame, y_train: pd.Series):

    y = _clean_numeric_series(pd.Series(y_train, index=y_train.index))
    valid = y.notna() & np.isfinite(y)

    X = X_train.loc[valid].copy()
    y = y.loc[valid].astype(float)

    estimator = ExtraTreesRegressor(
        n_estimators=400,
        max_features=0.9,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model = _build_pipeline("gridvolt", estimator)
    model.fit(X, y)
    return model


def predict_gridvolt(model, X_test: pd.DataFrame) -> np.ndarray:
    predictions = model.predict(X_test)
    return np.asarray(predictions, dtype=float).reshape(-1)



def train_payshield(X_train: pd.DataFrame, y_train: pd.Series):

    y = pd.to_numeric(
        pd.Series(y_train, index=y_train.index),
        errors="coerce"
    )

    valid = y.notna() & y.isin([0, 1])
    X = X_train.loc[valid].copy()
    y = y.loc[valid].astype(int)

    estimator = RandomForestClassifier(
        n_estimators=350,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    threshold = 0.50
    can_split = (
        len(y) >= 100 and
        y.nunique() == 2 and
        y.value_counts().min() >= 2
    )

    if can_split:
        X_fit, X_valid, y_fit, y_valid = train_test_split(
            X, y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        validation_model = _build_pipeline("payshield", estimator)
        validation_model.fit(X_fit, y_fit)

        probabilities = validation_model.predict_proba(X_valid)[:, 1]

        best_f1 = -1.0
        for candidate in np.arange(0.10, 0.81, 0.01):
            predictions = (probabilities >= candidate).astype(int)
            score = f1_score(
                y_valid,
                predictions,
                zero_division=0
            )
            if score > best_f1:
                best_f1 = score
                threshold = float(candidate)

    final_model = _build_pipeline("payshield", estimator)
    final_model.fit(X, y)

    return {
        "pipeline": final_model,
        "threshold": threshold
    }


def predict_payshield(model, X_test: pd.DataFrame) -> np.ndarray:

    pipeline = model["pipeline"]
    threshold = model["threshold"]

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return predictions.reshape(-1)



def train_shopsphere(X_train: pd.DataFrame):

    estimator = KMeans(
        n_clusters=5,
        init="k-means++",
        n_init=20,
        max_iter=500,
        random_state=42
    )

    model = _build_pipeline("shopsphere", estimator)
    model.fit(X_train)
    return model


def predict_shopsphere(model, X_test: pd.DataFrame) -> np.ndarray:
    """Assign unseen shoppers to the five learned cohorts."""

    predictions = model.predict(X_test)
    return np.asarray(predictions, dtype=int).reshape(-1)




if __name__ == "__main__":
    print("model.py loaded successfully.")
    print("Available functions:")
    print("1. train_gridvolt / predict_gridvolt")
    print("2. train_payshield / predict_payshield")
    print("3. train_shopsphere / predict_shopsphere")