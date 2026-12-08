import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.preprocessing import build_preprocessor


def log_target(regressor):
    """Model uczy się na log(1 + cena), a przewiduje z powrotem w USD."""
    return TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)


def full_pipeline(X, regressor, log=False):
    """Preprocessing z etapu 2 + model (opcjonalnie z logarytmem ceny) w jednym obiekcie."""
    model = log_target(regressor) if log else regressor
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("model", model),
    ])


def poly_pipeline(X, regressor, poly_cols, degree, log=False):
    """Jak full_pipeline, ale z dodatkowymi cechami wielomianowymi z wybranych kolumn."""
    poly_branch = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scaler_after", StandardScaler()),
    ])
    prep = ColumnTransformer([
        ("base", build_preprocessor(X), list(X.columns)),
        ("poly", poly_branch, poly_cols),
    ])
    model = log_target(regressor) if log else regressor
    return Pipeline([
        ("prep", prep),
        ("model", model),
    ])


def coefficients_table(pipeline):
    """Wagi wytrenowanego modelu liniowego z logarytmem ceny, przeliczone na % zmiany ceny."""
    names = pipeline["prep"].get_feature_names_out()
    coefs = pipeline["model"].regressor_.coef_
    table = pd.DataFrame({
        "waga": coefs,
        "zmiana ceny %": (np.exp(coefs) - 1) * 100,
    }, index=names)
    return table.sort_values("zmiana ceny %")