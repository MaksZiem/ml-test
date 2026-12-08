import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import validation_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data import get_split
from src.evaluation import CV, compare_models, plot_validation_curve
from src.models import full_pipeline, poly_pipeline
from src.preprocessing import remove_outliers

pd.set_option("display.width", 140)
pd.set_option("display.float_format", lambda x: f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3f}")

TWO_FEATURES = ["GrLivArea", "OverallQual"]                  # do demonstracji stopnia wielomianu
POLY_COLS = ["OverallQual", "GrLivArea", "TotalBsmtSF"]      # 3 najsilniejsze cechy liczbowe


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    # ---------- 1. Dane ----------
    section("1. Dane")
    X_train, X_test, y_train, y_test = get_split()
    X_train, y_train = remove_outliers(X_train, y_train)
    print(f"X_train {X_train.shape}. Test {X_test.shape} dalej czeka nietknięty.")

    # ---------- 2. Jakie kolumny tworzy PolynomialFeatures ----------
    section("2. Co robi PolynomialFeatures (stopień 2, dwie cechy)")
    poly = PolynomialFeatures(degree=2, include_bias=False)
    example = poly.fit_transform(X_train[TWO_FEATURES].head(3))
    print(pd.DataFrame(example, columns=poly.get_feature_names_out(), index=X_train.index[:3]).to_string())
    for d in [2, 3]:
        n = PolynomialFeatures(degree=d, include_bias=False).fit(X_train[POLY_COLS]).n_output_features_
        print(f"3 cechy, stopień {d}: {n} kolumn")
    n_all = PolynomialFeatures(degree=2, include_bias=False).fit(pd.DataFrame([[0.0] * 253])).n_output_features_
    print(f"253 cechy, stopień 2: {n_all:,} kolumn")

    # ---------- 3. Krzywa walidacji: stopień wielomianu ----------
    section("3. Krzywa walidacji: stopień wielomianu (GrLivArea + OverallQual)")
    curve_model = Pipeline([
        ("select", ColumnTransformer([("two", "passthrough", TWO_FEATURES)])),
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(include_bias=False)),
        ("model", LinearRegression()),
    ])
    degrees = list(range(1, 9))
    train_scores, val_scores = validation_curve(
        curve_model, X_train, y_train, param_name="poly__degree", param_range=degrees,
        cv=CV, scoring="neg_root_mean_squared_error",
    )
    curve = pd.DataFrame({
        "RMSE train": -train_scores.mean(axis=1),
        "RMSE walidacja": -val_scores.mean(axis=1),
        "walidacja ±": val_scores.std(axis=1),
    }, index=pd.Index(degrees, name="stopień"))
    print(curve.to_string())
    plot_validation_curve(degrees, curve["RMSE train"], curve["RMSE walidacja"],
                          "stopień wielomianu", "Stopień wielomianu a przeuczenie",
                          "07_krzywa_walidacji_stopien.png")
    print("Zapisano: reports/figures/07_krzywa_walidacji_stopien.png")

    # ---------- 4. Czy wielomian pomaga najlepszemu modelowi? ----------
    section("4. Czy wielomian poprawia najlepszy model z etapu 4?")
    models = {
        "Ridge + log (etap 4)": full_pipeline(X_train, Ridge(alpha=10), log=True),
        "Ridge + log + wielomian st. 2": poly_pipeline(X_train, Ridge(alpha=10), POLY_COLS, 2, log=True),
        "Ridge + log + wielomian st. 3": poly_pipeline(X_train, Ridge(alpha=10), POLY_COLS, 3, log=True),
    }
    print(compare_models(models, X_train, y_train).to_string())


if __name__ == "__main__":
    main()