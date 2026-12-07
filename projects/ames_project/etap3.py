import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from src.data import get_split
from src.evaluation import CV, compare_models, error_table, plot_true_vs_pred
from src.preprocessing import build_preprocessor, remove_outliers

pd.set_option("display.width", 120)
# duże liczby (ceny) bez miejsc po przecinku, małe (R2) z 3 miejscami
pd.set_option("display.float_format", lambda x: f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3f}")


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    # ---------- 1. Dane ----------
    section("1. Dane (test odkładamy do etapu 7)")
    X_train, X_test, y_train, y_test = get_split()
    X_train, y_train = remove_outliers(X_train, y_train)
    print(f"Używamy: X_train {X_train.shape}. Test {X_test.shape} czeka nietknięty.")

    # ---------- 2. Modele ----------
    section("2. Modele do porównania")
    models = {
        "Dummy (średnia)": Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("model", DummyRegressor(strategy="mean")),
        ]),
        "Dummy (mediana)": Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("model", DummyRegressor(strategy="median")),
        ]),
        "LinReg (tylko GrLivArea)": Pipeline([
            ("prep", ColumnTransformer([("area", "passthrough", ["GrLivArea"])])),
            ("model", LinearRegression()),
        ]),
    }
    for name in models:
        print(f"- {name}")

    # ---------- 3. Walidacja krzyżowa ----------
    section("3. Walidacja krzyżowa (5 foldów na train)")
    results = compare_models(models, X_train, y_train)
    print(results.to_string())

    # ---------- 4. Skąd biorą się metryki ----------
    section("4. Skąd biorą się metryki: LinReg (tylko GrLivArea)")
    model = models["LinReg (tylko GrLivArea)"]
    y_pred = pd.Series(cross_val_predict(model, X_train, y_train, cv=CV), index=y_train.index)
    print(error_table(y_train, y_pred).to_string())
    print(f"\nMAE  = {mean_absolute_error(y_train, y_pred):,.0f}")
    print(f"RMSE = {root_mean_squared_error(y_train, y_pred):,.0f}")
    print(f"R2   = {r2_score(y_train, y_pred):.3f}")

    # ---------- 5. Wykres ----------
    section("5. Wykres: prawdziwa vs przewidziana cena")
    plot_true_vs_pred(y_train, y_pred, "LinReg (tylko GrLivArea), walidacja krzyżowa",
                      "05_prawdziwe_vs_przewidziane.png")
    print("Zapisano: reports/figures/05_prawdziwe_vs_przewidziane.png")


if __name__ == "__main__":
    main()