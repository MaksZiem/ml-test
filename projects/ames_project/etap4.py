import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from src.data import get_split
from src.evaluation import CV, compare_models, plot_true_vs_pred
from src.models import coefficients_table, full_pipeline
from src.preprocessing import remove_outliers

pd.set_option("display.width", 140)
pd.set_option("display.float_format", lambda x: f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3f}")


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    # ---------- 1. Dane ----------
    section("1. Dane")
    X_train, X_test, y_train, y_test = get_split()
    X_train, y_train = remove_outliers(X_train, y_train)
    print(f"X_train {X_train.shape}. Test {X_test.shape} dalej czeka nietknięty.")

    # ---------- 2. Porównanie modeli liniowych ----------
    section("2. Porównanie modeli (walidacja krzyżowa na train)")
    models = {
        "Dummy (średnia)": full_pipeline(X_train, DummyRegressor(strategy="mean")),
        "LinReg (tylko GrLivArea)": Pipeline([
            ("prep", ColumnTransformer([("area", "passthrough", ["GrLivArea"])])),
            ("model", LinearRegression()),
        ]),
        "LinReg (wszystkie cechy)": full_pipeline(X_train, LinearRegression()),
        "LinReg (wszystkie) + log": full_pipeline(X_train, LinearRegression(), log=True),
        "Ridge(alpha=10) + log": full_pipeline(X_train, Ridge(alpha=10), log=True),
    }
    print(compare_models(models, X_train, y_train).to_string())

    # ---------- 3. Dobór siły regularyzacji alpha ----------
    section("3. Ridge + log: jaka alpha? (walidacja krzyżowa)")
    alphas = [0.1, 1, 3, 10, 30, 100, 300]
    ridge_models = {f"alpha={a}": full_pipeline(X_train, Ridge(alpha=a), log=True) for a in alphas}
    alpha_results = compare_models(ridge_models, X_train, y_train)
    print(alpha_results[["MAE średnio", "RMSE średnio", "R2 średnio"]].to_string())
    best_name = alpha_results["RMSE średnio"].idxmin()
    best_alpha = alphas[list(ridge_models).index(best_name)]
    print(f"\nNajmniejsze RMSE: {best_name}")

    # ---------- 4. Model końcowy etapu: uczony na całym train ----------
    section(f"4. Ridge(alpha={best_alpha}) + log na całym train: co model wie o cenie")
    final = full_pipeline(X_train, Ridge(alpha=best_alpha), log=True)
    final.fit(X_train, y_train)
    coefs = coefficients_table(final)
    print("Najbardziej OBNIŻAJĄ cenę:")
    print(coefs.head(8).to_string())
    print("\nNajbardziej PODNOSZĄ cenę:")
    print(coefs.tail(8).iloc[::-1].to_string())

    # ---------- 5. Wykres ----------
    section("5. Wykres: prawdziwa vs przewidziana cena")
    y_pred = pd.Series(cross_val_predict(final, X_train, y_train, cv=CV), index=y_train.index)
    plot_true_vs_pred(y_train, y_pred, f"Ridge(alpha={best_alpha}) + log, walidacja krzyżowa",
                      "06_ridge_prawdziwe_vs_przewidziane.png")
    print("Zapisano: reports/figures/06_ridge_prawdziwe_vs_przewidziane.png")
    house = 688
    print(f"Dom {house}: prawdziwa {y_train[house]:,.0f}, przewidziana {y_pred[house]:,.0f} "
          f"(w etapie 3: 168,972)")


if __name__ == "__main__":
    main()