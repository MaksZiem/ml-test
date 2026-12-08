import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from src.data import get_split
from src.evaluation import cv_scores, plot_true_vs_pred
from src.model_io import MODEL_PATH, save_model
from src.models import full_pipeline
from src.preprocessing import remove_outliers

pd.set_option("display.width", 140)
pd.set_option("display.float_format", lambda x: f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3f}")


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def test_metrics(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": root_mean_squared_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred)}


def main():
    # ---------- 1. Dane ----------
    section("1. Dane")
    X_train, X_test, y_train, y_test = get_split()
    X_train, y_train = remove_outliers(X_train, y_train)
    print(f"X_train {X_train.shape}, X_test {X_test.shape}")

    # ---------- 2. Wybrany model: wynik w walidacji krzyżowej ----------
    section("2. Wybrany model: Ridge(alpha=10) + log (walidacja krzyżowa na train)")
    final = full_pipeline(X_train, Ridge(alpha=10), log=True)
    cv = cv_scores(final, X_train, y_train)
    print(f"Oczekujemy na nowych domach: MAE ≈ {cv['MAE średnio']:,.0f}, "
          f"RMSE ≈ {cv['RMSE średnio']:,.0f}, R2 ≈ {cv['R2 średnio']:.3f}")

    # ---------- 3. Model końcowy: uczony raz, na całym train ----------
    section("3. Model końcowy: fit na całym train")
    final.fit(X_train, y_train)
    print(f"Nauczony na {len(X_train)} domach, {len(final['prep'].get_feature_names_out())} cech.")

    # ---------- 4. JEDYNA ocena na zbiorze testowym ----------
    section("4. Jedyna ocena na zbiorze testowym (292 domy, których model nigdy nie widział)")
    baselines = {
        "Dummy (średnia)": Pipeline([("model", DummyRegressor(strategy="mean"))]),
        "LinReg (tylko GrLivArea)": Pipeline([
            ("prep", ColumnTransformer([("area", "passthrough", ["GrLivArea"])])),
            ("model", LinearRegression()),
        ]),
    }
    rows = {name: test_metrics(y_test, m.fit(X_train, y_train).predict(X_test))
            for name, m in baselines.items()}
    y_pred = pd.Series(final.predict(X_test), index=y_test.index)
    rows["Ridge + log (model końcowy)"] = test_metrics(y_test, y_pred)
    print(pd.DataFrame(rows).T.to_string())

    # ---------- 5. Gdzie model myli się najbardziej ----------
    section("5. Największe pomyłki na teście")
    errors = pd.DataFrame({
        "prawdziwa": y_test,
        "przewidziana": y_pred,
        "błąd": y_test - y_pred,
        "błąd %": (y_test - y_pred) / y_test * 100,
    })
    print(f"Połowa domów: błąd mniejszy niż {errors['błąd %'].abs().median():.1f}% ceny")
    print(f"90% domów:   błąd mniejszy niż {errors['błąd %'].abs().quantile(0.9):.1f}% ceny\n")
    worst = errors.reindex(errors["błąd"].abs().sort_values(ascending=False).index).head(5)
    details = X_test.loc[worst.index, ["Neighborhood", "OverallQual", "GrLivArea", "YearBuilt", "SaleCondition"]]
    print(pd.concat([worst, details], axis=1).to_string())

    # ---------- 6. Wykres ----------
    section("6. Wykres: prawdziwa vs przewidziana cena (zbiór testowy)")
    plot_true_vs_pred(y_test, y_pred, "Ridge + log: zbiór testowy", "10_test_prawdziwe_vs_przewidziane.png")
    print("Zapisano: reports/figures/10_test_prawdziwe_vs_przewidziane.png")

    # ---------- 7. Zapis modelu ----------
    section("7. Zapis modelu do pliku")
    save_model(final, X_train.columns)
    print(f"Zapisano: {MODEL_PATH}")


if __name__ == "__main__":
    main()