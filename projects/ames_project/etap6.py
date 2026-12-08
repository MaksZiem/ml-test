import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, validation_curve
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data import get_split
from src.evaluation import CV, compare_models, plot_validation_curve
from src.models import full_pipeline
from src.preprocessing import remove_outliers
from src.trees import importances_table, plot_small_tree, tree_rules

pd.set_option("display.width", 140)
pd.set_option("display.float_format", lambda x: f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3f}")

# Do rysunku: kilka cech bez braków, w prawdziwych jednostkach (drzewo nie potrzebuje skalowania)
SMALL_TREE_COLS = ["OverallQual", "GrLivArea", "TotalBsmtSF", "GarageCars", "YearBuilt"]


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    # ---------- 1. Dane ----------
    section("1. Dane")
    X_train, X_test, y_train, y_test = get_split()
    X_train, y_train = remove_outliers(X_train, y_train)
    print(f"X_train {X_train.shape}. Test {X_test.shape} dalej czeka nietknięty.")

    # ---------- 2. Małe drzewo: jak wygląda w środku ----------
    section("2. Małe drzewo (max_depth=3): jakie pytania zadaje")
    small = Pipeline([
        ("prep", ColumnTransformer([("raw", "passthrough", SMALL_TREE_COLS)],
                                   verbose_feature_names_out=False)),
        ("model", DecisionTreeRegressor(max_depth=3, random_state=42)),
    ])
    small.fit(X_train, y_train)
    print(tree_rules(small))
    plot_small_tree(small, "08_drzewo_glebokosc_3.png")
    print("Zapisano: reports/figures/08_drzewo_glebokosc_3.png")

    # ---------- 3. Krzywa walidacji: głębokość drzewa ----------
    section("3. Krzywa walidacji: głębokość drzewa")
    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
    train_scores, val_scores = validation_curve(
        full_pipeline(X_train, DecisionTreeRegressor(random_state=42)), X_train, y_train,
        param_name="model__max_depth", param_range=depths,
        cv=CV, scoring="neg_root_mean_squared_error",
    )
    curve = pd.DataFrame({
        "RMSE train": -train_scores.mean(axis=1),
        "RMSE walidacja": -val_scores.mean(axis=1),
        "walidacja ±": val_scores.std(axis=1),
    }, index=pd.Index(depths, name="max_depth"))
    print(curve.to_string())
    plot_validation_curve(depths, curve["RMSE train"], curve["RMSE walidacja"],
                          "głębokość drzewa (max_depth)", "Głębokość drzewa a przeuczenie",
                          "09_krzywa_walidacji_glebokosc.png")
    print("Zapisano: reports/figures/09_krzywa_walidacji_glebokosc.png")

    # ---------- 4. GridSearchCV: najlepsze ustawienia ----------
    section("4. GridSearchCV: max_depth × min_samples_leaf")
    param_grid = {
        "model__max_depth": [4, 5, 6, 8, 10, 12, None],
        "model__min_samples_leaf": [1, 5, 10, 20],
    }
    search = GridSearchCV(full_pipeline(X_train, DecisionTreeRegressor(random_state=42)),
                          param_grid, cv=CV, scoring="neg_root_mean_squared_error")
    search.fit(X_train, y_train)
    results = pd.DataFrame(search.cv_results_)
    top = results.sort_values("rank_test_score").head(5)
    print(pd.DataFrame({
        "max_depth": top["param_model__max_depth"],
        "min_samples_leaf": top["param_model__min_samples_leaf"],
        "RMSE walidacja": -top["mean_test_score"],
    }).to_string(index=False))
    print(f"\nNajlepsze ustawienia: {search.best_params_}")

    # ---------- 5. Ważność cech ----------
    section("5. Ważność cech w najlepszym drzewie")
    print(importances_table(search.best_estimator_).to_string())

    # ---------- 6. Porównanie z Ridge ----------
    section("6. Drzewo vs las losowy vs Ridge (walidacja krzyżowa)")
    best = search.best_params_
    models = {
        "Drzewo (najlepsze z GridSearch)": full_pipeline(X_train, DecisionTreeRegressor(
            max_depth=best["model__max_depth"], min_samples_leaf=best["model__min_samples_leaf"],
            random_state=42)),
        "Las losowy (300 drzew)": full_pipeline(X_train, RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1)),
        "Ridge + log (etap 4)": full_pipeline(X_train, Ridge(alpha=10), log=True),
    }
    print(compare_models(models, X_train, y_train).to_string())


if __name__ == "__main__":
    main()