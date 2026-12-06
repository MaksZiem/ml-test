import pandas as pd

from src import explore
from src.data import (REAL_NA_COLS, SPECIAL_NA_COLS, STRUCTURAL_NA_COLS, TARGET,
                      get_split, load_data)

pd.set_option("display.width", 120)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    # ---------- Zadanie 1 ----------
    section("1. Wczytanie danych")
    df = load_data()
    print(f"Kształt bez Id: {df.shape}")

    # ---------- Zadanie 2 ----------
    section("2. Typy kolumn")
    num_cols, cat_cols = explore.column_types(df)
    print(f"Liczbowe: {len(num_cols)}, nieliczbowe: {len(cat_cols)}")
    print(f"MSSubClass, unikalne wartości: {sorted(df['MSSubClass'].unique().tolist())}")
    print(f"OverallQual, unikalne wartości: {sorted(df['OverallQual'].unique().tolist())}")

    # ---------- Zadanie 3 ----------
    section("3. Braki danych")
    report = explore.missing_report(df)
    print(report.head(20))
    explore.plot_missing(report)

    for cat_col, num_col in [("PoolQC", "PoolArea"), ("GarageType", "GarageArea"),
                             ("BsmtQual", "TotalBsmtSF")]:
        print()
        print(explore.check_structural_na(df, cat_col, num_col))

    missing = explore.unclassified_na_cols(df, STRUCTURAL_NA_COLS, REAL_NA_COLS, SPECIAL_NA_COLS)
    print(f"\nKolumny z brakami bez przypisanej listy: {missing or 'brak, wszystko sklasyfikowane'}")

    # ---------- Zadanie 4 ----------
    section("4. Duplikaty")
    print(f"Liczba duplikatów: {df.duplicated().sum()}")

    # ---------- Zadanie 5 ----------
    section("5. Zmienna docelowa")
    print(explore.target_stats(df[TARGET]))
    explore.plot_target(df[TARGET])

    # ---------- Zadanie 6 ----------
    section("6. Korelacje i outliery")
    print(explore.top_correlations(df, TARGET))
    outliers = explore.find_outliers(df)
    print(f"\nOutliery:\n{outliers}")
    explore.plot_scatter(df, outliers)

    # ---------- Zadanie 7 ----------
    section("7. Podział train / test (stratyfikowany po cenie)")
    X_train, X_test, y_train, y_test = get_split()
    print(explore.compare_train_test(y_train, y_test))
    explore.plot_train_test(y_train, y_test)

    print(f"\nWykresy zapisane w: {explore.FIG_DIR}")


if __name__ == "__main__":
    main()