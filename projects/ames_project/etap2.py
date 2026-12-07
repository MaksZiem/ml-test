import pandas as pd

from src.data import get_split
from src.preprocessing import build_preprocessor, remove_outliers, split_columns

pd.set_option("display.width", 120)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    # ---------- 1. Podział i outliery ----------
    section("1. Podział i usunięcie outlierów (tylko train)")
    X_train, X_test, y_train, y_test = get_split()
    X_train, y_train = remove_outliers(X_train, y_train)
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    # ---------- 2. Grupy kolumn ----------
    section("2. Grupy kolumn")
    numeric, ordinal, nominal_none, nominal = split_columns(X_train)
    print(f"liczbowe:              {len(numeric)}")
    print(f"porządkowe:            {len(ordinal)}")
    print(f"nominalne z 'None':    {len(nominal_none)} {nominal_none}")
    print(f"nominalne pozostałe:   {len(nominal)}")
    print(f"pominięte:             {[c for c in X_train.columns if c not in numeric + ordinal + nominal_none + nominal]}")

    # ---------- 3. Fit na train, transform na train i test ----------
    section("3. fit na train, transform na train i test")
    preprocessor = build_preprocessor(X_train)
    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)
    print(f"X_train_ready: {X_train_ready.shape}, X_test_ready: {X_test_ready.shape}")
    print(f"Braki po preprocessingu: train {X_train_ready.isna().sum().sum()}, "
          f"test {X_test_ready.isna().sum().sum()}")
    print(f"Te same kolumny w train i test: {X_train_ready.columns.equals(X_test_ready.columns)}")

    # ---------- 4. Czego preprocessor się nauczył ----------
    section("4. Czego preprocessor się nauczył (tylko z train)")
    num = preprocessor.named_transformers_["num"]
    medians = pd.Series(num["imputer"].statistics_, index=numeric)
    means = pd.Series(num["scaler"].mean_, index=numeric)
    print(f"Mediana LotFrontage (wstawiana w braki): {medians['LotFrontage']}")
    print(f"Średnia i odchylenie GrLivArea: {means['GrLivArea']:.1f}, "
          f"{num['scaler'].scale_[numeric.index('GrLivArea')]:.1f}")

    nom = preprocessor.named_transformers_["nom"]
    print(f"Dominanta Electrical: {nom['imputer'].statistics_[nominal.index('Electrical')]}")

    nom_none = preprocessor.named_transformers_["nom_none"]
    print(f"Kategorie GarageType: {nom_none['encoder'].categories_[nominal_none.index('GarageType')].tolist()}")

    # ---------- 5. Jeden dom przed i po ----------
    section("5. Jeden dom przed i po preprocessingu")
    house = X_test.index[0]
    before = ["GrLivArea", "LotFrontage", "KitchenQual", "PoolQC", "GarageType"]
    print("PRZED:")
    print(X_test.loc[house, before].to_string())
    after = ["num__GrLivArea", "num__LotFrontage", "ord__KitchenQual", "ord__PoolQC",
             "nom_none__GarageType_Detchd", "nom_none__GarageType_None"]
    print("\nPO:")
    print(X_test_ready.loc[house, after].round(3).to_string())

    # ---------- 6. Pierwsze 5 domów z train po preprocessingu ----------
    section("6. Pierwsze 5 domów z train po preprocessingu (wiersze = kolumny)")
    print(X_train_ready.head().T.round(3).to_string())


if __name__ == "__main__":
    main()