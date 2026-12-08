import sys

import pandas as pd

from src.data import PROJECT_DIR
from src.model_io import load_model, predict_prices

pd.set_option("display.width", 140)

DEFAULT_FILE = PROJECT_DIR / "data" / "nowe_domy.csv"
SHOW_COLS = ["Id", "Neighborhood", "OverallQual", "GrLivArea", "YearBuilt"]
MAX_TRAINED_AREA = 4000      # w train nie było domów większych (outliery usunięte w etapie 2)


def main():
    # ---------- 1. Model i dane ----------
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE
    bundle = load_model()
    houses = pd.read_csv(path)
    print(f"Wczytano model i {len(houses)} domów z: {path}")

    # ---------- 2. Wycena ----------
    houses["przewidziana cena"] = predict_prices(bundle, houses)
    print("\nWycena:")
    print(houses[SHOW_COLS + ["przewidziana cena"]].to_string(index=False))

    too_big = houses[houses["GrLivArea"] > MAX_TRAINED_AREA]
    for _, row in too_big.iterrows():
        print(f"UWAGA: dom Id {row['Id']} ma {row['GrLivArea']} stóp kw. Model nie widział domów "
              f"większych niż {MAX_TRAINED_AREA}, więc ta wycena jest niepewna.")

    # ---------- 3. Co jeśli? ----------
    house = houses.iloc[[0]].copy()
    base = predict_prices(bundle, house).iloc[0]
    print(f"\nCo jeśli? Dom Id {house['Id'].iloc[0]} (teraz {base:,.0f} USD):")
    for column, change in [("OverallQual", 1), ("GrLivArea", 300), ("YearBuilt", 20)]:
        changed = house.copy()
        changed[column] = changed[column] + change
        price = predict_prices(bundle, changed).iloc[0]
        print(f"  {column} +{change}: {price:,.0f} USD ({(price / base - 1) * 100:+.1f}%)")


if __name__ == "__main__":
    main()