from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "ames.csv"
TARGET = "SalePrice"

# NaN = "tej rzeczy nie ma" (brak basenu, garażu, piwnicy, okładziny...)
# → w etapie 2 wstawimy kategorię "None"
STRUCTURAL_NA_COLS = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu", "MasVnrType",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
]

# NaN = "nie wiemy" (wartość istnieje, ale jej nie zapisano)
# → w etapie 2 imputacja: mediana (liczby) albo dominanta (kategorie)
REAL_NA_COLS = ["LotFrontage", "MasVnrArea", "Electrical"]

# Przypadek specjalny: rok budowy garażu jest pusty, bo garażu nie ma,
# ale to liczba, więc nie wstawimy tu "None". Decyzja w etapie 2.
SPECIAL_NA_COLS = ["GarageYrBlt"]


def load_data() -> pd.DataFrame:
    """Wczytuje dane Ames z pliku data/ames.csv."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Nie ma pliku {DATA_PATH}. Pobierz ames.csv z czatu i wrzuć go do folderu data/."
        )

    df = pd.read_csv(DATA_PATH)
    print(f"Kształt z kolumną Id: {df.shape}")
    return df.drop(columns="Id", errors="ignore")


def get_split(test_size=0.2, random_state=42):
    """Wczytuje dane i zwraca X_train, X_test, y_train, y_test. Używana w każdym etapie."""
    df = load_data()
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    price_bins = pd.qcut(y, 10, labels=False)    # 10 przedziałów cen po ~10% domów
    return train_test_split(X, y, test_size=test_size, random_state=random_state,
                            stratify=price_bins)