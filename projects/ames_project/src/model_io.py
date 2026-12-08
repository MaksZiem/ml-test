import joblib
import pandas as pd

from src.data import PROJECT_DIR

MODEL_PATH = PROJECT_DIR / "models" / "ames_ridge_log.joblib"


def save_model(model, columns, path=MODEL_PATH):
    """Zapisuje nauczony model razem z listą kolumn, których oczekuje."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "columns": list(columns)}, path)


def load_model(path=MODEL_PATH):
    """Wczytuje zapisany model. Bez ponownego uczenia."""
    if not path.exists():
        raise FileNotFoundError(f"Nie ma pliku {path}. Najpierw uruchom etap7.py.")
    return joblib.load(path)


def predict_prices(bundle, houses):
    """Wycenia domy z tabeli. Zwraca ceny w USD zaokrąglone do 100."""
    missing = [c for c in bundle["columns"] if c not in houses.columns]
    if missing:
        raise ValueError(f"Brakuje kolumn: {missing}")
    X = houses[bundle["columns"]]
    return pd.Series(bundle["model"].predict(X), index=houses.index).round(-2).astype(int)