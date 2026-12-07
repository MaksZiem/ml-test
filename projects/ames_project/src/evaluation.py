import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import KFold, cross_validate

from src.explore import save_fig

# 5-krotna walidacja krzyżowa: train dzielony na 5 części, każda raz jest "mini-testem"
CV = KFold(n_splits=5, shuffle=True, random_state=42)

# Nazwy metryk w sklearn. "neg_" = wynik z minusem (sklearn zawsze maksymalizuje wynik)
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def cv_scores(model, X, y):
    """Walidacja krzyżowa jednego modelu. Zwraca średnią i odchylenie każdej metryki."""
    results = cross_validate(model, X, y, cv=CV, scoring=SCORING)
    scores = {}
    for name in SCORING:
        values = results[f"test_{name}"]
        if name != "R2":
            values = -values                     # odwracamy minus z "neg_"
        scores[f"{name} średnio"] = values.mean()
        scores[f"{name} ±"] = values.std()
    return scores


def compare_models(models, X, y):
    """Walidacja krzyżowa wielu modeli. Zwraca tabelę: wiersz = model."""
    rows = {name: cv_scores(model, X, y) for name, model in models.items()}
    return pd.DataFrame(rows).T


def error_table(y_true, y_pred, n=5):
    """Tabela błędów dla pierwszych n domów: prawdziwa cena, przewidziana, błąd."""
    table = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    table["błąd"] = table["y_true"] - table["y_pred"]
    table["|błąd|"] = table["błąd"].abs()
    table["błąd²"] = table["błąd"] ** 2
    return table.head(n)


def plot_true_vs_pred(y_true, y_pred, title, filename):
    """Wykres: prawdziwa cena (x) vs przewidziana (y). Idealny model = punkty na przekątnej."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=8, alpha=0.5)
    low, high = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([low, high], [low, high], color="red", label="idealne przewidywanie")
    ax.set_xlabel("prawdziwa cena (USD)")
    ax.set_ylabel("przewidziana cena (USD)")
    ax.set_title(title)
    ax.legend()
    save_fig(fig, filename)