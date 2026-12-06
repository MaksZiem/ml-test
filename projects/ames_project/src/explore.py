import matplotlib

matplotlib.use("Agg")  # rysowanie do plików, bez otwierania okien
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import PROJECT_DIR

FIG_DIR = PROJECT_DIR / "reports" / "figures"


def save_fig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=120, bbox_inches="tight")
    plt.close(fig)  # zwalnia pamięć; bez tego wykresy nakładają się na siebie


def column_types(df):
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    return num_cols, cat_cols

def missing_report(df):
    counts = df.isna().sum()                              # liczba NaN w każdej kolumnie
    report = pd.DataFrame({
        "braki": counts,
        "odsetek_%": (counts / len(df) * 100).round(1),
    })
    report = report[report["braki"] > 0]                  # tylko kolumny z brakami
    return report.sort_values("braki", ascending=False)


def plot_missing(report, top=20):
    data = report.head(top).iloc[::-1]                    # odwracamy: największy na górze
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(data.index, data["odsetek_%"])
    ax.set_xlabel("% braków")
    ax.set_title(f"Top {top} kolumn z brakami")
    save_fig(fig, "01_braki.png")


def check_structural_na(df, cat_col, num_col):
    """Tabela 2x2: czy kolumna cat_col jest pusta dokładnie tam, gdzie num_col == 0."""
    return pd.crosstab(
        df[cat_col].isna(),
        df[num_col] == 0,
        rownames=[f"{cat_col} pusta"],
        colnames=[f"{num_col} == 0"],
    )


def unclassified_na_cols(df, *col_lists):
    """Kolumny z brakami, których nie przypisaliśmy do żadnej listy."""
    classified = set().union(*col_lists)
    with_na = df.columns[df.isna().any()]
    return [c for c in with_na if c not in classified]

def target_stats(y):
    return pd.DataFrame({
        "SalePrice": [y.mean(), y.median(), y.skew()],
        "log1p(SalePrice)": [np.log1p(y).mean(), np.log1p(y).median(), np.log1p(y).skew()],
    }, index=["średnia", "mediana", "skośność"]).round(2)

def plot_target(y):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(y, bins=50)
    axes[0].axvline(y.mean(), color="red", label=f"średnia {y.mean():,.0f}")
    axes[0].axvline(y.median(), color="black", linestyle="--", label=f"mediana {y.median():,.0f}")
    axes[0].set_title("SalePrice (USD)")
    axes[0].legend()

    axes[1].hist(np.log1p(y), bins=50)
    axes[1].set_title("log1p(SalePrice)")
    save_fig(fig, "02_cena_histogramy.png")

def top_correlations(df, target, n=10):
    num_cols = df.select_dtypes(include="number").columns
    corr = df[num_cols].corr()[target].drop(target)     # korelacja każdej kolumny z ceną
    return corr.sort_values(ascending=False).head(n).round(3)


def find_outliers(df):
    mask = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300_000)
    return df.loc[mask, ["GrLivArea", "SalePrice", "OverallQual"]]


def plot_scatter(df, outliers):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["GrLivArea"], df["SalePrice"], s=8, alpha=0.5, label="domy")
    ax.scatter(outliers["GrLivArea"], outliers["SalePrice"], s=60, color="red", label="outliery")
    ax.set_xlabel("GrLivArea (stopy kw.)")
    ax.set_ylabel("SalePrice (USD)")
    ax.legend()
    save_fig(fig, "03_powierzchnia_vs_cena.png")

def compare_train_test(y_train, y_test):
    return pd.DataFrame({
        "train": [len(y_train), y_train.mean(), y_train.median(), y_train.std()],
        "test": [len(y_test), y_test.mean(), y_test.median(), y_test.std()],
    }, index=["liczba", "średnia", "mediana", "odchylenie"]).round(0)


def plot_train_test(y_train, y_test):
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(min(y_train.min(), y_test.min()), max(y_train.max(), y_test.max()), 50)
    ax.hist(y_train, bins=bins, density=True, alpha=0.5, label="train")
    ax.hist(y_test, bins=bins, density=True, alpha=0.5, label="test")
    ax.set_title("Rozkład SalePrice: train vs test")
    ax.legend()
    save_fig(fig, "04_train_vs_test.png")