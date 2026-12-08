import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import export_text, plot_tree

from src.explore import save_fig


def tree_rules(pipeline, max_depth=3):
    """Reguły nauczonego drzewa jako tekst: kolejne pytania i ceny w liściach."""
    names = list(pipeline["prep"].get_feature_names_out())
    return export_text(pipeline["model"], feature_names=names, max_depth=max_depth, decimals=1)


def plot_small_tree(pipeline, filename):
    """Rysunek nauczonego (płytkiego) drzewa: pytania w węzłach, średnia cena w liściach."""
    names = list(pipeline["prep"].get_feature_names_out())
    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(pipeline["model"], feature_names=names, filled=True, impurity=False,
              precision=1, fontsize=9, ax=ax)
    save_fig(fig, filename)


def importances_table(pipeline, n=10):
    """Ważność cech nauczonego drzewa: jaka część poprawy przewidywań przypada na każdą cechę."""
    names = pipeline["prep"].get_feature_names_out()
    importances = pd.Series(pipeline["model"].feature_importances_, index=names)
    return importances.sort_values(ascending=False).head(n)