"""Merkmale für die GLMs: Klassen, Transformationen, Referenzstufen, Split."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Klassengrenzen, abgeleitet aus den Frequenz-Plots in 01_exploration
BANDS = {
    "DrivAge":    ("DrivAgeBand", [17, 21, 26, 31, 41, 51, 61, 71, 100]),
    "VehAge":     ("VehAgeBand",  [-1, 0, 2, 5, 10, 15, 100]),
    "BonusMalus": ("BMBand",      [49, 50, 60, 70, 80, 100, 125, 230]),
}
MAX_VEHPOWER = 12   # darüber kaum noch Daten

CAT_VARS = ["DrivAgeBand", "VehAgeBand", "BMBand", "VehPowerCap",
            "VehBrand", "VehGas", "Area", "Region"]


def sort_key(level):
    """Natürliche Sortierung: '(17, 21]' -> 17, '10' -> 10, 'B12' -> 'B12'."""
    try:
        return (0, float(str(level).split(",")[0].strip("(")), "")
    except ValueError:
        return (1, 0.0, str(level))


def add_features(df):
    """Teilt stetige Variablen in Klassen ein und logarithmiert Density.

    Ein GLM schätzt bei stetigen Variablen nur einen linearen Effekt auf der
    Log-Skala. Die Exploration zeigt aber nicht-lineare Verläufe (z. B. U-Form
    beim Fahreralter), deshalb Klassen.
    """
    df = df.copy()
    for col, (name, bins) in BANDS.items():
        df[name] = pd.cut(df[col], bins=bins)
    df["VehPowerCap"] = df["VehPower"].clip(upper=MAX_VEHPOWER)
    df["LogDensity"] = np.log(df["Density"])
    return df


def set_reference_levels(df, cat_vars=CAT_VARS, weight="Exposure"):
    """Macht aus jeder Variable eine Kategorie mit der exposure-stärksten Klasse als Basis.

    statsmodels nimmt die erste Kategorie als Referenzstufe (Faktor 1.0).
    Die Klasse mit der meisten Exposure gibt die stabilsten Schätzer.
    Gibt den DataFrame und ein Dict {Variable: Basisklasse} zurück.
    """
    df = df.copy()
    bases = {}
    for col in cat_vars:
        df[col] = df[col].astype(str)
        base = df.groupby(col)[weight].sum().idxmax()
        others = sorted((l for l in df[col].unique() if l != base), key=sort_key)
        df[col] = pd.Categorical(df[col], categories=[base] + others)
        bases[col] = base
    return df, bases


def split(df, test_size=0.2, random_state=42):
    """Train/Test-Split mit festem Seed, damit die Ergebnisse reproduzierbar sind."""
    return train_test_split(df, test_size=test_size, random_state=random_state)


def prepare(df):
    """Feature-Pipeline: Klassen bilden, Referenzstufen setzen, aufteilen."""
    df, bases = set_reference_levels(add_features(df))
    train, test = split(df)
    return train, test, bases
