"""Laden und Bereinigen der freMTPL2-Daten (französische Motorfahrzeug-Haftpflicht)."""

import pandas as pd
from sklearn.datasets import fetch_openml

FREQ_ID = 41214   # freMTPL2freq: eine Zeile pro Police
SEV_ID = 41215    # freMTPL2sev:  eine Zeile pro Schaden

MAX_EXPOSURE = 1.0
MAX_CLAIMNB = 4


def load_raw():
    """Lädt Frequenz- und Schadenhöhen-Daten von OpenML (lokal gecacht)."""
    freq = fetch_openml(data_id=FREQ_ID, as_frame=True).frame
    sev = fetch_openml(data_id=SEV_ID, as_frame=True).frame
    return freq, sev


def clean_freq(freq):
    """Bereinigt die Policendaten.

    - IDpol als ganze Zahl (für den Merge mit den Schäden)
    - Exposure auf 1 Jahr kappen: Werte > 1 sind unplausibel
    - ClaimNb auf 4 kappen: 5 bis 16 Schäden pro Police sind sehr wahrscheinlich Datenfehler
    - VehGas: Anführungszeichen entfernen
    """
    df = freq.copy()
    df["IDpol"] = df["IDpol"].astype(int)
    df["Exposure"] = df["Exposure"].clip(upper=MAX_EXPOSURE)
    df["ClaimNb"] = df["ClaimNb"].clip(upper=MAX_CLAIMNB)
    df["VehGas"] = df["VehGas"].astype(str).str.strip("'")
    return df


def aggregate_severity(sev):
    """Summiert die Schadenhöhen pro Police."""
    out = (sev.assign(IDpol=sev["IDpol"].astype(int))
              .groupby("IDpol")
              .agg(ClaimAmount=("ClaimAmount", "sum"),
                   SevCount=("ClaimAmount", "size")))
    return out.reset_index()


def merge_severity(freq, sev_agg):
    """Hängt die Schadensumme an die Policen an (0 bei Policen ohne Schadenbetrag).

    Achtung: Im Datensatz gibt es Policen mit ClaimNb > 0 ohne Schadenbetrag und
    Schäden zu Policen, die nicht in freq vorkommen. SevCount zeigt, wie viele
    Beträge tatsächlich vorhanden sind.
    """
    df = freq.merge(sev_agg, on="IDpol", how="left")
    df[["ClaimAmount", "SevCount"]] = df[["ClaimAmount", "SevCount"]].fillna(0)
    df["SevCount"] = df["SevCount"].astype(int)
    return df


def load_data():
    """Komplette Pipeline: laden, bereinigen, Schadenhöhen anhängen."""
    freq, sev = load_raw()
    return merge_severity(clean_freq(freq), aggregate_severity(sev))
