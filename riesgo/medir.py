"""Métricas de discriminación, calibración, costo y equidad."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def metricas(y, p) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    return {
        "auc": auc, "gini": 2 * auc - 1, "ks": float((tpr - fpr).max()),
        "precision_media": average_precision_score(y, p), "brier": brier_score_loss(y, p),
    }


def intervalo_auc(y, p, q=None, veces=1000, semilla=0) -> list[float]:
    """Intervalo del 95 % por remuestreo; con q, el de la diferencia de AUC entre p y q."""
    y, p, rng, r = np.asarray(y), np.asarray(p), np.random.default_rng(semilla), []
    for _ in range(veces):
        i = rng.integers(0, len(y), len(y))
        r.append(roc_auc_score(y[i], p[i]) - (0 if q is None else roc_auc_score(y[i], np.asarray(q)[i])))
    return np.quantile(r, [0.025, 0.975]).tolist()


def calibracion(y, p, grupos=10) -> list[dict]:
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    t["g"] = pd.qcut(t["p"], grupos, labels=False, duplicates="drop")
    return [{"previsto": g["p"].mean(), "real": g["y"].mean(), "n": len(g)} for _, g in t.groupby("g")]


def costo(y, p, corte, no_detectado=5.0, falsa_alarma=1.0) -> float:
    """Costo por cliente. Un impago sin alerta cuesta más que contactar a quien iba a pagar."""
    y, alerta = np.asarray(y), np.asarray(p) >= corte
    return float((no_detectado * ((y == 1) & ~alerta) + falsa_alarma * ((y == 0) & alerta)).mean())


def matriz(y, p, corte) -> dict:
    y, alerta = np.asarray(y), np.asarray(p) >= corte
    return {
        "detectados": int(((y == 1) & alerta).sum()), "no_detectados": int(((y == 1) & ~alerta).sum()),
        "falsas_alarmas": int(((y == 0) & alerta).sum()), "sin_novedad": int(((y == 0) & ~alerta).sum()),
    }


def equidad(y, p, corte, grupos) -> list[dict]:
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(grupos)})
    t["alerta"] = t["p"] >= corte
    return [
        {
            "grupo": str(g), "n": len(d), "impago_real": d["y"].mean(), "impago_previsto": d["p"].mean(),
            "alertas": d["alerta"].mean(), "detecta": d.loc[d["y"] == 1, "alerta"].mean(),
            "falsas_alarmas": d.loc[d["y"] == 0, "alerta"].mean(),
        }
        for g, d in t.groupby("g")
    ]
