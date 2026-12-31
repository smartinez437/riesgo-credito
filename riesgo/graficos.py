"""Gráficos para el informe."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

NOMBRES = {
    "limite": "Límite de crédito", "atraso_actual": "Atraso actual", "atraso_maximo": "Mayor atraso en 6 meses",
    "meses_con_atraso": "Meses con atraso", "uso_actual": "Uso actual del cupo", "uso_promedio": "Uso promedio del cupo",
    "parte_pagada": "Parte pagada de la última cuenta", "esfuerzo_pago": "Pagos frente al cupo",
}
AZUL, NARANJA, GRIS = "#2a78d6", "#eb6834", "#8a8984"


def _base(titulo, x, y, tam=(7, 4.6)):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": "#c3c2b7"})
    f, a = plt.subplots(figsize=tam, layout="constrained")
    a.set_title(titulo, loc="left", fontweight="bold", fontsize=12.5)
    a.set(xlabel=x, ylabel=y)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(color="#e8e7e1", lw=0.8)
    a.set_axisbelow(True)
    return f, a


def dibujar(r, e, carpeta):
    f, a = _base("Qué tan bien separa a quien paga de quien no", "Falsas alarmas", "Impagos detectados")
    for n, p, c in (("Árboles", e["p"]["arboles"]["prueba"], NARANJA), ("Tarjeta de puntaje", e["p"]["tarjeta"]["prueba"], AZUL), ("Regla: solo atraso actual", e["regla"], GRIS)):
        x, y, _ = roc_curve(e["yp"], p)
        auc = r["regla_atraso"]["auc"] if c == GRIS else r["prueba"]["arboles" if c == NARANJA else "tarjeta"]["auc"]
        a.plot(x, y, color=c, lw=2, label=f"{n} (AUC {auc:.3f})")
    a.plot([0, 1], [0, 1], color="#c3c2b7", lw=1, ls="--")
    a.legend(frameon=False, loc="lower right")
    f.savefig(carpeta / "roc.png", dpi=160); plt.close(f)

    f, a = _base("Lo previsto se parece a lo que ocurrió", "Probabilidad prevista (promedio del grupo)", "Impago real del grupo")
    c = r["calibracion"]
    m = max(max(i["previsto"], i["real"]) for i in c) * 1.08
    a.plot([0, m], [0, m], color="#c3c2b7", lw=1, ls="--", label="Calibración perfecta")
    a.plot([i["previsto"] for i in c], [i["real"] for i in c], "o-", color=AZUL, lw=2, ms=7, label="Tarjeta de puntaje, 10 grupos")
    a.legend(frameon=False, loc="upper left")
    f.savefig(carpeta / "calibracion.png", dpi=160); plt.close(f)

    peso = e["tarjeta"].explicar(e["V"].loc[e["prueba"]]).abs().mean().sort_values()
    f, a = _base("Qué variables mueven más la predicción", "Aporte medio en log-odds (valor absoluto)", "", (7, 3.8))
    a.barh([NOMBRES[i] for i in peso.index], peso, color=AZUL, height=0.6)
    a.grid(axis="y", visible=False)
    for i, v in enumerate(peso):
        a.text(v + peso.max() * 0.01, i, f"{v:.2f}", va="center")
    f.savefig(carpeta / "variables.png", dpi=160); plt.close(f)
