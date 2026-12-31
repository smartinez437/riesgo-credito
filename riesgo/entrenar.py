"""Entrena, compara y exporta. Uso: python -m riesgo.entrenar"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from . import medir
from .datos import ESTADOS, OBJETIVO, PAGOS, SALDOS, SENSIBLES, cargar
from .tarjeta import TarjetaPuntaje
from .variables import SENTIDO, crear

RAIZ = Path(__file__).resolve().parents[1]
SEMILLA = 42
NO_DETECTADO, FALSA_ALARMA = 5.0, 1.0  # Supuesto de costos, no viene de los datos.


def arboles(X, y, Xv, yv, sentido):
    modelo = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, random_state=SEMILLA, n_jobs=4, verbose=-1,
        monotone_constraints=[sentido.get(c, 0) for c in X.columns],
    )
    return modelo.fit(X, y, eval_X=Xv, eval_y=yv, eval_metric="auc", callbacks=[lgb.early_stopping(100, verbose=False)])


def ejecutar(datos: pd.DataFrame) -> tuple[dict, TarjetaPuntaje, dict]:
    y = datos[OBJETIVO]
    V = crear(datos)
    # 60 % para entrenar, 20 % para decidir y 20 % que solo se mira al final.
    resto, prueba = train_test_split(datos.index, test_size=0.2, stratify=y, random_state=SEMILLA)
    entrena, valida = train_test_split(resto, test_size=0.25, stratify=y[resto], random_state=SEMILLA)

    tarjeta = TarjetaPuntaje(SENTIDO).fit(V.loc[entrena], y[entrena])
    amplia = pd.concat([V, datos[ESTADOS + SALDOS + PAGOS]], axis=1)
    con_sensibles = pd.concat([amplia, datos[SENSIBLES]], axis=1)
    lista = {
        "tarjeta": (tarjeta, V),
        "arboles": (arboles(amplia.loc[entrena], y[entrena], amplia.loc[valida], y[valida], SENTIDO), amplia),
        "arboles_con_datos_sensibles": (
            arboles(con_sensibles.loc[entrena], y[entrena], con_sensibles.loc[valida], y[valida], SENTIDO), con_sensibles),
    }
    p = {n: {"valida": m.predict_proba(X.loc[valida])[:, 1], "prueba": m.predict_proba(X.loc[prueba])[:, 1]}
         for n, (m, X) in lista.items()}
    # Referencia: una sola regla, ordenar por los meses de atraso actuales.
    regla = V.loc[prueba, "atraso_actual"]

    # El corte sale de los costos (falsa alarma / suma); se comprueba en validación.
    corte = FALSA_ALARMA / (FALSA_ALARMA + NO_DETECTADO)
    rejilla = np.arange(0.02, 0.9, 0.01)
    mejor = float(rejilla[np.argmin([medir.costo(y[valida], p["tarjeta"]["valida"], c, NO_DETECTADO, FALSA_ALARMA) for c in rejilla])])

    yp, pt = y[prueba], p["tarjeta"]["prueba"]
    d = datos.loc[prueba]
    edades = pd.cut(d["edad"], [0, 29, 39, 49, 120], labels=["Hasta 29", "30 a 39", "40 a 49", "50 o más"]).astype(str)
    resultados = {
        "clientes": len(datos), "tasa_impago": y.mean(),
        "particion": {"entrena": len(entrena), "valida": len(valida), "prueba": len(prueba)},
        "validacion": {n: medir.metricas(y[valida], q["valida"]) for n, q in p.items()},
        "prueba": {n: medir.metricas(yp, q["prueba"]) | {"auc_ic95": medir.intervalo_auc(yp, q["prueba"])} for n, q in p.items()},
        "regla_atraso": {"auc": roc_auc_score(yp, regla)},
        "arboles_menos_tarjeta_ic95": medir.intervalo_auc(yp, p["arboles"]["prueba"], pt),
        "sensibles_menos_arboles_ic95": medir.intervalo_auc(yp, p["arboles_con_datos_sensibles"]["prueba"], p["arboles"]["prueba"]),
        "calibracion": medir.calibracion(yp, pt),
        "decision": {
            "costo_no_detectado": NO_DETECTADO, "costo_falsa_alarma": FALSA_ALARMA, "corte": corte, "mejor_corte_validacion": mejor,
            "costo_modelo": medir.costo(yp, pt, corte), "costo_sin_alertas": medir.costo(yp, pt, 2), "costo_alertar_a_todos": medir.costo(yp, pt, 0),
            "costo_arboles": medir.costo(yp, p["arboles"]["prueba"], corte), "matriz": medir.matriz(yp, pt, corte),
        },
        "equidad": {
            "Sexo": medir.equidad(yp, pt, corte, d["sexo"].map({1: "Hombres", 2: "Mujeres"})),
            "Educación": medir.equidad(yp, pt, corte, d["educacion"].map({1: "Posgrado", 2: "Universidad", 3: "Secundaria", 4: "Otros"})),
            "Edad": medir.equidad(yp, pt, corte, edades),
        },
        "variables": {"iv": tarjeta.iv_, "retiradas": tarjeta.retiradas_,
                      "coeficientes": dict(zip(tarjeta.usadas_, tarjeta.modelo_.coef_[0].tolist()))},
    }
    # Para la demostración, solo totales de la muestra de prueba: ninguna fila de clientes.
    franjas = np.minimum((pt * 20).astype(int), 19)
    modelo = tarjeta.exportar() | {
        "decisiones": [{"veces": v, "corte": 1 / (1 + v), **medir.matriz(yp, pt, 1 / (1 + v))} for v in range(1, 21)],
        "franjas": [{"pagan": int(((franjas == i) & (yp == 0)).sum()), "impagos": int(((franjas == i) & (yp == 1)).sum())} for i in range(20)],
    }
    extra = {"V": V, "prueba": prueba, "yp": yp, "p": p, "regla": regla, "tarjeta": tarjeta, "arboles": lista["arboles"][0], "amplia": amplia}
    return resultados, modelo, extra


def redondear(x, n=6):
    if isinstance(x, dict):
        return {k: redondear(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [redondear(v, n) for v in x]
    return round(float(x), n) if isinstance(x, (float, np.floating)) else x


def main():
    from .graficos import dibujar

    resultados, modelo, extra = ejecutar(cargar())
    (RAIZ / "resultados").mkdir(exist_ok=True)
    (RAIZ / "resultados/metricas.json").write_text(json.dumps(redondear(resultados), ensure_ascii=False, indent=2))
    # Sin redondear los cortes: un corte redondeado puede cambiar de tramo a un cliente.
    (RAIZ / "demo/modelo.json").write_text(json.dumps(modelo, ensure_ascii=False))
    dibujar(resultados, extra, RAIZ / "resultados")
    for n, m in resultados["prueba"].items():
        print(f"{n:30s} AUC {m['auc']:.4f}  KS {m['ks']:.3f}  Brier {m['brier']:.4f}")


if __name__ == "__main__":
    main()
