"""Variables del modelo. Solo usan lo que se conoce antes del mes que se predice."""
import pandas as pd

from .datos import ESTADOS, PAGOS, SALDOS

# Sentido esperado del riesgo: 1 si al subir la variable sube el riesgo, -1 si baja.
SENTIDO = {
    "limite": -1,
    "atraso_actual": 1,
    "atraso_maximo": 1,
    "meses_con_atraso": 1,
    "uso_actual": 1,
    "uso_promedio": 1,
    "parte_pagada": -1,
    "esfuerzo_pago": -1,
}


def crear(datos: pd.DataFrame) -> pd.DataFrame:
    # Los estados -2, -1 y 0 no son atraso; solo cuentan los valores positivos.
    atrasos = datos[ESTADOS].clip(lower=0)
    limite = datos["limite"].astype(float)
    anterior = datos["saldo_2"].astype(float)
    v = pd.DataFrame(index=datos.index)
    v["limite"] = limite
    v["atraso_actual"] = atrasos["estado_1"]
    v["atraso_maximo"] = atrasos.max(axis=1)
    v["meses_con_atraso"] = (atrasos > 0).sum(axis=1)
    v["uso_actual"] = (datos["saldo_1"] / limite).clip(0, 1.5)
    v["uso_promedio"] = (datos[SALDOS].mean(axis=1) / limite).clip(0, 1.5)
    # Parte del estado de cuenta anterior que se pagó. Sin deuda anterior, no quedó nada pendiente.
    v["parte_pagada"] = (datos["pago_1"] / anterior.where(anterior > 0)).clip(0, 1).fillna(1.0)
    v["esfuerzo_pago"] = (datos[PAGOS].mean(axis=1) / limite).clip(0, 1)
    return v.astype(float)
