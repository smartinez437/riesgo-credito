import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from riesgo import medir
from riesgo.datos import COLUMNAS, ESTADOS, PAGOS, SALDOS, SENSIBLES, limpiar, validar
from riesgo.entrenar import ejecutar
from riesgo.variables import SENTIDO, crear

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def datos():
    """Clientes inventados con la misma forma que el archivo real. No se usan en los resultados."""
    r, n = np.random.default_rng(1), 4000
    riesgo = r.normal(size=n)
    d = pd.DataFrame({"id": range(1, n + 1), "limite": r.integers(1, 80, n) * 10000})
    d["sexo"], d["educacion"], d["estado_civil"], d["edad"] = r.integers(1, 3, n), r.integers(0, 7, n), r.integers(0, 4, n), r.integers(21, 75, n)
    for c in ESTADOS:
        d[c] = np.clip(np.round(riesgo + r.normal(size=n)), -2, 8).astype(int)
    for c in SALDOS:
        d[c] = (d["limite"] * np.clip(r.normal(0.4 + 0.1 * riesgo, 0.3), -0.1, 1.4)).astype(int)
    for c in PAGOS:
        d[c] = (d["limite"] * np.clip(r.normal(0.1 - 0.03 * riesgo, 0.05), 0, 1)).astype(int)
    d["impago"] = (r.random(n) < 1 / (1 + np.exp(1.5 - 1.2 * riesgo))).astype(int)
    return d[COLUMNAS]


@pytest.fixture(scope="module")
def corrida(datos):
    return ejecutar(limpiar(datos))


def test_limpiar_agrupa_codigos_y_quita_repetidos(datos):
    doble = pd.concat([datos, datos.head(5).assign(id=range(90001, 90006))])
    limpio = limpiar(doble)
    assert len(limpio) == len(datos)
    assert set(limpio["educacion"]) == {1, 2, 3, 4} and set(limpio["estado_civil"]) == {1, 2, 3}


@pytest.mark.parametrize("columna,valor", [("impago", 2), ("limite", 0), ("estado_1", 12), ("pago_1", -1)])
def test_validar_rechaza_datos_malos(datos, columna, valor):
    malo = datos.copy()
    malo.loc[0, columna] = valor
    with pytest.raises(ValueError):
        validar(malo)


def test_variables_sin_datos_sensibles_ni_objetivo(datos):
    v = crear(datos)
    assert not set(v.columns) & {*SENSIBLES, "impago", "id"}
    assert np.isfinite(v.to_numpy()).all()
    otro = datos.assign(impago=1 - datos["impago"], sexo=1, edad=99)
    pd.testing.assert_frame_equal(v, crear(otro))


def test_explicacion_suma_la_prediccion(corrida):
    _, _, e = corrida
    X = e["V"].loc[e["prueba"]]
    z = e["tarjeta"].base_ + e["tarjeta"].explicar(X).sum(axis=1)
    np.testing.assert_allclose(1 / (1 + np.exp(-z)), e["p"]["tarjeta"]["prueba"], atol=1e-9)


def test_el_riesgo_va_en_el_sentido_esperado(corrida):
    for v in corrida[1]["variables"]:
        cambio = np.diff(v["aportes"]) * SENTIDO[v["nombre"]]
        assert (cambio >= -1e-9).all(), v["nombre"]


def test_costo():
    assert medir.costo([1, 0, 0, 1], [0.1, 0.9, 0.1, 0.9], 0.5, 5, 1) == pytest.approx(6 / 4)


@pytest.mark.skipif(not shutil.which("node"), reason="requiere Node")
def test_la_demo_calcula_lo_mismo_que_python(corrida, datos, tmp_path):
    _, modelo, e = corrida
    d = limpiar(datos).loc[e["prueba"]]
    clientes = [{"limite": int(f["limite"]), "estados": [int(f[c]) for c in ESTADOS], "saldos": [int(f[c]) for c in SALDOS],
                 "pagos": [int(f[c]) for c in PAGOS]} for _, f in d.iterrows()]
    (tmp_path / "e.json").write_text(json.dumps({"m": modelo, "c": clientes}))
    js = ("const {variables:v,puntuar:p}=require(process.argv[1]),d=JSON.parse(require('fs').readFileSync(process.argv[2]));"
          "console.log(JSON.stringify(d.c.map(c=>p(d.m,v(c)).p)))")
    s = subprocess.run(["node", "-e", js, str(RAIZ / "demo/puntaje.js"), str(tmp_path / "e.json")], capture_output=True, text=True, check=True)
    np.testing.assert_allclose(json.loads(s.stdout), e["p"]["tarjeta"]["prueba"], atol=1e-9)
