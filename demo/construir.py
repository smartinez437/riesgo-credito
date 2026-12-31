"""Une modelo, resultados y fuentes en demo/index.html, un solo archivo que funciona sin servidor."""
import base64
import json
from pathlib import Path

D = Path(__file__).resolve().parent
r = json.loads((D.parent / "resultados/metricas.json").read_text())
r = {k: r[k] for k in ("clientes", "tasa_impago", "particion", "prueba", "regla_atraso", "calibracion", "decision", "equidad")}
html = (D / "plantilla.html").read_text()
for clave, valor in {
    "/*MODELO*/": (D / "modelo.json").read_text(),
    "/*RESULTADOS*/": json.dumps(r, ensure_ascii=False),
    "/*PUNTAJE*/": (D / "puntaje.js").read_text(),
    "/*GEIST*/": base64.b64encode((D / "fuentes/geist-latin-wght-normal.woff2").read_bytes()).decode(),
    "/*MONO*/": base64.b64encode((D / "fuentes/jetbrains-mono-latin-wght-normal.woff2").read_bytes()).decode(),
}.items():
    assert html.count(clave) == 1, clave
    html = html.replace(clave, valor)
(D / "index.html").write_text(html)
print(f"demo/index.html: {len(html) / 1024:.0f} KB")
