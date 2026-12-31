// Mismo cálculo que riesgo/variables.py y riesgo/tarjeta.py. Las pruebas comparan ambos.
const recorta = (x, a, b) => Math.min(b, Math.max(a, x));
function atrasos(estados) {
  const at = estados.map((e) => Math.max(0, e));
  return { atraso_actual: at[0], atraso_maximo: Math.max(...at), meses_con_atraso: at.filter((e) => e > 0).length };
}
function variables(c) {
  const prom = (l) => l.reduce((a, b) => a + b, 0) / l.length;
  return {
    limite: c.limite, ...atrasos(c.estados),
    uso_actual: recorta(c.saldos[0] / c.limite, 0, 1.5), uso_promedio: recorta(prom(c.saldos) / c.limite, 0, 1.5),
    parte_pagada: c.saldos[1] > 0 ? recorta(c.pagos[0] / c.saldos[1], 0, 1) : 1, esfuerzo_pago: recorta(prom(c.pagos) / c.limite, 0, 1),
  };
}
function puntuar(modelo, v) {
  const aportes = modelo.variables.map((m) => {
    const tramo = m.cortes.filter((x) => v[m.nombre] > x).length;
    return { nombre: m.nombre, valor: v[m.nombre], tramo, aporte: m.aportes[tramo] };
  });
  const z = modelo.base + aportes.reduce((a, b) => a + b.aporte, 0);
  return { p: 1 / (1 + Math.exp(-z)), aportes };
}
if (typeof module !== 'undefined') module.exports = { atrasos, variables, puntuar };
