# Riesgo de crédito explicable

Estima la probabilidad de que un cliente de tarjeta no pague el próximo mes y explica cuánto pesó cada dato. Incluye una demostración que funciona en el navegador: ábrela en [stivenmartinez.com/proyectos/riesgo-credito](https://www.stivenmartinez.com/proyectos/riesgo-credito) o en `demo/index.html`.

![Demostración](resultados/demo.png)

## Resultados

Medidos en 5.993 clientes que no se usaron para entrenar ni para decidir.

| Modelo | AUC | IC 95 % | KS | Brier |
|---|---|---|---|---|
| Regla simple: solo el atraso actual | 0,692 | | | |
| **Tarjeta de puntaje (elegida)** | **0,756** | 0,739 a 0,772 | 0,399 | 0,139 |
| Árboles con refuerzo (LightGBM) | 0,776 | 0,760 a 0,790 | 0,420 | 0,136 |

- **La explicación tuvo un costo.** LightGBM supera a la tarjeta por 0,020 de AUC (IC 95 %: 0,012 a 0,028). Elegí la tarjeta porque cada predicción es una suma que se puede revisar.
- **Decisión.** Si un impago sin detectar cuesta 5 veces una falsa alarma, conviene alertar desde 16,7 %. Así se detecta el 67 % de los impagos y el costo baja 25 % frente a alertar a todos. La relación de 5 a 1 es un supuesto.
- **Equidad.** El modelo no usa sexo, edad, educación ni estado civil. Aun así, los menores de 30 años reciben más falsas alarmas: 32,5 %, frente a 26,5 % entre 30 y 39. Incluir esas columnas en LightGBM solo sumaba 0,002 de AUC.

## Cómo se hizo

1. **Datos:** 30.000 clientes, 35 filas idénticas retiradas. Se agrupan los códigos de educación y estado civil que la fuente no documenta.
2. **Partición:** 60 % entrenamiento, 20 % validación, 20 % prueba, con la misma proporción de impagos.
3. **Variables:** ocho, calculadas solo con información anterior al mes que se predice.
4. **Tarjeta de puntaje:** tramos monótonos, peso de la evidencia (WOE) y regresión logística. Salieron dos variables: uso actual del cupo, con signo contrario al esperado, y parte pagada de la última cuenta, con peso casi nulo.
5. **Comparación:** LightGBM con restricciones monótonas y parada temprana en validación.

## Reproducirlo

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m riesgo.entrenar      # descarga los datos, entrena y escribe resultados/
python demo/construir.py       # genera demo/index.html
python -m pytest
```

Las pruebas usan clientes inventados y comprueban, entre otras cosas, que los aportes suman la predicción y que la demostración calcula lo mismo que Python.

## Límites

- Los datos son de Taiwán, 2005. No representan a Ecuador ni al presente.
- Son clientes que ya tenían tarjeta: sirve como alerta temprana, no para evaluar solicitudes.
- Hay una sola fecha de corte, así que no hubo prueba con un período posterior.
- Los estados de pago 0 y -2 aparecen en los datos sin estar documentados. Se tratan como "sin atraso".
- Los aportes muestran asociación, no causa.

No debe usarse para decidir créditos reales.

## Fuente

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. Licencia CC BY 4.0.
