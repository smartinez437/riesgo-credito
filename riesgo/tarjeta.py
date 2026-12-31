"""Tarjeta de puntaje: tramos monótonos, peso de la evidencia (WOE) y regresión logística."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


class TarjetaPuntaje:
    def __init__(self, sentido: dict[str, int], tramos: int = 6, minimo: float = 0.05, peso_minimo: float = 0.05):
        self.sentido, self.tramos, self.minimo, self.peso_minimo = sentido, tramos, minimo, peso_minimo

    def fit(self, X: pd.DataFrame, y) -> "TarjetaPuntaje":
        y = np.asarray(y)
        self.cortes_, self.woe_, self.iv_, self.tabla_ = {}, {}, {}, {}
        for c, s in self.sentido.items():
            arbol = DecisionTreeClassifier(
                max_leaf_nodes=self.tramos, min_samples_leaf=self.minimo, monotonic_cst=[s], random_state=0
            ).fit(X[[c]].to_numpy(), y)
            cortes = np.unique(arbol.tree_.threshold[arbol.tree_.feature >= 0])
            tramo = np.searchsorted(cortes, X[c], side="left")
            n = np.bincount(tramo, minlength=len(cortes) + 1)
            malos = np.bincount(tramo, weights=y, minlength=len(cortes) + 1)
            # WOE positivo significa más riesgo que el promedio. El 0.5 evita dividir para cero.
            pm = (malos + 0.5) / (y.sum() + 0.5 * len(n))
            pb = (n - malos + 0.5) / ((1 - y).sum() + 0.5 * len(n))
            self.cortes_[c], self.woe_[c] = cortes, np.log(pm / pb)
            self.iv_[c] = float(((pm - pb) * np.log(pm / pb)).sum())
            self.tabla_[c] = [(int(a), float(b / a)) for a, b in zip(n, malos)]
        # Con variables correlacionadas un coeficiente puede salir negativo y contradecir
        # la explicación, o quedar casi en cero y no aportar. Se retira la peor y se ajusta de nuevo.
        self.usadas_, self.retiradas_ = [c for c in self.sentido if len(self.cortes_[c])], []
        while True:
            W = self._woe(X)
            self.modelo_ = LogisticRegression(alpha=1e-6, max_iter=1000).fit(W, y)
            b = self.modelo_.coef_[0]
            if b.min() > self.peso_minimo or len(b) == 1:
                break
            self.retiradas_.append(self.usadas_.pop(int(b.argmin())))
        self.media_ = W.mean(axis=0)
        return self

    def _woe(self, X) -> np.ndarray:
        return np.column_stack(
            [self.woe_[c][np.searchsorted(self.cortes_[c], X[c], side="left")] for c in self.usadas_]
        )

    def predict_proba(self, X) -> np.ndarray:
        return self.modelo_.predict_proba(self._woe(X))

    def explicar(self, X) -> pd.DataFrame:
        """Aporte de cada variable en log-odds frente al cliente promedio. Suman exacto."""
        return pd.DataFrame(self.modelo_.coef_[0] * (self._woe(X) - self.media_), columns=self.usadas_, index=X.index)

    @property
    def base_(self) -> float:
        return float(self.modelo_.intercept_[0] + self.modelo_.coef_[0] @ self.media_)

    def exportar(self) -> dict:
        return {
            "base": self.base_,
            "variables": [
                {
                    "nombre": c,
                    "cortes": self.cortes_[c].tolist(),
                    "aportes": (b * (self.woe_[c] - m)).tolist(),
                    "tramos": self.tabla_[c],
                    "iv": self.iv_[c],
                }
                for c, b, m in zip(self.usadas_, self.modelo_.coef_[0], self.media_)
            ],
        }
