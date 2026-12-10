"""Código compartido por los notebooks 02 y 03: variables, preparación de datos y modelo."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor

TIPOS = pd.CategoricalDtype(["Casa", "Departamento", "PH"])
OBELISCO = (-34.6037, -58.3816)   # punto de referencia para la distancia al centro
ANGULOS = (15, 30, 45, 60, 75)    # ángulos de las coordenadas rotadas

FEAT_BASE = ["log_sup", "rooms", "bedrooms", "bathrooms", "sup_descubierta",
             "lat", "lon", "barrio", "property_type"]
FEAT_EXTRA = ["dist_centro"] + [f"rot{a}" for a in ANGULOS] + ["sup_x_amb", "banos_x_amb", "sup_imputada"]
COORDENADAS = ["lat", "lon", "dist_centro"] + [f"rot{a}" for a in ANGULOS]


def agregar_variables(d):
    """Agrega las variables derivadas. Todas se calculan con datos que el tasador conoce en la visita."""
    d = d.copy()
    d["log_sup"] = np.log(d["superficie"])
    d["sup_descubierta"] = (d["surface_total"] - d["surface_covered"]).clip(lower=0)
    y_km = (d["lat"] - OBELISCO[0]) * 111.0    # 1° de latitud ≈ 111 km
    x_km = (d["lon"] - OBELISCO[1]) * 91.5     # 1° de longitud a la latitud de CABA ≈ 91,5 km
    d["dist_centro"] = np.hypot(x_km, y_km)
    for a in ANGULOS:                          # la misma ubicación "vista" desde otros ángulos
        t = np.deg2rad(a)
        d[f"rot{a}"] = y_km * np.cos(t) + x_km * np.sin(t)
    d["sup_x_amb"] = d["superficie"] / d["rooms"]
    d["banos_x_amb"] = d["bathrooms"] / d["rooms"]
    d["sup_imputada"] = d["sup_cubierta_imputada"].astype(float)
    return d


def agrupar_barrios(train, *otros, minimo=30):
    """Agrupa en 'Otros' los barrios con menos de `minimo` avisos en train (se cuenta solo en train)."""
    conteo = train["l3"].value_counts()
    ok = conteo[conteo >= minimo].index
    for d in (train, *otros):
        d["barrio"] = d["l3"].where(d["l3"].isin(ok), "Otros")
    return sorted(set(train["barrio"]))


def sacar_vistas(train, evaluacion):
    """Saca de `evaluacion` las propiedades ya publicadas en `train` (misma ubicación, superficie y tipo).
    Devuelve el set filtrado y cuántas se sacaron."""
    clave = ["lat", "lon", "superficie", "property_type"]
    vistas = train.dropna(subset=["lat"])[clave].drop_duplicates().assign(_vista=True)
    e = evaluacion.merge(vistas, on=clave, how="left")
    n = int(e["_vista"].notna().sum())
    return e[e["_vista"].isna()].drop(columns="_vista").reset_index(drop=True), n


def preparar(d, feats, barrios):
    X = d[feats].copy()
    if "barrio" in X:
        X["barrio"] = X["barrio"].astype(pd.CategoricalDtype(barrios))
    if "property_type" in X:
        X["property_type"] = X["property_type"].astype(TIPOS)
    return X


class EnsambleGB(BaseEstimator, RegressorMixin):
    """Promedio de varios Gradient Boosting que solo difieren en la semilla.

    Cada modelo separa al azar un 10% de train para decidir cuándo dejar de agregar árboles
    (early stopping), así que el resultado cambia un poco según la semilla. Promediar varios
    lo hace estable y no depende de la suerte de una semilla."""

    def __init__(self, n_semillas=5, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20):
        self.n_semillas = n_semillas
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        self.modelos_ = [
            HistGradientBoostingRegressor(
                max_iter=1000, learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf, categorical_features="from_dtype",
                early_stopping=True, validation_fraction=0.1, random_state=s).fit(X, y)
            for s in range(1, self.n_semillas + 1)]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.modelos_], axis=0)
