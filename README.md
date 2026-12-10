# TP Final ML: Tasación de departamentos en venta en CABA

Trabajo final de Aprendizaje Automático (2026 Q2). Este documento resume el problema, el dataset, la metodología y los resultados. El detalle está en los notebooks.

## 1. Contexto y problema

Somos el equipo de datos de una inmobiliaria mediana de CABA. Cuando un propietario quiere vender, un tasador visita la propiedad y propone un **precio de publicación**. Hoy lo hace a ojo y con "comparables" que busca a mano en portales, lo que lleva tiempo y da resultados distintos según quién tase.

Queremos un modelo que, a partir de las características de la propiedad (barrio, ubicación, superficie, ambientes, baños, tipo), estime un **precio de referencia en dólares** y un rango razonable.

- **Qué decisión mejora:** el precio con el que se publica la propiedad. Un precio muy alto hace que no se venda y quede "quemada" en los portales. Uno muy bajo hace perder plata al dueño y comisión a la inmobiliaria.
- **Quién lo usa:** los tasadores de la inmobiliaria, como punto de partida. **El modelo no fija el precio**: sugiere un valor y el tasador lo ajusta con lo que el modelo no ve (estado, luminosidad, vista, amenities, etc.).
- **Alternativa sin ML:** precio promedio del m² del barrio multiplicado por la superficie, o la búsqueda manual de comparables. Esa regla simple va a ser nuestro **baseline**: el modelo solo vale la pena si le gana.

## 2. Dataset

**Avisos de Properati Argentina, 1er semestre 2022** (exportado del dataset público de Properati en BigQuery).

- Descarga directa (CSV, ~100 MB, 549.630 avisos de todo el país):
  https://raw.githubusercontent.com/eea-uba/EEA-2023/main/Fuentes/ar_properties_2022.csv
  (lo publica la materia Enfoque Estadístico del Aprendizaje de la UBA; la consulta original está en `Fuentes/properati_bq.sql` del mismo repo).
- Fechas: avisos publicados entre el 01/01/2022 y el 30/06/2022.
- Columnas: `id`, `ad_type`, `start_date`, `end_date`, `created_on`, `lat`, `lon`, `l1` (país), `l2` (región), `l3` (barrio), `rooms`, `bedrooms`, `bathrooms`, `surface_total`, `surface_covered`, `price`, `currency`, `property_type`, `operation_type`.

El CSV no se sube al repo (pesa demasiado); el notebook lo va a descargar desde ese link.

### Lo que vimos en una primera revisión

| | Avisos |
|---|---|
| Todo el país | 549.630 |
| CABA (`l2 = Capital Federal`) | 152.659 |
| CABA, venta en USD | 117.766 |
| CABA, venta en USD, Departamento / PH / Casa | 103.675 |
| ... con alguna superficie informada | 34.530 |
| ... además con ambientes, baños y coordenadas | 32.263 |

- 57 barrios. Los que más avisos tienen: Palermo, Belgrano, Caballito, Recoleta, Almagro.
- Precio mediano de venta: USD 129.900. Precio mediano por m² cubierto: ~USD 2.400.
- **Problemas de calidad a tratar:**
  - ~67% de los avisos de venta no informa superficie. Es la variable más importante, así que trabajamos con los que sí la tienen y lo discutimos como sesgo (¿son distintos los avisos sin superficie?).
  - Hay valores absurdos (por ejemplo USD 2/m² o USD 260.000/m², superficies cubiertas mayores a la total): hay que filtrar outliers con un criterio justificado.
  - ~4.900 avisos parecen repetidos (misma ubicación, precio y superficie): la misma propiedad publicada por varias inmobiliarias. Hay que deduplicar para que no aparezca en train y test a la vez.
  - El precio es el **de publicación**, no el de cierre. El modelo aprende "a cuánto se publica", que es justamente la decisión que queremos apoyar, pero hay que decirlo como limitación.

### Por qué venta en USD y no alquiler

- En venta, el 99% de los avisos de CABA está en dólares, y el dólar es la moneda real del mercado inmobiliario argentino. Así el precio es comparable a lo largo del semestre.
- En alquiler hay muchos menos avisos (~24.000 en pesos), mezcla de monedas, y en 2022 la inflación fue de ~95% anual: un mismo alquiler en pesos valía muy distinto en enero que en junio. Habría que ajustar por inflación y eso agrega ruido y discusión que no es el foco.

## 3. Metodología propuesta (resumen)

1. **Filtrado:** CABA, venta, USD, Departamento / PH / Casa, con superficie informada. Deduplicar avisos.
2. **EDA para decidir:** distribución del precio (muy asimétrica, por eso usar log), precio por m² según barrio y tipo, relación con superficie y ambientes, faltantes.
3. **Limpieza:** outliers por precio/m² y superficie con umbrales justificados; imputación simple de ambientes/baños si hace falta.
4. **Separación temporal:** para elegir modelos, entrenar con enero a abril y validar con mayo; para la evaluación final, entrenar con enero a mayo y evaluar una sola vez con junio. Imita el uso real (el modelo tasa propiedades que aparecen después de entrenarlo). En validación y test se sacan las propiedades ya publicadas en los meses de entrenamiento.
5. **Baseline:** mediana del precio por m² del barrio (y tipo) por la superficie. Es la regla que usaría un tasador sin ML.
6. **Modelos:** regresión lineal sobre log(precio) (interpretable) y Gradient Boosting, solo si mejora claramente al lineal. Variables e hiperparámetros (tamaño de los árboles) se eligen con el set de validación.
7. **Métricas:** error porcentual mediano (principal), **% de tasaciones dentro de ±20%** del precio publicado (la más fácil de comunicar), % dentro de ±10% y error absoluto mediano en USD.
8. **Análisis de errores:** por barrio, tipo de propiedad y rango del valor sugerido (¿falla más en propiedades caras o en barrios con pocos avisos?).
9. **Uso real y riesgos:** cómo llegan avisos nuevos, qué monitorear (cambio del precio del m², del tipo de cambio), cuándo reentrenar, y riesgos como reforzar precios inflados o tasar mal barrios con pocos datos.

## 4. Estructura del repo

```
README.md        este documento
requirements.txt librerías de Python necesarias
notebooks/
  modelo.py                             código compartido por los notebooks 02 y 03
  01_datos_exploracion_limpieza.ipynb   carga, EDA y limpieza (descarga el CSV solo)
  02_modelado_evaluacion.ipynb          baseline, modelos, evaluación y análisis de errores
  03_uso_real_monitoreo_riesgos.ipynb   uso real, monitoreo, reentrenamiento y riesgos
data/            se crea al correr el notebook; no se sube al repo
presentaciones/
  presentacion_tecnica.pptx   10 min, apartados 3 y 4 (con notas del orador)
  presentacion_cliente.pptx   5 min, para el cliente no técnico (apartado 5)
```

Para correrlo: `pip install -r requirements.txt` y abrir el notebook desde la carpeta `notebooks/` (o en Google Colab).

## 5. Resultados principales

| Modelo (test: junio, propiedades nuevas) | Error % mediano | Dentro de ±20% | Error mediano USD |
|---|---|---|---|
| Baseline: m² mediano del barrio × superficie | 17,8% | 56% | 25.000 |
| Regresión lineal (Ridge) sobre log(precio) | 17,6% | 56% | 24.300 |
| **Gradient Boosting sobre log(precio)** | **12,5%** | **68%** | **17.900** |

El modelo elegido (Gradient Boosting con árboles de hasta 511 hojas, coordenadas rotadas y distancia al centro, promedio de 5 semillas) se eligió con el set de validación y se evaluó una sola vez en junio. Se entrega con un rango (0,76 a 1,31 veces el valor sugerido) que cubrió el 80% de los precios de junio.
