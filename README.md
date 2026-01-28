# Entorno para trabajar con .env, Polars, ML y análisis estadístico

Instrucciones rápidas:

1) Crear y activar entorno virtual (si no está ya creado):

```bash
python -m venv .venv
source .venv/bin/activate
```

2) Instalar dependencias (ya ejecutado desde este script):

```bash
pip install -r requirements.txt
```

3) Crear un `.env` a partir de `.env.example` y ajusta valores:

```bash
cp .env.example .env
# editar .env
```

4) Probar carga de variables de entorno:

```bash
python env_loader.py
```

5) Notas rápidas:
- Para análisis de datos en memoria y velocidad usa `polars`.
- Para ML clásico usa `scikit-learn`.
- Para estadística avanzada usa `statsmodels` y `scipy`.
- Si quieres Deep Learning, dime si prefieres `tensorflow` o `pytorch`.

Ejemplo mínimo con `polars`:

```python
import polars as pl

df = pl.DataFrame({"x": [1,2,3], "y": [4,5,6]})
print(df.mean())
```

Ejemplo mínimo con `scikit-learn`:

```python
from sklearn.linear_model import LinearRegression
import numpy as np
X = np.array([[1],[2],[3]])
y = np.array([2,4,6])
model = LinearRegression().fit(X,y)
print(model.coef_, model.intercept_)
```

## Carga de datos


Columnas para analisis de renta /cliente: 

```
* Evaluar dependencia del canal físico vs digital
* Medir conversión web (visitas vs compras)
* Detectar sensibilidad al descuento

RENT_CLIENT = [
    "Income",
    "MntFishProducts",
    "MntMeatProducts",
    "MntFruits",
    "MntSweetProducts",
    "MntWines",
    "MntGoldProds",
]
```
Columnas para analisis geografico:

```
* Detectar segmentos familiares v/s individuales
* Identificar perfiles de alto poder adquisitivo
* Personalizar campañas de marketing

SEGM_GEO = [
    "Income",
    "Education",
    "Marital",
    "Kidhome",
    "Teenhome",
]
```
### Definición de columnas de _**RENT_CLIENT**_: 
* _**MntTotal**_: 
Monto total gastado por el cliente en los últimos dos años considerando todas las categorías de productos. Es la principal variable monetaria para estimar el valor económico acumulado del cliente.

* _**MntRegularProds**_: Monto total gastado en productos regulares (no premium).Permite distinguir entre consumo estándar y consumo de mayor margen.

* _**MntWines**_: Indicador de consumo de una categoría específica que suele asociarse a mayor margen y perfil premium.

* _**MntGoldProds**_: Monto total gastado en productos “Gold” o premium.

* _**NumWebPurchases**_: Cantidad de compras realizadas a través del canal web. Mide comportamiento digital y recurrencia online.

* _**NumCatalogPurchases**_: Cantidad de compras realizadas por catálogo. Indica uso de canal indirecto o tradicional.

* _**NUmStorePurchases**_: Cantidad de compras realizadas en tienda física.Permite evaluar preferencia por canal presencial.

* _**Recency**_: Número de días transcurridos desde la última compra del cliente. Menor valor indica mayor actividad reciente; mayor valor puede sugerir riesgo de inactividad.

* _**Customer_Days**_: Número total de días desde que el cliente se registró en la empresa. Representa la antigüedad o lifetime del cliente dentro de la organización.

* _**Income**_: Ingreso anual del hogar del cliente.
Variable sociodemográfica que permite estimar poder adquisitivo y potencial de gasto.

* _**AcceptedCmpOverall**_: Indicador agregado que refleja cuántas campañas anteriores fueron aceptadas por el cliente. Mide el nivel histórico de receptividad a acciones de marketing.

* _**Response**_: Variable objetivo (binaria) que indica si el cliente aceptó (1) o no (0) la última campaña de marketing. Se utiliza comúnmente para modelamiento predictivo de propensión.

### Definición de columnas de _**SGM_GEO**_:

* _**Age**_: Edad
* _**Income**_: Ingreso anual del hogar del cliente.
Variable sociodemográfica que permite estimar poder adquisitivo y potencial de gasto.

* _**Kidhome**_: Si tiene hijos en casa

* _**Teenhome**_: Si tiene adolecentes en casa
# Magister_x
