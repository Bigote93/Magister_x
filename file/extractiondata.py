# ----- (1) Importaciones ------
import os
import polars as pl
from dotenv import load_dotenv
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ----- (2) Carga de variables de entorno ------
load_dotenv()

DATA_PATH = os.getenv("DATA_PATH")

# ----- (3) Variables a tomar en cuenta ------

'''
    * Evaluar dependencia del canal físico vs digital
    * Medir conversión web (visitas vs compras)
    * Detectar sensibilidad al descuento
'''
RENT_CLIENT = [
    # Monetario
    # "MntTotal",
    "MntRegularProds",
    "MntWines",
    "MntGoldProds",
    
    # Frecuencia
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",

    # Actividad
    "Recency",
    "Customer_Days",

    # Capacidad de gasto
    "Income",

    # Marketing
    "AcceptedCmpOverall",
    "Response"
]

'''
    * Detectar segmentos familiares v/s individuales
    * Identificar perfiles de alto poder adquisitivo
    * Personalizar campañas de marketing
'''
SEGM_GEO = [
    "Age",
    # "Income",
    "Kidhome",
    "Teenhome",
    "marital_education"
]

rename_columns = {
    # "MntTotal": "monto_total",
    "MntRegularProds": "monto_regular_prods",
    "MntWines": "monto_vino",
    "MntGoldProds": "monto_gold_prods",
    "NumWebPurchases": "cantidad_compras_web",
    "NumCatalogPurchases": "cantidad_compras_catalogo",
    "NumStorePurchases": "cantidad_compras_tienda",
    "Recency":"tiempo_ultima_compra",
    "Customer_Days":"dias_ultima_compra",
    "Income":"ingreso_anual",
    "AcceptedCmpOverall":"acepto_campaña_general",
    "Response":"respondió_ultima_campaña",
    "Age":"edad",
    "Kidhome": "hijos_en_casa",
    "Teenhome": "adolescentes_en_casa",
    "marital_education":"estado_civil_educacion"
}

# ----- (4) Función de extracción de datos ------
class DataExtractor:
    @staticmethod
    def load_data(path: str) -> pl.DataFrame:
        """
        Carga el dataset desde la ruta especificada.

        Args:
            path (str): Ruta al archivo CSV.

        Returns:
            pl.DataFrame: DataFrame de Polars con los datos cargados.
        """
        try:
            data = pl.read_csv(path)
            return data
        except Exception as e:
            print(f"Error al cargar los datos: {e}")
            return pl.DataFrame()
        
    # --- Dataframe de RENT_CLIENT ---
    @staticmethod
    def get_rent_client_data() -> pl.DataFrame:
        """
        Obtiene el DataFrame con las variables relevantes para el análisis de RENT_CLIENT.

        Returns:
            pl.DataFrame: DataFrame con las columnas especificadas en RENT_CLIENT.
        """
        data = DataExtractor.load_data(DATA_PATH)
        return data.select(RENT_CLIENT)
    
    # --- Dataframe de SEGM_GEO ---
    @staticmethod
    def get_segm_geo_data() -> pl.DataFrame:
        """
        Obtiene el DataFrame con las variables relevantes para el análisis de SEGM_GEO.

        Returns:
            pl.DataFrame: DataFrame con las columnas especificadas en SEGM_GEO.
        """
        data = DataExtractor.load_data(DATA_PATH)

        return data.select(SEGM_GEO)
    
    # --- Ver tipos de datos por columna ---
    @staticmethod
    def get_data_types() -> pl.DataFrame:
        """
        Obtiene los tipos de datos de cada columna en el dataset.

        Returns:
            pl.DataFrame: DataFrame con los nombres de las columnas y sus tipos de datos.
        """
        data = DataExtractor.load_data(DATA_PATH)
        schema = data.schema
        return pl.DataFrame({
            "column": list(schema.keys()),
            "dtype": [str(t) for t in schema.values()]
        })

    # ---- Mostrar valores nulos por columna de un DataFrame ----
    @staticmethod
    def get_null_counts(dataframe) -> pl.DataFrame:
        """
        Obtiene el conteo de valores nulos de forma eficiente en Polars.
        """
        return dataframe.null_count()
    
    # --- Renombrar columnas ---
    @staticmethod
    def rename_columns(df: pl.DataFrame) -> pl.DataFrame:
        """
        Renombra las columnas de un DataFrame según el diccionario proporcionado
        Args:
            df (pl.DataFrame): DataFrame original
        Returns:
            pl.DataFrame: DataFrame con las columnas renombradas
        """
        return df.rename(rename_columns)

    # --- Mostrar matriz calor de correlación ---
    @staticmethod
    def graficar_correlacion(df, umbral=None, titulo="Matriz de Correlación"):
        """
        Recibe un DataFrame de Polars, calcula la correlación y genera un heatmap.
        """
        # 1. Seleccionar solo columnas numéricas y calcular correlación
        # Usamos selectors para mayor limpieza
        df_num = df.select(pl.selectors.numeric())
        
        if df_num.width < 2:
            print("Error: No hay suficientes columnas numéricas para correlacionar.")
            return

        matriz_corr = df_num.corr()

        # 2. Convertir a Pandas para Seaborn y recuperar los nombres de los índices
        matriz_pd = matriz_corr.to_pandas()
        matriz_pd.index = matriz_pd.columns

        # 3. Aplicar filtro visual si se define un umbral
        if umbral is not None:
            # Mantiene los valores solo si su valor absoluto es mayor al umbral
            matriz_pd = matriz_pd.where(matriz_pd.abs() >= umbral)

        # 4. Configurar el gráfico
        plt.figure(figsize=(12, 9))
        sns.heatmap(
            matriz_pd, 
            annot=True, 
            fmt=".2f", 
            cmap='RdBu_r', # Rojo para positivo, Azul para negativo
            center=0,      # El blanco queda en el 0
            vmin=-1, vmax=1,
            linewidths=0.5
        )
        # ----- Retorne el plot para streamlit -----
        # return plt
        plt.title(titulo)
        plt.tight_layout()
        plt.show()

    # --- Obtener relaciones fuertes entre variables ---
    @staticmethod
    def obtener_relaciones_fuertes(df, umbral=0.8):
        """
        Retorna un DataFrame con las parejas de variables cuya 
        correlación absoluta supera el umbral.
        """
        # 1. Calcular matriz y convertir a formato largo (long format)
        df_num = df.select(pl.selectors.numeric())
        nombres = df_num.columns
        
        # Creamos la matriz de correlación
        matriz = df_num.corr()
        
        # Añadimos una columna con los nombres para poder hacer el 'unpivot'
        matriz_con_nombres = matriz.with_columns(variable_a=pl.Series(nombres))
        
        # Convertimos de matriz ancha a lista larga
        relaciones = matriz_con_nombres.unpivot(
            index="variable_a", 
            variable_name="variable_b", 
            value_name="correlacion"
        )
        
        # 2. Filtrar:
        # - Que el valor absoluto sea mayor al umbral
        # - Que no sea la relación de una variable consigo misma (evitar el 1.0 de la diagonal)
        relaciones_fuertes = relaciones.filter(
            (pl.col("correlacion").abs() >= umbral) & 
            (pl.col("variable_a") != pl.col("variable_b"))
        )
        
        # 3. Quitar duplicados (porque A-B es lo mismo que B-A)
        # Una forma rápida es ordenar los nombres y quitar duplicados
        return relaciones_fuertes.unique(subset=["correlacion"]).sort("correlacion", descending=True)


# # ----- (5) Ejecución de prueba ------
# if __name__ == "__main__":
    
#     # ---------------- Prueba de carga de fichero ----------------
    # extractor = DataExtractor()
    
    # rent_client_df = extractor.get_rent_client_data()
    # print("DataFrame RENT_CLIENT:")
    # print(rent_client_df)
    
    # segm_geo_df = extractor.get_segm_geo_data()
    # print("\nDataFrame SEGM_GEO:")
    # print(segm_geo_df)
    # ----------------------------------------------------------------

    # ---------------- Prueba de tipos de datos ----------------
    # extractor = DataExtractor()
    # data_types_df = extractor.get_data_types()
    # print("Tipos de datos por columna:")
    # print(data_types_df)

    # ---------------- Prueba de valores nulos ----------------
    # extractor = DataExtractor()
    # null_counts_df = extractor.get_null_counts(extractor.load_data(DATA_PATH))
    # print("Conteo de valores nulos por columna:")
    # print(null_counts_df)

    # ---------------- Prueba de matriz de correlación ----------------
    # extractor = DataExtractor()
    # rent_client_df = extractor.get_rent_client_data()
    # segm_geo_df = extractor.get_segm_geo_data()
    # total_df = pl.concat([rent_client_df, segm_geo_df], how="horizontal")
    # extractor.graficar_correlacion(total_df, umbral=0.3, titulo="Matriz de Correlación - RENT_CLIENT")

    # # ---------------- Prueba de relaciones fuertes ----------------
    # relaciones_fuertes_df = extractor.obtener_relaciones_fuertes(total_df, umbral=0.8)
    # print("Relaciones fuertes (|correlación| >= 0.8):")
    # print(relaciones_fuertes_df)
    

