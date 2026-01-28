# ----- (1) Importaciones ------
from extractiondata import DataExtractor
import os
import polars as pl

# ----- (2) Carga de variables de entorno ------
extractor = DataExtractor()

# ----- (3) Extracción de datos específicos ------
rent_client_df = extractor.get_rent_client_data()
# print("DataFrame RENT_CLIENT:")
# print(rent_client_df)
segm_geo_df = extractor.get_segm_geo_data()
# print("\nDataFrame SEGM_GEO:")
# print(segm_geo_df)

# ----- (4) Transformaciones de datos ------
class DataTransformer:
    # --- Metodo de 
    pass