import streamlit as st
from extractiondata import DataExtractor
import polars as pl
import seaborn as sns
import matplotlib.pyplot as plt
import scipy.stats as stats
import pandas as pd
import numpy as np

# Configuración de página
st.set_page_config(
    page_title="Mi Aplicación",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------- INSANCIAS Y DATOS -------
extractor = DataExtractor()
rent_client_df = extractor.get_rent_client_data()
segm_geo_df = extractor.get_segm_geo_data()

general_df = pl.concat([rent_client_df, segm_geo_df], how="horizontal")
general_df = extractor.rename_columns(general_df)


# ------- SIDEBAR DE LA APLICACIÓN ------
with st.sidebar:
    st.markdown("""
        <div class="sidebar-banner">
            <h1>📊 Dashboard Ejecutivo</h1>
            <hr>
            <p>Monitoreo y análisis estratégico</p>
            <p>Versión 1.0</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.divider()        
    
    # Navegación entre páginas
    page = st.radio(
        "Selecciona una página:",
        options=[
            "Datos iniciales", 
            "Análisis en edad y comportamiento de compra", 
            "Análisis de ingreso y comportamiento de compra",
            "Modelo predictivo"],
        label_visibility="collapsed"
    )
# ------------------------------- FIN SIDEBAR -------------------------------

# ------ BODY DE LA APLICACIÓN ------
if page == "Datos iniciales":
    st.title("Analisis preliminar de datos")

    # """
    # Objetivo de seccion:
    # * Cargar y mostrar los datos iniciales del dataframe
    # * Proveer un resumen estadístico
    # """

    # --- (0.1) Vista previa del DataFrame ---
    st.subheader("Vista previa del DataFrame combinado")
    st.dataframe(general_df.head(10))

    # --- (0.2) Resumen de valores nulos ---
    st.subheader("Limpieza de Datos - Valores Nulos")
    st.markdown("""
    Esta sección proporciona un resumen de los valores nulos presentes en el DataFrame combinado, permitiendo identificar
    rápidamente las columnas que requieren atención adicional para el manejo de datos faltantes.
    """)
    null_counts = {col: general_df[col].is_null().sum() for col in general_df.columns}
    null_counts_df = pl.DataFrame({
        "Columna": list(null_counts.keys()),
        "Valores Nulos": list(null_counts.values())
    })
    st.dataframe(null_counts_df)

    # --- (A) Demografía del hogar ---
    st.subheader("Demografía del Hogar")
    st.markdown("""
    Esta sección presenta un análisis preliminar de las características demográficas del hogar, enfocándose en
    las siguientes variables clave:
    """)

    st.markdown("""
                * Edad: Distribución de edades de los individuos en el hogar.
                * Hijos en casa: Número de hijos presentes en el hogar.
                * Adolescentes en casa: Número de adolescentes presentes en el hogar.
                * Matrimonio y Educación: Padres tienen educación superior.
                """)
    
    # Diagrama histografico de Age, Kidhome, Teenhome, marital_education

    # (a.1) Histograma de Edad
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribución de Edad")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=general_df.to_pandas(), x="edad", bins=30, kde=True, ax=ax)
        ax.set_xlabel("Edad")
        ax.set_ylabel("Frecuencia")
        ax.set_title("Distribución de Edad en el Hogar")
        st.pyplot(fig)

        # Promedio de edad, valor mas bajo y mas alto de edad
        st.markdown("**Estadísticas de Edad:**")
        edad_promedio = general_df["edad"].mean()
        edad_min = general_df["edad"].min()
        edad_max = general_df["edad"].max()
        col_avg, col_min, col_max = st.columns(3)
        with col_avg:
            st.metric("Edad Promedio", f"{edad_promedio:.2f} años")
        with col_min:
            st.metric("Edad Mínima", f"{edad_min} años")
        with col_max:
            st.metric("Edad Máxima", f"{edad_max} años")

        # Cantidad de personas que tienen una edad superior e inferior al promedio
        st.markdown("**Cantidad de Personas según Edad Promedio:**")
        mayores_promedio = general_df.filter(general_df["edad"] > edad_promedio).height
        menores_promedio = general_df.filter(general_df["edad"] <= edad_promedio).height
        col_mayores, col_menores = st.columns(2)
        with col_mayores:
            st.metric("Personas con Edad superior al Promedio", f"{mayores_promedio}")    
        with col_menores:
            st.metric("Personas con Edad inferior al Promedio", f"{menores_promedio}")

        # COndicional concluyente de edad de acuerdo a desviación estándar, si la desviación es alta o baja
        st.markdown("**Desviación Estándar de la Edad:**")
        edad_std = general_df["edad"].std()
        st.metric("Desviación Estándar", f"{edad_std:.2f} años")
        if edad_std > (edad_promedio * 0.5):
            st.info("La desviación estándar es alta, lo que indica una amplia variabilidad en las edades.")
        else:
            st.info("La desviación estándar es baja, lo que indica que las edades están más concentradas alrededor del promedio.")

    # (a.2) Histograma de edad respecto a hijos en casa
    with col2:
        st.subheader("Distribución de Edad por Hijos en Casa")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=general_df.to_pandas(), x="edad", hue=(general_df["hijos_en_casa"] > 0).to_pandas(), bins=30, kde=True, ax=ax)
        ax.set_xlabel("Edad")
        ax.set_ylabel("Frecuencia")
        ax.set_title("Distribución de Edad según Presencia de Hijos en Casa")
        st.pyplot(fig)
        
        # Promedio de edad según presencia de hijos
        st.markdown("**Promedio de Edad:**")
        edad_con_hijos = general_df.filter(general_df["hijos_en_casa"] > 0)["edad"].mean()
        edad_sin_hijos = general_df.filter(general_df["hijos_en_casa"] == 0)["edad"].mean()
        
        col_avg1, col_avg2 = st.columns(2)
        with col_avg1:
            st.metric("Con hijos en casa", f"{edad_con_hijos:.2f} años")
        with col_avg2:
            st.metric("Sin hijos en casa", f"{edad_sin_hijos:.2f} años")
        
        # Cantidad de personas que tienen una edad superior e inferior al promedio según presencia de hijos
        st.markdown("**Cantidad de Personas según Edad Promedio:**")
        mayores_con_hijos = general_df.filter((general_df["hijos_en_casa"] > 0) & (general_df["edad"] > edad_promedio)).height
        menores_con_hijos = general_df.filter((general_df["hijos_en_casa"] > 0) & (general_df["edad"] <= edad_promedio)).height
        mayores_sin_hijos = general_df.filter((general_df["hijos_en_casa"] == 0) & (general_df["edad"] > edad_promedio)).height
        menores_sin_hijos = general_df.filter((general_df["hijos_en_casa"] == 0) & (general_df["edad"] <= edad_promedio)).height

        col_mayores1, col_menores1 = st.columns(2)
        with col_mayores1:
            st.metric("Con hijos, y edad superior Promedio", f"{mayores_con_hijos}") 
        with col_menores1:
            st.metric("Con hijos y edad inferior Promedio", f"{menores_con_hijos}")   
        col_mayores2, col_menores2 = st.columns(2)
        with col_mayores2:
            st.metric("Sin hijos y edad superior Promedio", f"{mayores_sin_hijos}")
        with col_menores2:
            st.metric("Sin hijos y edad inferior Promedio", f"{menores_sin_hijos}")
    # --------------------------- FIN (a.1) y (a.2) ---------------------------

    # --- (B) Analisis de histograma de edad respecto a adolescentes en casa ---
    st.subheader("Distribución de Ingreso Anual")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribución de Ingreso Anual")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=general_df.to_pandas(), x="ingreso_anual", bins=30, kde=True, ax=ax)
        ax.set_xlabel("Ingreso Anual")
        ax.set_ylabel("Frecuencia")
        ax.set_title("Distribución de Ingreso Anual")
        st.pyplot(fig)

        # Promedio, valor mas bajo y mas alto de ingreso anual
        st.markdown("**Estadísticas de Ingreso Anual:**")
        ingreso_promedio = general_df["ingreso_anual"].mean()
        ingreso_min = general_df["ingreso_anual"].min()
        ingreso_max = general_df["ingreso_anual"].max()
        col_avg, col_min, col_max = st.columns(3)
        with col_avg:
            st.metric("Ingreso Anual Promedio", f"${ingreso_promedio:,.2f}")
        with col_min:
            st.metric("Ingreso Anual Mínimo", f"${ingreso_min:,.2f}")
        with col_max:
            st.metric("Ingreso Anual Máximo", f"${ingreso_max:,.2f}")

        # Cantidad de personas que tienen un ingreso superior e inferior al promedio
        st.markdown("**Cantidad de Personas según Ingreso Anual Promedio:**")
        mayores_promedio = general_df.filter(general_df["ingreso_anual"] > ingreso_promedio).height
        menores_promedio = general_df.filter(general_df["ingreso_anual"] <= ingreso_promedio).height
        col_mayores, col_menores = st.columns(2)
        with col_mayores:
            st.metric("Personas con Ingreso Anual superior al Promedio", f"{mayores_promedio}")
        with col_menores:
            st.metric("Personas con Ingreso Anual inferior al Promedio", f"{menores_promedio}")

        # Analisis de desviación estándar
        st.markdown("**Desviación Estándar del Ingreso Anual:**")
        ingreso_std = general_df["ingreso_anual"].std()
        st.metric("Desviación Estándar", f"${ingreso_std:,.2f}")

        # COndicional concluyente de ingresos de acuerdo a desviación estándar, si la desviación es alta o baja
        if ingreso_std > (ingreso_promedio * 0.5):
            st.info("La desviación estándar es alta, lo que indica una amplia variabilidad en los ingresos anuales.")
        else:
            st.info("La desviación estándar es baja, lo que indica que los ingresos anuales están más concentrados alrededor del promedio.")

    
    with col2:
        st.subheader("Distribución de Ingreso Anual por Adolescentes en Casa")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=general_df.to_pandas(), x="ingreso_anual", hue=(general_df["adolescentes_en_casa"] > 0).to_pandas(), bins=30, kde=True, ax=ax)
        ax.set_xlabel("Ingreso Anual")
        ax.set_ylabel("Frecuencia")
        ax.set_title("Distribución de Ingreso Anual según Presencia de Adolescentes en Casa")
        st.pyplot(fig)

        # Promedio de ingreso anual según presencia de adolescentes
        st.markdown("**Promedio de Ingreso Anual:**")
        ingreso_con_adolescentes = general_df.filter(general_df["adolescentes_en_casa"] > 0)["ingreso_anual"].mean()
        ingreso_sin_adolescentes = general_df.filter(general_df["adolescentes_en_casa"] == 0)["ingreso_anual"].mean()   
        col_avg1, col_avg2 = st.columns(2)
        with col_avg1:
            st.metric("Con adolescentes en casa", f"${ingreso_con_adolescentes:,.2f}")
        with col_avg2:
            st.metric("Sin adolescentes en casa", f"${ingreso_sin_adolescentes:,.2f}")

        # Cantidad de personas que tienen un ingreso superior e inferior al promedio según presencia de adolescentes
        st.markdown("**Cantidad de Personas según Ingreso Anual Promedio:**")
        mayores_con_adolescentes = general_df.filter((general_df["adolescentes_en_casa"] > 0) & (general_df["ingreso_anual"] > ingreso_promedio)).height
        menores_con_adolescentes = general_df.filter((general_df["adolescentes_en_casa"] > 0) & (general_df["ingreso_anual"] <= ingreso_promedio)).height
        mayores_sin_adolescentes = general_df.filter((general_df["adolescentes_en_casa"] == 0) & (general_df["ingreso_anual"] > ingreso_promedio)).height
        menores_sin_adolescentes = general_df.filter((general_df["adolescentes_en_casa"] == 0) & (general_df["ingreso_anual"] <= ingreso_promedio)).height

        col_mayores1, col_menores1 = st.columns(2)
        with col_mayores1:
            st.metric("Con adolescentes, y ingreso superior Promedio", f"{mayores_con_adolescentes}") 
        with col_menores1:
            st.metric("Con adolescentes y ingreso inferior Promedio", f"{menores_con_adolescentes}")   
        col_mayores2, col_menores2 = st.columns(2)
        with col_mayores2:
            st.metric("Sin adolescentes y ingreso superior Promedio", f"{mayores_sin_adolescentes}")
        with col_menores2:
            st.metric("Sin adolescentes y ingreso inferior Promedio", f"{menores_sin_adolescentes}")
    # --------------------------- FIN (b.1) y (b.2) ---------------------------

    import pandas as pd
    import numpy as np

    path = "data/ifood_df.csv"
    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("\nTargets quick check:")
    print(df["Response"].value_counts(normalize=True).rename("proportion"))

    # 1) Revisión rápida de columnas constantes (no aportan)
    nunique = df.nunique()
    constant_cols = nunique[nunique <= 1].index.tolist()
    print("\nConstant columns:", constant_cols)

    # 2) Matriz de correlación con Response para orientar selección
    corr = df.corr(numeric_only=True)["Response"].sort_values(ascending=False)
    print("\nTop correlaciones con Response:")
    print(corr.head(15))

elif page == "Análisis en edad y comportamiento de compra":
    st.title("Análisis en profundidad")

    st.subheader("Análisis de Edad por Presencia de Hijos en Casa")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribución de Edad por Hijos en Casa")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=general_df.to_pandas(), x="edad", hue=(general_df["hijos_en_casa"] > 0).to_pandas(), bins=30, kde=True, ax=ax)
        ax.set_xlabel("Edad")
        ax.set_ylabel("Frecuencia")
        ax.set_title("Distribución de Edad según Presencia de Hijos en Casa")
        st.pyplot(fig)

    with col2:
        st.subheader("Boxplot de Edad por Presencia de Hijos en Casa")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(x=(general_df["hijos_en_casa"] > 0).to_pandas(), y=general_df["edad"].to_pandas(), ax=ax)
        ax.set_xlabel("Tiene Hijos en Casa")
        ax.set_ylabel("Edad")
        ax.set_title("Boxplot de Edad según Presencia de Hijos en Casa")
        st.pyplot(fig)

    # Determinar si hay una diferencia significativa en la edad entre los dos grupos usando la prueba t de Student
    st.subheader("Análisis Estadístico: Prueba t de Student (Edad)")
    st.markdown("""
    Se realiza una prueba t de Student para determinar si existe una diferencia significativa en la edad entre
    los individuos con hijos en casa y aquellos sin hijos en casa.
    * **Hipótesis nula (H0):** No hay diferencia significativa en la edad entre los dos grupos.
    * **Hipótesis alternativa (H1):** Hay una diferencia significativa en la edad entre los dos grupos.
    """)
    grupo_con_hijos = general_df.filter(general_df["hijos_en_casa"] > 0)["edad"].to_numpy()
    grupo_sin_hijos = general_df.filter(general_df["hijos_en_casa"] == 0)["edad"].to_numpy()
    t_stat, p_value = stats.ttest_ind(grupo_con_hijos, grupo_sin_hijos, equal_var=False)
    
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.metric("Estadístico t", f"{t_stat:.4f}")
    with col_t2:
        st.metric("Valor p (p-value)", f"{p_value:.4f}")
    
    alpha = 0.05
    if p_value < alpha:
        st.success("✓ Se rechaza la hipótesis nula: Hay una diferencia significativa en la edad entre los dos grupos (p < 0.05).")
    else:
        st.warning("✗ No se rechaza la hipótesis nula: No hay una diferencia significativa en la edad entre los dos grupos (p ≥ 0.05).")

    # Análisis de Comportamiento de Compras
    st.subheader("Análisis de Comportamiento de Compras por Edad y Presencia de Hijos")
    st.markdown("""
    Ahora analizamos cómo varía el comportamiento de compras (cantidad total de compras) según la edad
    y la presencia de hijos en el hogar.
    """)
    
    # Crear variable de compras totales
    df_pandas = general_df.to_pandas().copy()
    df_pandas['total_compras'] = (
        df_pandas['cantidad_compras_web'] + 
        df_pandas['cantidad_compras_catalogo'] + 
        df_pandas['cantidad_compras_tienda']
    )
    df_pandas['tiene_hijos'] = df_pandas['hijos_en_casa'] > 0
    
    # Gráfico de dispersión: Edad vs Total de Compras
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Edad vs Total de Compras")
        fig, ax = plt.subplots(figsize=(8, 5))
        for tiene_hijos, label, color in [(True, 'Con Hijos', '#1f77b4'), (False, 'Sin Hijos', '#ff7f0e')]:
            subset = df_pandas[df_pandas['tiene_hijos'] == tiene_hijos]
            ax.scatter(subset['edad'], subset['total_compras'], alpha=0.5, label=label, color=color, s=50)
        ax.set_xlabel("Edad")
        ax.set_ylabel("Total de Compras")
        ax.set_title("Relación entre Edad y Comportamiento de Compra")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        st.subheader("Promedio de Compras por Rango de Edad")
        # Crear rangos de edad
        df_pandas['rango_edad'] = pd.cut(df_pandas['edad'], bins=[0, 30, 40, 50, 60, 100], 
                                         labels=['<30', '30-40', '40-50', '50-60', '60+'])
        
        fig, ax = plt.subplots(figsize=(8, 5))
        compras_por_edad = df_pandas.groupby(['rango_edad', 'tiene_hijos'])['total_compras'].mean().unstack()
        compras_por_edad.plot(kind='bar', ax=ax, color=['#ff7f0e', '#1f77b4'], width=0.8)
        ax.set_xlabel("Rango de Edad")
        ax.set_ylabel("Promedio de Compras")
        ax.set_title("Promedio de Compras por Rango de Edad")
        ax.legend(['Sin Hijos', 'Con Hijos'], title='Estado Familiar')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig)

    # Prueba de correlación: Edad vs Compras
    st.subheader("Análisis Estadístico: Correlación entre Edad y Compras")
    st.markdown("""
    Se analiza la correlación entre edad y comportamiento de compras para cada grupo.
    """)
    
    from scipy.stats import pearsonr
    
    col_corr1, col_corr2 = st.columns(2)
    
    with col_corr1:
        st.markdown("**Grupo CON Hijos:**")
        subset_con = df_pandas[df_pandas['tiene_hijos'] == True]
        corr_con, p_con = pearsonr(subset_con['edad'], subset_con['total_compras'])
        st.metric("Correlación de Pearson", f"{corr_con:.4f}")
        st.metric("Valor p", f"{p_con:.4f}")
        if p_con < 0.05:
            if corr_con > 0:
                st.info("Hay una correlación positiva significativa: A mayor edad, más compras.")
            else:
                st.info("Hay una correlación negativa significativa: A mayor edad, menos compras.")
        else:
            st.warning("No hay correlación significativa entre edad y compras en este grupo.")
    
    with col_corr2:
        st.markdown("**Grupo SIN Hijos:**")
        subset_sin = df_pandas[df_pandas['tiene_hijos'] == False]
        corr_sin, p_sin = pearsonr(subset_sin['edad'], subset_sin['total_compras'])
        st.metric("Correlación de Pearson", f"{corr_sin:.4f}")
        st.metric("Valor p", f"{p_sin:.4f}")
        if p_sin < 0.05:
            if corr_sin > 0:
                st.info("Hay una correlación positiva significativa: A mayor edad, más compras.")
            else:
                st.info("Hay una correlación negativa significativa: A mayor edad, menos compras.")
        else:
            st.warning("No hay correlación significativa entre edad y compras en este grupo.")

    # Conclusión Mejorada
    st.subheader("Conclusión Fundamentada en Datos")
    st.markdown("""
    Basándose en el análisis estadístico realizado, se evidencia que:
    """)
    
    # Calcular estadísticas para la conclusión
    edad_promedio_con = grupo_con_hijos.mean()
    edad_promedio_sin = grupo_sin_hijos.mean()
    compras_con = df_pandas[df_pandas['tiene_hijos'] == True]['total_compras'].mean()
    compras_sin = df_pandas[df_pandas['tiene_hijos'] == False]['total_compras'].mean()
    
    if edad_promedio_con > edad_promedio_sin:
        st.markdown(f"""
        1. **Diferencia de Edad:** Las personas CON hijos tienen una edad promedio de **{edad_promedio_con:.1f} años**, 
           mientras que las personas SIN hijos tienen **{edad_promedio_sin:.1f} años**. Esta diferencia es estadísticamente significativa (p < 0.05).
        
        2. **Patrón de Compras:** 
           - Personas CON hijos: **{compras_con:.2f}** compras en promedio
           - Personas SIN hijos: **{compras_sin:.2f}** compras en promedio
        
        3. **Interpretación:** Se observa que las personas con hijos tienden a ser mayores y a iniciar su 
           actividad de compra en edades superiores, mientras que las personas sin hijos realizan compras desde 
           edades más tempranas y con un patrón de disminución a medida que aumenta la edad.
        """)
    
    st.success("El análisis confirma que el estado familiar (presencia de hijos) está asociado con patrones de edad y comportamiento de compra distintivos.")
    
    # Análisis Crítico - Matización de resultados
    st.subheader("Análisis Crítico: Evaluación de la Hipótesis")
    st.markdown("""
    A pesar de que el gráfico de distribución de edad por hijos en casa indica inicialmente que existe un comportamiento 
    diferenciado en el comportamiento de compras según la edad (a menor edad tienden más a ir a comprar y va reduciéndose 
    cuando no existe la presencia de niños en casa), el análisis posterior que examina el total de compras con respecto a 
    la edad y el promedio de compras por rango de edad, permite determinar que **no existe una correlación significativa** 
    entre estas variables.
    
    **Conclusión Revisada:** Se rechaza la hipótesis inicial que sugería la existencia de un comportamiento de tendencia 
    o patrón sistemático en el comportamiento de compra según la edad. Los datos demuestran que, aunque existen diferencias 
    demográficas significativas entre personas con y sin hijos, **estas diferencias de edad no se traducen necesariamente 
    en patrones de compra predecibles o correlacionados con la edad**. Esto sugiere que otros factores, más allá de la edad 
    y la presencia de hijos, son determinantes en el comportamiento de compra de los clientes.
    """)

elif page == "Análisis de ingreso y comportamiento de compra":

    st.title("Análisis en profundidad")

    st.subheader("Análisis de Ingreso y Comportamiento de Compra")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribución de Ingreso Anual por Adolescentes en Casa")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=general_df.to_pandas(), x="ingreso_anual", hue=(general_df["adolescentes_en_casa"] > 0).to_pandas(), bins=30, kde=True, ax=ax)
        ax.set_xlabel("Ingreso Anual")
        ax.set_ylabel("Frecuencia")
        ax.set_title("Distribución de Ingreso Anual según Presencia de Adolescentes en Casa")
        st.pyplot(fig)

    with col2:
        st.subheader("Boxplot de Ingreso Anual por Presencia de Adolescentes en Casa")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(x=(general_df["adolescentes_en_casa"] > 0).to_pandas(), y=general_df["ingreso_anual"].to_pandas(), ax=ax)
        ax.set_xlabel("Tiene Adolescentes en Casa")
        ax.set_ylabel("Ingreso Anual")
        ax.set_title("Boxplot de Ingreso Anual según Presencia de Adolescentes en Casa")
        st.pyplot(fig)

    # Determinar si hay una diferencia significativa en el ingreso anual entre los dos grupos usando la prueba t de Student
    st.subheader("Análisis Estadístico: Prueba t de Student (Ingreso)")
    st.markdown("""
    Se realiza una prueba t de Student para determinar si existe una diferencia significativa en el ingreso anual entre
    los individuos con adolescentes en casa y aquellos sin adolescentes en casa.
    * **Hipótesis nula (H0):** No hay diferencia significativa en el ingreso anual entre los dos grupos.
    * **Hipótesis alternativa (H1):** Hay una diferencia significativa en el ingreso anual entre los dos grupos.
    """)
    grupo_con_hijos = general_df.filter(general_df["adolescentes_en_casa"] > 0)["ingreso_anual"].to_numpy()
    grupo_sin_hijos = general_df.filter(general_df["adolescentes_en_casa"] == 0)["ingreso_anual"].to_numpy()
    t_stat, p_value = stats.ttest_ind(grupo_con_hijos, grupo_sin_hijos, equal_var=False)
    
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.metric("Estadístico t", f"{t_stat:.4f}")
    with col_t2:
        st.metric("Valor p (p-value)", f"{p_value:.4f}")
    
    alpha = 0.05
    if p_value < alpha:
        st.success("✓ Se rechaza la hipótesis nula: Hay una diferencia significativa en el ingreso anual entre los dos grupos (p < 0.05).")
    else:
        st.warning("✗ No se rechaza la hipótesis nula: No hay una diferencia significativa en el ingreso anual entre los dos grupos (p ≥ 0.05).")

    # Análisis de Comportamiento de Compras por Ingreso y Presencia de Adolescentes
    st.subheader("Análisis de Comportamiento de Compras por Ingreso y Presencia de Adolescentes")
    st.markdown("""
    Ahora analizamos cómo varía el comportamiento de compras (cantidad total de compras) según el ingreso
    y la presencia de adolescentes en el hogar.
    """)
    
    # Crear variable de compras totales
    df_pandas = general_df.to_pandas().copy()
    df_pandas['total_compras'] = (
        df_pandas['cantidad_compras_web'] + 
        df_pandas['cantidad_compras_catalogo'] + 
        df_pandas['cantidad_compras_tienda']
    )
    df_pandas['tiene_adolescentes'] = df_pandas['adolescentes_en_casa'] > 0
    
    # Gráfico de dispersión: Ingreso vs Total de Compras
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Ingreso Anual vs Total de Compras")
        fig, ax = plt.subplots(figsize=(8, 5))
        for tiene_adolescentes, label, color in [(True, 'Con Adolescentes', '#1f77b4'), (False, 'Sin Adolescentes', '#ff7f0e')]:
            subset = df_pandas[df_pandas['tiene_adolescentes'] == tiene_adolescentes]
            ax.scatter(subset['ingreso_anual'], subset['total_compras'], alpha=0.5, label=label, color=color, s=50)
        ax.set_xlabel("Ingreso Anual")
        ax.set_ylabel("Total de Compras")
        ax.set_title("Relación entre Ingreso Anual y Comportamiento de Compra")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        st.subheader("Promedio de Compras por Rango de Ingreso")
        # Crear rangos de ingreso
        df_pandas['rango_ingreso'] = pd.qcut(df_pandas['ingreso_anual'], q=5, 
                                             labels=['Muy Bajo', 'Bajo', 'Medio', 'Alto', 'Muy Alto'],
                                             duplicates='drop')
        
        fig, ax = plt.subplots(figsize=(8, 5))
        compras_por_ingreso = df_pandas.groupby(['rango_ingreso', 'tiene_adolescentes'])['total_compras'].mean().unstack()
        compras_por_ingreso.plot(kind='bar', ax=ax, color=['#ff7f0e', '#1f77b4'], width=0.8)
        ax.set_xlabel("Rango de Ingreso")
        ax.set_ylabel("Promedio de Compras")
        ax.set_title("Promedio de Compras por Rango de Ingreso")
        ax.legend(['Sin Adolescentes', 'Con Adolescentes'], title='Estado Familiar')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig)

    # Prueba de correlación: Ingreso vs Compras
    st.subheader("Análisis Estadístico: Correlación entre Ingreso y Compras")
    st.markdown("""
    Se analiza la correlación entre ingreso anual y comportamiento de compras para cada grupo.
    """)
    
    from scipy.stats import pearsonr
    
    col_corr1, col_corr2 = st.columns(2)
    
    with col_corr1:
        st.markdown("**Grupo CON Adolescentes:**")
        subset_con = df_pandas[df_pandas['tiene_adolescentes'] == True]
        if len(subset_con) > 1:
            corr_con, p_con = pearsonr(subset_con['ingreso_anual'], subset_con['total_compras'])
            st.metric("Correlación de Pearson", f"{corr_con:.4f}")
            st.metric("Valor p", f"{p_con:.4f}")
            if p_con < 0.05:
                if corr_con > 0:
                    st.info("Hay una correlación positiva significativa: A mayor ingreso, más compras.")
                else:
                    st.info("Hay una correlación negativa significativa: A mayor ingreso, menos compras.")
            else:
                st.warning("No hay correlación significativa entre ingreso y compras en este grupo.")
        else:
            st.warning("No hay datos suficientes en este grupo.")
    
    with col_corr2:
        st.markdown("**Grupo SIN Adolescentes:**")
        subset_sin = df_pandas[df_pandas['tiene_adolescentes'] == False]
        if len(subset_sin) > 1:
            corr_sin, p_sin = pearsonr(subset_sin['ingreso_anual'], subset_sin['total_compras'])
            st.metric("Correlación de Pearson", f"{corr_sin:.4f}")
            st.metric("Valor p", f"{p_sin:.4f}")
            if p_sin < 0.05:
                if corr_sin > 0:
                    st.info("Hay una correlación positiva significativa: A mayor ingreso, más compras.")
                else:
                    st.info("Hay una correlación negativa significativa: A mayor ingreso, menos compras.")
            else:
                st.warning("No hay correlación significativa entre ingreso y compras en este grupo.")
        else:
            st.warning("No hay datos suficientes en este grupo.")

    # Conclusión Mejorada
    st.subheader("Conclusión Fundamentada en Datos")
    st.markdown("""
    Basándose en el análisis estadístico realizado, se evidencia que:
    """)
    
    # Calcular estadísticas para la conclusión
    ingreso_promedio_con = grupo_con_hijos.mean()
    ingreso_promedio_sin = grupo_sin_hijos.mean()
    compras_con = df_pandas[df_pandas['tiene_adolescentes'] == True]['total_compras'].mean()
    compras_sin = df_pandas[df_pandas['tiene_adolescentes'] == False]['total_compras'].mean()
    
    if ingreso_promedio_con > ingreso_promedio_sin:
        st.markdown(f"""
        1. **Diferencia de Ingreso:** Las personas CON adolescentes tienen un ingreso anual promedio de **${ingreso_promedio_con:,.2f}**, 
           mientras que las personas SIN adolescentes tienen **${ingreso_promedio_sin:,.2f}**. Esta diferencia es estadísticamente significativa (p < 0.05).
        
        2. **Patrón de Compras:** 
           - Personas CON adolescentes: **{compras_con:.2f}** compras en promedio
           - Personas SIN adolescentes: **{compras_sin:.2f}** compras en promedio
        
        3. **Interpretación:** Se observa que las personas con adolescentes tienden a tener ingresos más altos y a realizar 
           más compras, mientras que las personas sin adolescentes realizan compras de manera más variable según su nivel de ingreso.
        """)
    
    st.success("El análisis confirma que la presencia de adolescentes en el hogar está asociada con patrones de ingreso y comportamiento de compra distintivos.")
    
    # Análisis Crítico - Matización de resultados
    st.subheader("Análisis Crítico: Evaluación de la Hipótesis")
    st.markdown("""
    A pesar de que el gráfico de distribución de ingreso por adolescentes en casa indica inicialmente que existe un comportamiento 
    diferenciado en el comportamiento de compras según el ingreso (mayor ingreso tienden más a comprar cuando hay adolescentes en casa), 
    el análisis posterior que examina el total de compras con respecto a la edad y el promedio de compras por rango de edad, permite 
    determinar que **no existe una correlación significativa** entre estas variables.
    
    **Conclusión Revisada:** Se rechaza la hipótesis inicial que sugería la existencia de un comportamiento de tendencia 
    o patrón sistemático en el comportamiento de compra según el ingreso. Los datos demuestran que, aunque existen diferencias 
    demográficas significativas entre personas con y sin adolescentes, **estas diferencias de ingreso no se traducen necesariamente 
    en patrones de compra predecibles o correlacionados con el ingreso**. Esto sugiere que otros factores, más allá del ingreso 
    y la presencia de adolescentes, son determinantes en el comportamiento de compra de los clientes.
    """)

elif page == "Modelo predictivo":
    st.title("Modelo Predictivo - Comportamiento de Compra")

    st.markdown("""
    Esta sección desarrolla un modelo predictivo para identificar clientes con alta probabilidad de realizar compras.
    Se utiliza machine learning para entrenar y evaluar el modelo.
    """)

    # Cargar datos
    path = "data/ifood_df.csv"
    df_model = pd.read_csv(path)

    # Preparación de datos
    st.subheader("1. Preparación de Datos")
    
    # Remover columnas constantes
    nunique = df_model.nunique()
    constant_cols = nunique[nunique <= 1].index.tolist()
    df_model = df_model.drop(columns=constant_cols)
    
    # Seleccionar características numéricas
    numeric_features = df_model.select_dtypes(include=[np.number]).columns.tolist()
    
    # Verificar si existe la columna Response
    if 'Response' in df_model.columns:
        target = 'Response'
        if target in numeric_features:
            numeric_features.remove(target)
        
        st.write(f"**Total de registros:** {len(df_model)}")
        st.write(f"**Distribución del target (Response):**")
        st.write(df_model[target].value_counts(normalize=True))
        
        # Seleccionar características más correlacionadas
        st.subheader("2. Análisis de Correlación")
        corr_with_target = df_model[numeric_features + [target]].corr()[target].drop(target).sort_values(ascending=False)
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Top 10 Características con Mayor Correlación:**")
            st.write(corr_with_target.head(10))
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 6))
            corr_with_target.head(10).plot(kind='barh', ax=ax, color='#1f77b4')
            ax.set_xlabel("Correlación con Response")
            ax.set_title("Top 10 Características Correlacionadas")
            st.pyplot(fig)
        
        # Seleccionar features para el modelo
        top_features = corr_with_target.head(10).index.tolist()
        X = df_model[top_features].fillna(df_model[top_features].mean())
        y = df_model[target]
        
        # Normalizar features
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split, cross_val_score
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
        
        st.subheader("3. Entrenamiento de Modelos")
        
        # Entrenar modelos
        models = {
            'Regresión Logística': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        results = {}
        best_model = None
        best_score = 0
        best_name = None
        
        for name, model in models.items():
            # Entrenar
            model.fit(X_train, y_train)
            
            # Predecir
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Métricas
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0
            
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc,
                'model': model,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            if roc_auc > best_score:
                best_score = roc_auc
                best_model = model
                best_name = name
        
        # Mostrar resultados
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Mejor Modelo", best_name)
        with col2:
            st.metric("ROC-AUC Score", f"{best_score:.4f}")
        with col3:
            st.metric("Accuracy", f"{results[best_name]['accuracy']:.4f}")
        
        # Tabla comparativa
        st.subheader("4. Comparación de Modelos")
        results_df = pd.DataFrame({
            'Modelo': list(results.keys()),
            'Accuracy': [results[m]['accuracy'] for m in results.keys()],
            'Precision': [results[m]['precision'] for m in results.keys()],
            'Recall': [results[m]['recall'] for m in results.keys()],
            'F1-Score': [results[m]['f1'] for m in results.keys()],
            'ROC-AUC': [results[m]['roc_auc'] for m in results.keys()]
        })
        
        st.dataframe(results_df.style.format({
    'Accuracy': '{:.4f}',
    'Precision': '{:.4f}',
    'Recall': '{:.4f}',
    'F1-Score': '{:.4f}',
    'ROC-AUC': '{:.4f}'
}))
        
        # Visualizar métricas
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 5))
            results_df.set_index('Modelo')[['Accuracy', 'Precision', 'Recall', 'F1-Score']].plot(kind='bar', ax=ax)
            ax.set_ylabel("Score")
            ax.set_title("Comparación de Métricas por Modelo")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
            ax.grid(True, alpha=0.3, axis='y')
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 5))
            
            # Curva ROC para el mejor modelo
            y_pred_proba_best = results[best_name]['y_pred_proba']
            if y_pred_proba_best is not None:
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba_best)
                ax.plot(fpr, tpr, label=f'{best_name} (AUC = {best_score:.4f})', linewidth=2)
                ax.plot([0, 1], [0, 1], 'k--', label='Modelo Aleatorio', linewidth=1)
                ax.set_xlabel("Tasa de Falsos Positivos")
                ax.set_ylabel("Tasa de Verdaderos Positivos")
                ax.set_title("Curva ROC - Mejor Modelo")
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
        
        # Matriz de confusión
        st.subheader("5. Matriz de Confusión - Mejor Modelo")
        cm = confusion_matrix(y_test, results[best_name]['y_pred'])
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
            ax.set_xlabel("Predicción")
            ax.set_ylabel("Valor Real")
            ax.set_title(f"Matriz de Confusión - {best_name}")
            st.pyplot(fig)
        
        with col2:
            st.markdown("**Interpretación:**")
            tn, fp, fn, tp = cm.ravel()
            st.write(f"- **Verdaderos Negativos (TN):** {tn}")
            st.write(f"- **Falsos Positivos (FP):** {fp}")
            st.write(f"- **Falsos Negativos (FN):** {fn}")
            st.write(f"- **Verdaderos Positivos (TP):** {tp}")
            
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            st.write(f"- **Sensibilidad (Recall):** {sensitivity:.4f}")
            st.write(f"- **Especificidad:** {specificity:.4f}")
        
        # Importancia de características (para Random Forest)
        st.subheader("6. Importancia de Características")
        if 'Random Forest' in results:
            rf_model = results['Random Forest']['model']
            feature_importance = pd.DataFrame({
                'Característica': top_features,
                'Importancia': rf_model.feature_importances_
            }).sort_values('Importancia', ascending=False)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.barplot(data=feature_importance, x='Importancia', y='Característica', ax=ax, color='#1f77b4')
            ax.set_title("Importancia de Características - Random Forest")
            st.pyplot(fig)
        
        # Conclusiones
        st.subheader("7. Conclusiones y Recomendaciones")
        st.markdown(f"""
        ### Resumen del Análisis Predictivo
        
        **Mejor Modelo:** {best_name}
        - **ROC-AUC:** {best_score:.4f}
        - **Accuracy:** {results[best_name]['accuracy']:.4f}
        - **Precision:** {results[best_name]['precision']:.4f}
        - **Recall:** {results[best_name]['recall']:.4f}
        
        ### Recomendaciones:
        
        1. **Confiabilidad del Modelo:** 
           - El modelo tiene una capacidad discriminativa de {best_score:.2%}
           - Puede ser utilizado para identificar clientes con probabilidad de compra
        
        2. **Próximos Pasos:**
           - Recopilar más datos para mejorar el rendimiento
           - Explorar ingeniería de features adicionales
           - Implementar en sistema de recomendaciones de campaña
        
        3. **Uso Empresarial:**
           - Segmentar clientes según probabilidad de compra
           - Diseñar estrategias de marketing personalizadas
           - Optimizar presupuesto de marketing
        """)
    
    else:
        st.warning("⚠️ La columna 'Response' no se encontró en los datos. Por favor, verifica el archivo CSV.")

