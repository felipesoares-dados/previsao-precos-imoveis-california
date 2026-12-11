import geopandas as gpd
import numpy as np
import pandas as pd
import pydeck as pdk
import shapely 
import streamlit as st

from joblib import load

from notebooks.src.config import DADOS_GEO_MEDIAN, DADOS_LIMPOS, MODELO_FINAL

@st.cache_data
def carregar_dados_limpos():
    return pd.read_parquet(DADOS_LIMPOS)


@st.cache_data
def carregar_dados_geo():
    gdf_geo = gpd.read_parquet(DADOS_GEO_MEDIAN)

    # Explode MultiPolygons into individual polygons
    gdf_geo = gdf_geo.explode(ignore_index=True)

    # Function to check and fix invalid geometries
    def fix_and_orient_geometry(geometry):
        if geometry is None or geometry.is_empty:
            return None
        geometry = geometry.buffer(0)
        if isinstance(
            geometry, (shapely.geometry.Polygon, shapely.geometry.MultiPolygon)
        ):
            geometry = shapely.geometry.polygon.orient(geometry, sign=1.0)
        return geometry

    gdf_geo["geometry"] = gdf_geo["geometry"].apply(fix_and_orient_geometry)
    gdf_geo = gdf_geo.dropna(subset=["geometry"]).reset_index(drop=True)

    # Caso o buffer(0) tenha gerado algum MultiPolygon novamente, explode de novo
    gdf_geo = gdf_geo.explode(ignore_index=True)

    # Export polygon coordinates (garantindo float puro e apenas X, Y)
    def get_polygon_coordinates(geometry):
        return [
            [[float(coord[0]), float(coord[1])] for coord in geometry.exterior.coords]
        ]

    gdf_geo["geometry"] = gdf_geo["geometry"].apply(get_polygon_coordinates)

    return gdf_geo


@st.cache_resource
def carregar_modelo():
    return load(MODELO_FINAL)


df = carregar_dados_limpos()
gdf_geo = carregar_dados_geo()
modelo = carregar_modelo()


st.title("Previsão de preços de imóveis")

# O explode deixa vários polígonos por condado; para o formulário basta uma linha por condado.
dados_condado = gdf_geo.drop_duplicates("name").set_index("name")
condados = sorted(dados_condado.index)

coluna1, coluna2 = st.columns(2)

with coluna1:

    with st.form(key="formulario"):
        selecionar_condado = st.selectbox("Condado", condados)
        condado = dados_condado.loc[selecionar_condado]

        longitude = condado["longitude"]
        latitude = condado["latitude"]

        housing_median_age = st.number_input("Idade do imóvel", value=10, min_value=1, max_value=50)

        total_rooms = condado["total_rooms"]
        total_bedrooms = condado["total_bedrooms"]
        population = condado["population"]
        households = condado["households"]

        median_income = st.slider("Renda média (milhares de US$ 10K)", 5.0, 100.0, 45.0, 5.0)

        ocean_proximity = condado["ocean_proximity"]

        # right=True reproduz o pd.cut do notebook 02: o limite superior pertence à faixa de baixo
        bins_income = [0, 1.5, 3, 4.5, 6, np.inf]
        median_income_cat = int(np.digitize(median_income / 10, bins=bins_income, right=True))

        rooms_per_household = condado["rooms_per_household"]
        bedrooms_per_room = condado["bedrooms_per_room"]
        population_per_household = condado["population_per_household"]

        entrada_modelo = {
            "longitude": longitude,
            "latitude": latitude,
            "housing_median_age": housing_median_age,
            "total_rooms": total_rooms,
            "total_bedrooms": total_bedrooms,
            "population": population,
            "households": households,
            "median_income": median_income / 10,
            "ocean_proximity": ocean_proximity,
            "median_income_cat": median_income_cat,
            "rooms_per_household": rooms_per_household,
            "bedrooms_per_room": bedrooms_per_room,
            "population_per_household": population_per_household,
        }

        df_entrada_modelo = pd.DataFrame(entrada_modelo, index=[0])

        botao_previsao = st.form_submit_button("Prever preço")

        if botao_previsao:
            preco = modelo.predict(df_entrada_modelo)
            st.metric(label="Preço previsto: (US$)", value=f"{preco[0][0]:,.0f}")

with coluna2:
    view_state = pdk.ViewState(
        latitude=float(df["latitude"].mean()),
        longitude=float(df["longitude"].mean()),
        zoom=5,
        min_zoom=4,
        max_zoom=15,
    )

    valor_min = gdf_geo["median_house_value"].min()
    valor_max = gdf_geo["median_house_value"].max()

    def cor_do_poligono(linha):
        # condado escolhido em vermelho; os outros em azul, mais escuro quanto mais caro
        if linha["name"] == selecionar_condado:
            return [220, 38, 38, 200]
        t = (linha["median_house_value"] - valor_min) / (valor_max - valor_min)
        return [int(200 - 150 * t), int(210 - 120 * t), int(235 - 60 * t), 110]

    gdf_mapa = gdf_geo.copy()
    gdf_mapa["cor"] = gdf_mapa.apply(cor_do_poligono, axis=1)

    # Garante que todas as colunas enviadas ao Pydeck são tipos Python puros
    dados_mapa = gdf_mapa[["geometry", "name", "median_house_value", "cor"]].to_dict(orient="records")

    polygon_layer = pdk.Layer(
        "PolygonLayer",
        data=dados_mapa,
        get_polygon="geometry",
        get_fill_color="cor",
        get_line_color=[255, 255, 255],
        pickable=True,
        auto_highlight=True,
    )

    mapa = pdk.Deck(
        initial_view_state=view_state,
        map_style="light",
        layers=[polygon_layer],
        tooltip={"text": "{name}\nValor mediano: US$ {median_house_value}"},
    )

    st.pydeck_chart(mapa)
