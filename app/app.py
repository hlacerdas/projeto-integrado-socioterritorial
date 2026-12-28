"""Painel acadêmico local. Na raiz: python -m streamlit run app/app.py."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import pydeck as pdk
import shap
import streamlit as st

from src.config import DATA, FEATURES, LIMITS, RATE, RESULTS, SERRO, TARGET
from src.explain import explainer_for, local_explanation
from src.train import load_data

st.set_page_config(page_title='Tecendo Redes | Indicadores escolares', page_icon='📍', layout='wide')


@st.cache_data
def load_tables():
    assessment = json.loads((RESULTS / 'avaliacao.json').read_text(encoding='utf-8'))
    shap_table = pd.read_csv(RESULTS / 'shap_amostra_teste.csv.gz')
    coordinates = pd.read_csv(DATA / 'coordenadas_serro.csv')
    return load_data(), assessment, shap_table, coordinates


@st.cache_resource
def load_model():
    pipeline = joblib.load(RESULTS / 'modelo.joblib')
    background = pd.read_csv(RESULTS / 'shap_referencia.csv')
    explanation, scale, kind = explainer_for(pipeline, background)
    return pipeline, explanation, scale, kind


def percent(value):
    return f'{100 * value:.1f}%'.replace('.', ',')


def decimal(value):
    return f'{value:.3f}'.replace('.', ',')


def rate_label(value):
    return 'Sem taxa publicada' if pd.isna(value) else f'{value:.1f}%'.replace('.', ',')


def overview(schools, assessment, coordinates):
    st.subheader('Panorama escolar')
    territory = st.radio('Território dos indicadores', ['Serro', 'Minas Gerais'], horizontal=True)
    base = schools.loc[schools['codigo_ibge'].eq(SERRO)] if territory == 'Serro' else schools
    network = st.multiselect('Redes de ensino', sorted(base['rede'].unique()),
                             default=sorted(base['rede'].unique()))
    zone = st.selectbox('Localização', ['Todas', *sorted(base['zona'].unique())], key='zone_overview')
    selected = base.loc[base['rede'].isin(network)]
    if zone != 'Todas':
        selected = selected.loc[selected['zona'].eq(zone)]
    if selected.empty:
        st.info('Nenhuma escola neste recorte. Ajuste os filtros.')
        return

    counts = selected[RATE].notna().sum()
    positives = selected[TARGET].eq(1).sum()
    kpis = st.columns(3)
    kpis[0].metric('Escolas públicas no recorte', f'{len(selected):,}'.replace(',', '.'))
    kpis[1].metric('Com taxa divulgada', f'{counts:,}'.replace(',', '.'))
    kpis[2].metric('Com taxa acima de zero', percent(positives / counts) if counts else 'Sem taxa')
    st.caption('Percentual de escolas com taxa positiva, entre aquelas com taxa publicada. Unidade de análise: escola.')
    chart, map_area = st.columns([1, 1.15])
    with chart:
        st.markdown('**Escolas por rede e localização**')
        grouped = selected.groupby(['rede', 'zona']).size().reset_index(name='escolas')
        st.bar_chart(grouped, x='rede', y='escolas', color='zona', stack=False)
    with map_area:
        if territory == 'Serro':
            pins = selected[['codigo_inep', 'nome_escola', 'rede', 'zona']].merge(
                coordinates, on='codigo_inep', how='inner', validate='one_to_one',
            )
            st.markdown('**Localização das escolas de Serro**')
            if pins.empty:
                st.info('As escolas selecionadas estão sem coordenadas no cadastro utilizado.')
            else:
                layer = pdk.Layer(
                    'ScatterplotLayer', pins, get_position='[longitude, latitude]',
                    get_fill_color=[13, 103, 96, 220], get_radius=220, pickable=True,
                    radius_min_pixels=5,
                )
                st.pydeck_chart(pdk.Deck(
                    layers=[layer], initial_view_state=pdk.ViewState(
                        latitude=float(pins['latitude'].mean()), longitude=float(pins['longitude'].mean()), zoom=9.2,
                    ),
                    map_style='light', tooltip={'text': '{nome_escola}\n{rede} · {zona}'},
                ), height=284)
                st.caption(f'{len(pins)} de {len(selected)} escolas com coordenada histórica no recorte.')
        else:
            st.markdown('**Distribuição das taxas divulgadas**')
            if counts:
                figure = px.histogram(selected.dropna(subset=[RATE]), x=RATE, nbins=25,
                                      labels={RATE: 'Taxa de abandono (%)'}, color_discrete_sequence=['#146b66'])
                figure.update_yaxes(title='Escolas')
                figure.update_layout(height=285, margin=dict(l=8, t=9, b=8, r=8))
                st.plotly_chart(figure)

    result = assessment['teste']
    st.markdown('**Validação em municípios mineiros fora do treino**')
    summary = st.columns(3)
    summary[0].metric('Precisão média (AP)', decimal(result['average_precision']))
    summary[1].metric('F1 da classe positiva', decimal(result['f1']))
    summary[2].metric('Recall da classe positiva', percent(result['recall']))
    st.caption(f"{result['n']} escolas de {result['municipios']} municípios no teste estadual. Serro foi reservado à demonstração.")


def individual(schools, assessment):
    st.subheader('Análise de uma escola de Serro')
    local = schools.loc[schools['codigo_ibge'].eq(SERRO)].sort_values('nome_escola')
    school_id = st.selectbox(
        'Escola', local['codigo_inep'].tolist(),
        format_func=local.set_index('codigo_inep')['nome_escola'].to_dict().get,
    )
    current = local.loc[local['codigo_inep'].eq(school_id)]
    pipeline, explainer, scale, kind = load_model()
    score = float(pipeline.predict_proba(current[list(FEATURES)])[0, 1])
    threshold = assessment['limiar']
    items = st.columns(3)
    items[0].metric('Escore do modelo', decimal(score))
    items[1].metric('Limiar na demonstração', decimal(threshold))
    items[2].metric('Taxa oficial de abandono de 2025', rate_label(current[RATE].iloc[0]))
    if score >= threshold:
        st.info('Escore acima do limiar. A escola entraria na lista para revisão de contexto pela equipe.')
    else:
        st.info('Escore abaixo do limiar. A equipe continua usando os indicadores e a escuta escolar em sua avaliação.')
    if kind == 'dummy':
        st.info('O modelo de referência usa um escore constante. Todas as contribuições são zero.')
    else:
        st.markdown('**Como as variáveis compõem este escore**')
        explained = local_explanation(pipeline, explainer, kind, current)
        shap.plots.waterfall(explained, max_display=9, show=False)
        fig = plt.gcf()
        fig.set_size_inches(9.4, 4.8)
        fig.tight_layout()
        left, _ = st.columns([4, 1])
        left.pyplot(fig, clear_figure=True)
        plt.close(fig)
        st.caption(f'O eixo está na escala de {scale}. As contribuições explicam o cálculo do modelo.')

    with st.expander('Dados públicos usados pelo modelo nesta escola'):
        selected = current[list(FEATURES)].iloc[0]
        display = pd.DataFrame({'Variável': [FEATURES[key] for key in selected.index],
                                'Valor observado': [f'{v:g}' if isinstance(v, float) and pd.notna(v)
                                                    else str(v) if pd.notna(v) else 'Ausente' for v in selected]})
        st.dataframe(display, hide_index=True, width='stretch')


def global_view(shap_table):
    st.subheader('Importância das variáveis no teste')
    one, two = st.columns(2)
    zone = one.selectbox('Localização no teste estadual', ['Todas', *sorted(shap_table['grupo_zona'].unique())],
                         key='zone_shap')
    count = two.slider('Quantidade de variáveis', min_value=4, max_value=len(FEATURES), value=8)
    subset = shap_table if zone == 'Todas' else shap_table.loc[shap_table['grupo_zona'].eq(zone)]
    ranking = subset[list(FEATURES)].abs().mean().nlargest(count).rename(index=FEATURES).rename(
        'SHAP absoluto médio',
    ).rename_axis('Variável').reset_index()
    figure = px.bar(ranking, x='SHAP absoluto médio', y='Variável', orientation='h',
                    color_discrete_sequence=['#146b66'])
    figure.update_yaxes(autorange='reversed', title=None)
    figure.update_layout(height=430, margin=dict(l=12, t=10, b=10, r=12))
    st.plotly_chart(figure)
    st.caption(
        f'{len(subset)} escolas neste recorte da amostra de teste. A média usa a magnitude das '
        'contribuições. Variáveis relacionadas podem repartir importância entre si.'
    )


st.title('Abandono escolar nos anos finais')
st.caption('Tecendo Redes de Proteção · Fundação CRIASER · Projeto Integrado em Ciência de Dados · Unimontes')
st.warning(LIMITS)
schools, assessment, shap_table, coordinates = load_tables()
page = st.sidebar.radio('Navegação', ['Panorama', 'Análise por escola', 'Importância das variáveis'])
st.sidebar.caption('Dados públicos do Inep · ano letivo de 2025')
if page == 'Panorama':
    overview(schools, assessment, coordinates)
elif page == 'Análise por escola':
    individual(schools, assessment)
else:
    global_view(shap_table)
