"""Adapta a carga por código Inep do Tecendo Redes para o recorte estadual."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from python_calamine import CalamineWorkbook

from .config import DATA, ENROLLMENT_FEATURES, RATE, SCHOOL_FEATURES, SERRO, TARGET, YEAR

KEY = ['NU_ANO_CENSO', 'CO_MUNICIPIO', 'CO_ENTIDADE']
SCHOOL_COLUMNS = KEY + [
    'NO_ENTIDADE', 'NO_MUNICIPIO', 'NO_DISTRITO', 'TP_DEPENDENCIA',
    'TP_LOCALIZACAO', 'TP_SITUACAO_FUNCIONAMENTO', 'IN_COMUM_FUND_AF',
] + list(SCHOOL_FEATURES)
RENAME = {
    'NU_ANO_CENSO': 'ano', 'CO_MUNICIPIO': 'codigo_ibge', 'CO_ENTIDADE': 'codigo_inep',
    'NO_ENTIDADE': 'nome_escola', 'NO_MUNICIPIO': 'municipio', 'NO_DISTRITO': 'distrito',
    'TP_DEPENDENCIA': 'rede', 'TP_LOCALIZACAO': 'zona',
}


def member(archive, prefix, extension):
    names = [
        name for name in archive.namelist()
        if Path(name).name.lower().startswith(prefix) and name.lower().endswith(extension)
    ]
    if len(names) != 1:
        raise ValueError(f'Esperava um arquivo {prefix}*{extension}. Encontrei {names}.')
    return names[0]


def censo_table(archive, prefix, columns):
    name = member(archive, prefix, '.csv')
    with archive.open(name) as source:
        data = pd.read_csv(source, sep=';', encoding='latin-1', usecols=columns, low_memory=False)
    return data.loc[data['CO_MUNICIPIO'].between(3100000, 3199999)].copy()


def censo(archive_path):
    with ZipFile(archive_path) as archive:
        schools = censo_table(archive, 'tabela_escola_', SCHOOL_COLUMNS)
        enrollments = censo_table(archive, 'tabela_matricula_', KEY + list(ENROLLMENT_FEATURES))

    schools = schools.loc[
        schools['TP_SITUACAO_FUNCIONAMENTO'].eq(1) & schools['TP_DEPENDENCIA'].isin([1, 2, 3])
        & schools['IN_COMUM_FUND_AF'].eq(1)
    ].drop(columns=['TP_SITUACAO_FUNCIONAMENTO', 'IN_COMUM_FUND_AF'])
    data = schools.merge(enrollments, on=KEY, how='left', validate='one_to_one').rename(columns=RENAME)
    data['rede'] = data['rede'].map({1: 'Federal', 2: 'Estadual', 3: 'Municipal'})
    data['zona'] = data['zona'].map({1: 'Urbana', 2: 'Rural'})
    for column in SCHOOL_FEATURES:
        if column.startswith('IN_') and not data[column].dropna().isin([0, 1]).all():
            raise ValueError(f'Indicador binário fora de 0–1: {column}')
    if not data['ano'].eq(YEAR).all() or data[['rede', 'zona']].isna().any().any():
        raise ValueError('Ano, rede ou zona incompatível com o recorte.')
    if data[list(ENROLLMENT_FEATURES) + ['QT_SALAS_UTILIZADAS']].lt(0).any().any():
        raise ValueError('Contagens do Censo não podem ser negativas.')
    return data


def rate_value(value):
    # Na edição 2025, a coluna 3_CAT_FUN_AF já vem em pontos percentuais.
    text = str(value if value is not None else '').strip()
    if text in {'', '-', '--', '---', '…', '...', '..', 'X', 'NA', 'N/A', '*', '**'}:
        return None
    rate = float(text.rstrip('%').replace(',', '.'))
    if not 0 <= rate <= 100:
        raise ValueError(f'Taxa de abandono fora de 0–100: {text}')
    return rate


def rendimento(archive_path):
    with ZipFile(archive_path) as archive:
        xlsx = io.BytesIO(archive.read(member(archive, 'tx_rend_escolas_2025', '.xlsx')))
    workbook = CalamineWorkbook.from_filelike(xlsx)
    sheet = workbook.get_sheet_by_name('ESCOLAS')
    positions = None
    data = []
    required = {'NU_ANO_CENSO', 'SG_UF', 'CO_MUNICIPIO', 'CO_ENTIDADE', '3_CAT_FUN_AF'}
    for row in sheet.iter_rows():
        if positions is None:
            if required.issubset(set(row)):
                positions = {name: row.index(name) for name in required}
            continue
        if row[positions['SG_UF']] != 'MG':
            continue
        if int(row[positions['NU_ANO_CENSO']]) != YEAR:
            raise ValueError('Ano inesperado na planilha de rendimento.')
        data.append((
            int(row[positions['CO_MUNICIPIO']]), int(row[positions['CO_ENTIDADE']]),
            rate_value(row[positions['3_CAT_FUN_AF']]),
        ))

    result = pd.DataFrame(data, columns=['codigo_ibge', 'codigo_inep', RATE])
    if result.empty or result.duplicated(['codigo_ibge', 'codigo_inep']).any():
        raise ValueError('Rendimento de Minas Gerais vazio ou com chave duplicada.')
    return result


def fingerprint(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def preparar(censo_zip, rendimento_zip, mapa, destination):
    c = censo(censo_zip)
    r = rendimento(rendimento_zip)
    data = c.merge(r, on=['codigo_ibge', 'codigo_inep'], how='left', indicator=True, validate='one_to_one')
    data[TARGET] = data[RATE].gt(0).where(data[RATE].notna()).astype('Int64')
    coverage = data['_merge'].value_counts().to_dict()
    data = data.drop(columns='_merge').sort_values(['codigo_ibge', 'codigo_inep'])
    serro = data['codigo_ibge'].eq(SERRO)

    # O cadastro público reaproveita a localização histórica, sem consultar formulários.
    geo = pd.read_csv(mapa, usecols=['codigo_inep', 'latitude', 'longitude', 'fonte_coordenada'])
    geo = geo.loc[geo['codigo_inep'].isin(data.loc[serro, 'codigo_inep'])]
    geo = geo.dropna(subset=['latitude', 'longitude']).sort_values('codigo_inep')
    if geo['codigo_inep'].duplicated().any():
        raise ValueError('Mapa de Serro com código Inep duplicado.')

    destination.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination / 'escolas_mg_2025.csv.gz', index=False,
                compression={'method': 'gzip', 'mtime': 0})
    geo.to_csv(destination / 'coordenadas_serro.csv', index=False)

    info = {
        'ano': YEAR, 'ambito': 'Escolas públicas ativas com oferta comum dos anos finais, Minas Gerais',
        'escolas_censo_elegiveis': len(c), 'escolas_rendimento_mg_todas_etapas': len(r),
        'duplicatas_chave_censo_elegivel': int(c.duplicated(['codigo_ibge', 'codigo_inep']).sum()),
        'duplicatas_chave_rendimento': int(r.duplicated(['codigo_ibge', 'codigo_inep']).sum()),
        'duplicatas_base_final': int(data.duplicated(['codigo_ibge', 'codigo_inep']).sum()),
        'censo_com_chave_no_rendimento': int(coverage['both']),
        'censo_sem_chave_no_rendimento': int(coverage['left_only']),
        'taxas_ausentes_apos_cruzamento': int(data[RATE].isna().sum()),
        'taxas_sem_valor_em_chaves_pareadas': int(coverage['both'] - data[RATE].notna().sum()),
        'escolas_mg_com_alvo': int(data[RATE].notna().sum()),
        'escolas_serro_elegiveis': int(serro.sum()),
        'escolas_serro_com_alvo': int(data.loc[serro, RATE].notna().sum()),
        'escolas_serro_taxa_positiva': int(data.loc[serro, TARGET].eq(1).sum()),
        'escolas_serro_com_coordenada': len(geo),
        'arquivos_de_origem': {p.name: fingerprint(p) for p in (censo_zip, rendimento_zip, mapa)},
    }
    (destination / 'proveniencia.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Monta a base estadual a partir de arquivos oficiais do Inep.')
    parser.add_argument('--censo', type=Path, required=True)
    parser.add_argument('--rendimento', type=Path, required=True)
    parser.add_argument('--mapa', type=Path)
    parser.add_argument('--saida', type=Path, default=DATA)
    args = parser.parse_args()
    # Sem arquivo de origem do mapa, reutiliza somente as coordenadas públicas do recorte.
    print(json.dumps(preparar(args.censo, args.rendimento, args.mapa or DATA / 'coordenadas_serro.csv',
                              args.saida), ensure_ascii=False, indent=2))
