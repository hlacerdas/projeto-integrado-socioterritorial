from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'resultados'
YEAR = 2025
SERRO = 3167103
SEED = 42

SCHOOL_FEATURES = {
    'IN_AGUA_POTAVEL': 'Água potável',
    'IN_BANDA_LARGA': 'Banda larga',
    'IN_INTERNET_ALUNOS': 'Internet para estudantes',
    'IN_BIBLIOTECA_SALA_LEITURA': 'Biblioteca ou sala de leitura',
    'IN_QUADRA_ESPORTES': 'Quadra esportiva',
    'IN_BANHEIRO_PNE': 'Banheiro acessível',
    'IN_ORGAO_GREMIO_ESTUDANTIL': 'Grêmio estudantil',
    'QT_SALAS_UTILIZADAS': 'Salas utilizadas',
}
ENROLLMENT_FEATURES = {
    'QT_MAT_FUND_AF': 'Matrículas nos anos finais',
    'QT_MAT_FUND_AF_N': 'Matrículas em turno noturno',
    'QT_MAT_FUND_AF_INT': 'Matrículas em tempo integral',
    'QT_TRANSP_PUBLICO': 'Matrículas com transporte público, todas as etapas',
}
FEATURES = {
    'rede': 'Rede de ensino',
    'zona': 'Localização',
    **SCHOOL_FEATURES,
    **ENROLLMENT_FEATURES,
}
NUMERIC = list(SCHOOL_FEATURES) + list(ENROLLMENT_FEATURES)
CATEGORICAL = ['rede', 'zona']
TARGET = 'abandono_registrado'
RATE = 'taxa_abandono'
LIMITS = (
    'Validação retrospectiva de 2025. O desempenho foi baixo nas escolas rurais do teste. '
    'O escore é exploratório e se refere à escola e à taxa publicada. A decisão exige '
    'leitura compartilhada com a escola e a rede de proteção.'
)
