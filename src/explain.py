import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

from .config import CATEGORICAL, DATA, FEATURES, NUMERIC, RESULTS, SEED
from .train import load_data, split_groups


def explainer_for(pipeline, background):
    pre = pipeline.named_steps['preprocess']
    model = pipeline.named_steps['model']
    transformed = pre.transform(background[list(FEATURES)])
    if isinstance(model, RandomForestClassifier):
        return shap.TreeExplainer(model), 'escore de abandono', 'rf'
    if isinstance(model, DummyClassifier):
        return None, 'escore de abandono', 'dummy'
    return shap.LinearExplainer(model, transformed), 'log-odds de abandono', 'linear'


def grouped_shap(pipeline, explainer, model_type, frame):
    """Soma contribuições das colunas one-hot da mesma variável de origem."""
    pre = pipeline.named_steps['preprocess']
    model = pipeline.named_steps['model']
    x = pre.transform(frame[list(FEATURES)])
    feature_order = list(FEATURES)
    probability = pipeline.predict_proba(frame[list(FEATURES)])[:, 1]
    if model_type == 'dummy':
        return np.zeros((len(frame), len(feature_order))), probability, probability

    values = explainer(x)
    if model_type == 'rf':
        raw = np.asarray(values.values[:, :, 1])
        base = np.asarray(values.base_values[:, 1])
        expected = probability
    else:
        raw = np.asarray(values.values)
        base = np.asarray(values.base_values)
        expected = model.decision_function(x)

    n_numeric = len(NUMERIC)
    grouped = {name: raw[:, i] for i, name in enumerate(NUMERIC)}
    encoder = pre.named_transformers_['categorical'].named_steps['encode']
    offset = n_numeric
    for name, categories in zip(CATEGORICAL, encoder.categories_):
        grouped[name] = raw[:, offset:offset + len(categories)].sum(axis=1)
        offset += len(categories)
    array = np.column_stack([grouped[name] for name in feature_order])
    if not np.allclose(base + array.sum(axis=1), expected, rtol=1e-5, atol=1e-6):
        raise ValueError('As contribuições SHAP não recompõem a saída do modelo.')
    return array, base, expected


def local_explanation(pipeline, explainer, model_type, row):
    values, base, _ = grouped_shap(pipeline, explainer, model_type, row)
    return shap.Explanation(
        values=values[0], base_values=base[0],
        feature_names=list(FEATURES.values()),
    )


def generate(data_dir=DATA, results_dir=RESULTS):
    model = joblib.load(results_dir / 'modelo.joblib')
    train, test, serro = split_groups(load_data(data_dir))
    background = train[list(FEATURES)].sample(n=min(128, len(train)), random_state=SEED)
    sample = test.sample(n=min(320, len(test)), random_state=SEED)
    explainer, unit, model_type = explainer_for(model, background)
    values, _, _ = grouped_shap(model, explainer, model_type, sample)
    grouped_shap(model, explainer, model_type, serro)
    background.to_csv(results_dir / 'shap_referencia.csv', index=False)
    pd.DataFrame(values, columns=list(FEATURES)).assign(
        grupo_zona=sample['zona'].to_numpy(),
        grupo_rede=sample['rede'].to_numpy(),
    ).to_csv(results_dir / 'shap_amostra_teste.csv.gz', index=False,
             compression={'method': 'gzip', 'mtime': 0})
    metadata = {'escala': unit, 'tipo': model_type, 'n_referencia_treino': len(background),
                'n_amostra_teste': len(sample)}
    (results_dir / 'shap_metadados.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8',
    )
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dados', type=Path, default=DATA)
    parser.add_argument('--saida', type=Path, default=RESULTS)
    args = parser.parse_args()
    print(generate(args.dados, args.saida))
