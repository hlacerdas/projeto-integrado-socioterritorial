import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL, DATA, FEATURES, NUMERIC, RATE, RESULTS, SEED, SERRO, TARGET

CUTOFF = 0.5


def load_data(directory=DATA):
    data = pd.read_csv(directory / 'escolas_mg_2025.csv.gz')
    return data


def split_groups(data):
    valid = data.loc[data[TARGET].notna()]
    serro = valid.loc[valid['codigo_ibge'].eq(SERRO)].reset_index(drop=True)
    mg = valid.loc[valid['codigo_ibge'].ne(SERRO)].reset_index(drop=True)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(folds.split(mg, mg[TARGET], mg['codigo_ibge']))
    train, test = mg.iloc[train_idx], mg.iloc[test_idx]
    return train.reset_index(drop=True), test.reset_index(drop=True), serro


def preprocessor():
    numeric = Pipeline([('fill', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    categorical = Pipeline([
        ('fill', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([('numeric', numeric, NUMERIC), ('categorical', categorical, CATEGORICAL)])


def candidates():
    return {
        'Dummy': DummyClassifier(strategy='prior'),
        'Regressão logística': LogisticRegression(alpha=1.0, max_iter=500, random_state=SEED),
        'Floresta aleatória': RandomForestClassifier(
            n_estimators=140, max_depth=7, min_samples_leaf=18, n_jobs=2, random_state=SEED,
        ),
        'Floresta aleatória 2': RandomForestClassifier(
            n_estimators=140, max_depth=11, min_samples_leaf=12, n_jobs=2, random_state=SEED,
        ),
    }


def measures(y, score, cutoff):
    pred = np.asarray(score) >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) == 2
    return {
        'n': len(y), 'positivas': int(np.sum(y)), 'sinalizadas': int(pred.sum()),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'recall': float(recall_score(y, pred, zero_division=0)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y, score)) if has_both else None,
        'average_precision': float(average_precision_score(y, score)) if has_both else None,
        'matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def cv_results(train):
    x = train[list(FEATURES)]
    y = train[TARGET].astype(int).to_numpy()
    groups = train['codigo_ibge']
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(x, y, groups))
    experiments, predictions = [], {}
    for name, estimator in candidates().items():
        pipeline = Pipeline([('preprocess', preprocessor()), ('model', estimator)])
        scores = []
        out_of_fold = np.full(len(train), np.nan)
        for fit_idx, val_idx in folds:
            assert not set(groups.iloc[fit_idx]).intersection(groups.iloc[val_idx])
            fitted = clone(pipeline).fit(x.iloc[fit_idx], y[fit_idx])
            score = fitted.predict_proba(x.iloc[val_idx])[:, 1]
            out_of_fold[val_idx] = score
            scores.append(measures(y[val_idx], score, CUTOFF))
        assert np.isfinite(out_of_fold).all()
        tracked = ('average_precision', 'roc_auc', 'f1', 'recall')
        summary = {
            key: {'mean': float(np.mean([s[key] for s in scores])),
                  'sd': float(np.std([s[key] for s in scores], ddof=1))}
            for key in tracked
        }
        experiments.append({
            'model': name, 'params': estimator.get_params(), 'cv': summary,
            'folds': scores,
        })
        predictions[name] = out_of_fold
    return experiments, predictions


def choose_cutoff(y, score):
    candidates = [round(float(x), 2) for x in np.arange(0.25, 0.77, 0.02)]
    summaries = {cutoff: measures(y, score, cutoff) for cutoff in candidates}
    # Preferência por recall em empates no F1, com limiar escolhido só em validação.
    best = max(candidates, key=lambda t: (summaries[t]['f1'], summaries[t]['recall']))
    return best, summaries


def evaluation(data, score, cutoff):
    y = data[TARGET].astype(int)
    pred = score >= cutoff
    summary = measures(y, score, cutoff)
    summary['municipios'] = int(data['codigo_ibge'].nunique())
    summary['classification_report'] = classification_report(
        y, pred, labels=[0, 1], target_names=['Taxa zero', 'Taxa positiva'],
        output_dict=True, zero_division=0,
    )
    summary['por_zona'] = {}
    for name, group in data.groupby('zona'):
        summary['por_zona'][name] = measures(group[TARGET].astype(int), score[group.index], cutoff)
    if y.nunique() == 2:
        fpr, tpr, _ = roc_curve(y, score)
        summary['roc'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
    k = int(np.ceil(0.20 * len(y)))
    top = np.argsort(-score, kind='stable')[:k]
    positives = int(y.iloc[top].sum())
    summary['cenario_capacidade_20pct'] = {
        'capacidade': k, 'positivas_captadas': positives,
        'proporcao_positivas_captadas': float(positives / y.sum()) if y.sum() else None,
    }
    return summary


def train_model(data, out=RESULTS):
    train, test, serro = split_groups(data)
    assert not set(train['codigo_ibge']).intersection(test['codigo_ibge'])
    assert SERRO not in set(train['codigo_ibge']) | set(test['codigo_ibge'])
    experiments, oof = cv_results(train)
    best = max(experiments, key=lambda row: row['cv']['average_precision']['mean'])
    name = best['model']
    estimator = candidates()[name]
    cutoff, cutoff_table = choose_cutoff(train[TARGET].astype(int), oof[name])
    model = Pipeline([('preprocess', preprocessor()), ('model', estimator)])
    model.fit(train[list(FEATURES)], train[TARGET].astype(int))
    test_score = model.predict_proba(test[list(FEATURES)])[:, 1]
    serro_score = model.predict_proba(serro[list(FEATURES)])[:, 1]

    results = {
        'seed': SEED, 'ano': int(data['ano'].iloc[0]), 'modelo_escolhido': name,
        'limiar': cutoff, 'limiar_da_tabela_cv': CUTOFF,
        'n_treino': len(train), 'n_municipios_treino': int(train['codigo_ibge'].nunique()),
        'prevalencia_treino': float(train[TARGET].mean()),
        'ocorrencias_treino': int(train[TARGET].sum()), 'experimentos': experiments,
        'selecao_limiar_oof': cutoff_table,
        'teste': evaluation(test, test_score, cutoff),
        'serro': evaluation(serro, serro_score, cutoff),
    }
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / 'modelo.joblib', compress=3)
    (out / 'avaliacao.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for label, table in [('treino', train), ('teste', test), ('serro', serro)]:
        assert not table.empty
        table = table[['codigo_inep', 'codigo_ibge']].assign(conjunto=label)
        if label == 'treino':
            split = table
        else:
            split = pd.concat([split, table], ignore_index=True)
    split.to_csv(out / 'divisao.csv', index=False)
    return model, results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dados', type=Path, default=DATA)
    parser.add_argument('--saida', type=Path, default=RESULTS)
    args = parser.parse_args()
    _, result = train_model(load_data(args.dados), args.saida)
    print(result['modelo_escolhido'], '| limiar:', result['limiar'], '| teste:', {
        k: v for k, v in result['teste'].items() if k not in ('classification_report', 'roc', 'por_zona')
    })
