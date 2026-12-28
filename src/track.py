"""Leva os resultados de avaliação de cada execução para o MLflow local."""
import json
import os

from mlflow import MlflowClient

from .config import RESULTS, ROOT


def main():
    # O arquivo de tracking é local. O JSON e a tabela em Markdown acompanham a entrega.
    os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE', 'true')
    uri = (ROOT / 'mlruns').resolve().as_uri()
    client = MlflowClient(tracking_uri=uri)
    name = 'Tecendo Redes · abandono escolar'
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)

    source = RESULTS / 'avaliacao.json'
    evaluation = json.loads(source.read_text(encoding='utf-8'))
    for row in evaluation['experimentos']:
        selected = row['model'] == evaluation['modelo_escolhido']
        run = client.create_run(experiment_id=experiment_id, run_name=row['model'])
        run_id = run.info.run_id
        client.log_param(run_id, 'seed', evaluation['seed'])
        client.set_tag(run_id, 'selecionado', str(selected).lower())
        for key, value in row['params'].items():
            client.log_param(run_id, key, value)
        for metric, stats in row['cv'].items():
            for stat, value in stats.items():
                client.log_metric(run_id, f'cv_{metric}_{stat}', value)
        if selected:
            client.log_param(run_id, 'limiar_final', evaluation['limiar'])
            for metric in ('average_precision', 'roc_auc', 'f1', 'precision', 'recall'):
                client.log_metric(run_id, f'teste_{metric}', evaluation['teste'][metric])
            client.log_artifact(run_id, str(source))
        client.set_terminated(run_id)
        print(row['model'], run_id)


if __name__ == '__main__':
    main()
