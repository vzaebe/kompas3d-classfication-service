import mlflow
import typer
from omegaconf import DictConfig

import hydra
import train_models


app = typer.Typer(help="CLI для обучения, оценки и инференса 3D/CAD-моделей.")


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def _train(cfg: DictConfig) -> None:
    """
    Команда обучения, интегрирующая существующий скрипт train_models
    с конфигурациями Hydra и трекингом в MLflow.
    """

    # Инициализация MLflow (локальное хранилище в каталоге mlruns/)
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("prime_cad_baseline")

    with mlflow.start_run(run_name="baseline_mcb_b"):
        # Логируем базовые параметры из конфигурации
        mlflow.log_param("seed", cfg.get("seed", None))
        mlflow.log_param("device", cfg.get("device", None))
        mlflow.log_param("dataset_config", cfg.get("dataset_config", None))
        mlflow.log_param("model_config", cfg.get("model_config", None))
        mlflow.log_param("trainer_config", cfg.get("trainer_config", None))
        mlflow.log_param("evaluation_config", cfg.get("evaluation_config", None))

        # Запуск фактического обучения (существующий pipeline)
        results = train_models.run_training()

        # Логирование метрик по моделям
        nn = results.get("neural_network", {})
        rf = results.get("random_forest", {})
        gb = results.get("gradient_boosting", {})
        best = results.get("best_model", {})

        def _log_model_metrics(prefix: str, res: dict) -> None:
            if not res:
                return
            if "train_accuracy" in res:
                mlflow.log_metric(f"{prefix}_train_accuracy", res["train_accuracy"])
            if "test_accuracy" in res:
                mlflow.log_metric(f"{prefix}_test_accuracy", res["test_accuracy"])
            if "training_time" in res:
                mlflow.log_metric(f"{prefix}_training_time_sec", res["training_time"])

        _log_model_metrics("nn", nn)
        _log_model_metrics("rf", rf)
        _log_model_metrics("gb", gb)

        if "total_time_sec" in results:
            mlflow.log_metric("total_training_time_sec", results["total_time_sec"])
        if best:
            mlflow.log_param("best_model_name", best.get("name"))
            if "test_accuracy" in best:
                mlflow.log_metric("best_model_test_accuracy", best["test_accuracy"])

        typer.echo("Обучение завершено, результаты зафиксированы в MLflow (./mlruns).")


@app.command()
def train() -> None:
    """Запуск обучения с использованием Hydra-конфигурации и MLflow."""

    _train()


if __name__ == "__main__":
    app()


