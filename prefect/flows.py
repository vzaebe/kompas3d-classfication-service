from __future__ import annotations

from typing import Any, Dict

from omegaconf import DictConfig, OmegaConf
from prefect import flow, task

from data_preparation import DatasetPreparer
from model_trainer import ModelTrainer


@task
def load_config(cfg: DictConfig) -> Dict[str, Any]:
    """Преобразует Hydra-конфигурацию в обычный словарь для логирования."""

    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[no-any-return]


@task
def ingestion_and_preparation() -> Dict[str, Any]:
    """
    Интегрированный этап ingestion → validation → featurization для текущего проекта.

    Использует DatasetPreparer из существующего кода.
    """

    preparer = DatasetPreparer()
    stats = preparer.analyze_dataset()
    X_train, X_test, y_train, y_test = preparer.prepare_dataset()

    return {
        "stats": stats,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "num_classes": len(preparer.classes),
    }


@task
def train_models_task(data: Dict[str, Any]) -> Dict[str, Any]:
    """Этап обучения моделей с использованием ModelTrainer."""

    trainer = ModelTrainer()

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    num_classes = data["num_classes"]

    nn_result = trainer.train_neural_network(X_train, X_test, y_train, y_test, num_classes)
    rf_result = trainer.train_random_forest(X_train, X_test, y_train, y_test)
    gb_result = trainer.train_gradient_boosting(X_train, X_test, y_train, y_test)

    return {
        "neural_network": nn_result,
        "random_forest": rf_result,
        "gradient_boosting": gb_result,
    }


@flow(name="class_oil_cad_training_flow")
def class_oil_cad_training_flow(cfg: DictConfig) -> Dict[str, Any]:
    """
    Prefect-flow для контура обучения CLASS OIL CAD.

    На текущем этапе оборачивает существующие классы DatasetPreparer и ModelTrainer
    без изменения их внутренней логики, но позволяет запускать процесс
    как оркестрируемый flow.
    """

    _ = load_config(cfg)
    data = ingestion_and_preparation()
    results = train_models_task(data)
    return results


if __name__ == "__main__":
    # Пример локального запуска без интеграции с Hydra
    from omegaconf import OmegaConf

    dummy_cfg = OmegaConf.create({"seed": 42})
    class_oil_cad_training_flow(dummy_cfg)


