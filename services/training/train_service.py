# -*- coding: utf-8 -*-
"""
Скрипт для обучения моделей через командную строку.
Акцент сделан на Gradient Boosting согласно анализу требований.
"""

import sys
import time
from datetime import datetime
from typing import Dict, Any


def run_training() -> Dict[str, Any]:
    """
    Запуск цикла обучения модели (Gradient Boosting).

    Возвращает словарь с результатами по модели и общей статистикой.
    """
    print("=" * 80)
    print("ОБУЧЕНИЕ СИСТЕМЫ КЛАССИФИКАЦИИ CAD МОДЕЛЕЙ (СЕРВИС ОБУЧЕНИЯ)")
    print("=" * 80)
    print(f"\nНачало обучения: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    start_time = time.time()

    # Импорт модулей
    print("Загрузка модулей...")
    from services.training.data_preparation import DatasetPreparer
    from services.training.model_trainer import ModelTrainer
    import joblib
    from shared.config import MODELS_DIR
    import os

    # Подготовка данных
    print("\n" + "=" * 80)
    print("ЭТАП 1: АНАЛИЗ И ПОДГОТОВКА ДАТАСЕТА")
    print("=" * 80)

    preparer = DatasetPreparer()
    stats = preparer.analyze_dataset()

    print(f"\nВсего классов: {stats['total']['num_classes']}")
    print(f"Тренировочных образцов: {stats['total']['train_samples']}")
    print(f"Тестовых образцов: {stats['total']['test_samples']}")
    print(f"Всего образцов: {stats['total']['total_samples']}")

    print("\nИзвлечение признаков из моделей...")
    X_train, X_test, y_train, y_test = preparer.prepare_dataset()

    num_classes = len(preparer.classes)
    print(f"\n✅ Датасет подготовлен:")
    print(f"   - Тренировочная выборка: {X_train.shape}")
    print(f"   - Тестовая выборка: {X_test.shape}")
    print(f"   - Количество классов: {num_classes}")

    # Обучение моделей
    print("\n" + "=" * 80)
    print("ЭТАП 2: ОБУЧЕНИЕ МОДЕЛЕЙ (GRADIENT BOOSTING)")
    print("=" * 80)

    trainer = ModelTrainer()

    # Gradient Boosting (Priority)
    print("\n[1/1] Обучение Gradient Boosting...")
    gb_start = time.time()
    gb_result = trainer.train_gradient_boosting(X_train, X_test, y_train, y_test)
    gb_time = time.time() - gb_start
    print(f"✅ Gradient Boosting обучен за {gb_time:.2f} сек ({gb_time/60:.2f} мин)")
    print(f"   Точность на тренировке: {gb_result['train_accuracy']:.4f} ({gb_result['train_accuracy']*100:.2f}%)")
    print(f"   Точность на тесте: {gb_result['test_accuracy']:.4f} ({gb_result['test_accuracy']*100:.2f}%)")

    # Генерация отчета
    print("\n" + "=" * 80)
    print("ЭТАП 3: ГЕНЕРАЦИЯ ОТЧЕТОВ")
    print("=" * 80)

    label_encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    report = trainer.generate_report(y_test, label_encoder)

    print("\n" + report)

    # Визуализация
    print("\nГенерация графиков...")
    trainer.plot_training_history()
    print("✅ Графики сохранены в директории logs/")

    # Итоговая статистика
    total_time = time.time() - start_time

    print("\n" + "=" * 80)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 80)
    print(f"\nОбщее время обучения: {total_time:.2f} сек ({total_time/60:.2f} мин)")
    print(f"Окончание: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\n📊 РЕЗУЛЬТАТ:")
    print("-" * 80)
    print(f"{'Модель':<25} {'Время (сек)':<15} {'Точность (train)':<20} {'Точность (test)':<20}")
    print("-" * 80)
    print(f"{'Gradient Boosting':<25} {gb_time:<15.2f} {gb_result['train_accuracy']*100:<20.2f} {gb_result['test_accuracy']*100:<20.2f}")
    print("-" * 80)

    best_model = ("Gradient Boosting", gb_result["test_accuracy"])
    print(f"\n🏆 Выбранная модель: {best_model[0]} (точность: {best_model[1]*100:.2f}%)")

    print("\n✅ Модель сохранена в директории models/")
    print("✅ Отчеты сохранены в директории logs/")

    return {
        "total_time_sec": float(total_time),
        "dataset": stats["total"],
        "gradient_boosting": {**gb_result, "training_time": float(gb_time)},
        "best_model": {"name": best_model[0], "test_accuracy": float(best_model[1])},
    }


def main() -> int:
    """CLI-обёртка для обучения, совместимая с sys.exit."""
    try:
        _ = run_training()
        return 0
    except Exception as e:
        print(f"\n❌ ОШИБКА: {str(e)}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
