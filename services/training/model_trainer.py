# -*- coding: utf-8 -*-
"""
Модуль обучения модели классификации CAD моделей
"""

import os
import time
import numpy as np
import json
from datetime import datetime
from typing import Dict, Tuple
import logging

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from shared.config import MODELS_DIR, LOGS_DIR, MODEL_CONFIG
from services.training.data_preparation import DatasetPreparer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Класс для обучения моделей классификации"""
    
    def __init__(self):
        """Инициализация тренера моделей"""
        self.models = {}
        self.training_history = {}
        self.training_stats = {}
        self.preparer = DatasetPreparer()
        
        logger.info("Инициализирован тренер моделей")
    
    def train_neural_network(self, X_train, X_test, y_train, y_test, num_classes: int) -> Dict:
        """
        Обучение нейронной сети
        
        Args:
            X_train, X_test, y_train, y_test: Данные для обучения
            num_classes: Количество классов
            
        Returns:
            Результаты обучения
        """
        logger.info("Начало обучения нейронной сети...")
        start_time = time.time()
        
        # Создание модели
        model = self._create_neural_network(X_train.shape[1], num_classes)
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                os.path.join(MODELS_DIR, 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Обучение
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=MODEL_CONFIG['epochs'],
            batch_size=MODEL_CONFIG['batch_size'],
            callbacks=callbacks,
            verbose=1
        )
        
        training_time = time.time() - start_time
        
        # Оценка модели
        train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        
        # Предсказания
        y_pred = np.argmax(model.predict(X_test), axis=1)
        
        # Сохранение модели
        model.save(os.path.join(MODELS_DIR, 'neural_network_model.h5'))
        
        results = {
            'model_name': 'Neural Network',
            'training_time': training_time,
            'train_accuracy': float(train_acc),
            'test_accuracy': float(test_acc),
            'train_loss': float(train_loss),
            'test_loss': float(test_loss),
            'history': {
                'loss': [float(x) for x in history.history['loss']],
                'accuracy': [float(x) for x in history.history['accuracy']],
                'val_loss': [float(x) for x in history.history['val_loss']],
                'val_accuracy': [float(x) for x in history.history['val_accuracy']]
            },
            'predictions': y_pred.tolist()
        }
        
        self.models['neural_network'] = model
        self.training_history['neural_network'] = results
        
        logger.info(f"Обучение нейронной сети завершено за {training_time:.2f} сек")
        logger.info(f"Точность на тренировке: {train_acc:.4f}")
        logger.info(f"Точность на тесте: {test_acc:.4f}")
        
        return results
    
    def _create_neural_network(self, input_dim: int, num_classes: int) -> keras.Model:
        """Создание архитектуры нейронной сети"""
        model = models.Sequential([
            layers.Input(shape=(input_dim,)),
            
            # Первый блок
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Второй блок
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            
            # Третий блок
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Четвертый блок
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            # Выходной слой
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=MODEL_CONFIG['learning_rate']),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_random_forest(self, X_train, X_test, y_train, y_test) -> Dict:
        """Обучение Random Forest"""
        logger.info("Начало обучения Random Forest...")
        start_time = time.time()
        
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=MODEL_CONFIG['random_state'],
            n_jobs=-1,
            verbose=1
        )
        
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Оценка
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        y_pred = model.predict(X_test)
        
        # Сохранение модели
        joblib.dump(model, os.path.join(MODELS_DIR, 'random_forest_model.pkl'))
        
        results = {
            'model_name': 'Random Forest',
            'training_time': training_time,
            'train_accuracy': float(train_acc),
            'test_accuracy': float(test_acc),
            'feature_importance': model.feature_importances_.tolist(),
            'predictions': y_pred.tolist()
        }
        
        self.models['random_forest'] = model
        self.training_history['random_forest'] = results
        
        logger.info(f"Обучение Random Forest завершено за {training_time:.2f} сек")
        logger.info(f"Точность на тренировке: {train_acc:.4f}")
        logger.info(f"Точность на тесте: {test_acc:.4f}")
        
        return results
    
    def train_gradient_boosting(self, X_train, X_test, y_train, y_test) -> Dict:
        """Обучение Gradient Boosting"""
        logger.info("Начало обучения Gradient Boosting...")
        start_time = time.time()
        
        model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=10,
            random_state=MODEL_CONFIG['random_state'],
            verbose=1
        )
        
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Оценка
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        y_pred = model.predict(X_test)
        
        # Сохранение модели
        joblib.dump(model, os.path.join(MODELS_DIR, 'gradient_boosting_model.pkl'))
        
        results = {
            'model_name': 'Gradient Boosting',
            'training_time': training_time,
            'train_accuracy': float(train_acc),
            'test_accuracy': float(test_acc),
            'feature_importance': model.feature_importances_.tolist(),
            'predictions': y_pred.tolist()
        }
        
        self.models['gradient_boosting'] = model
        self.training_history['gradient_boosting'] = results
        
        logger.info(f"Обучение Gradient Boosting завершено за {training_time:.2f} сек")
        logger.info(f"Точность на тренировке: {train_acc:.4f}")
        logger.info(f"Точность на тесте: {test_acc:.4f}")
        
        return results
    
    def generate_report(self, y_test, label_encoder) -> str:
        """Генерация отчета о результатах обучения"""
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("ОТЧЕТ ПО ОБУЧЕНИЮ МОДЕЛЕЙ КЛАССИФИКАЦИИ CAD МОДЕЛЕЙ")
        report_lines.append("=" * 80)
        report_lines.append(f"\nДата и время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Статистика по моделям
        report_lines.append("\n--- СРАВНЕНИЕ МОДЕЛЕЙ ---\n")
        for model_name, results in self.training_history.items():
            report_lines.append(f"\nМодель: {results['model_name']}")
            report_lines.append(f"  Время обучения: {results['training_time']:.2f} сек ({results['training_time']/60:.2f} мин)")
            report_lines.append(f"  Точность на тренировке: {results['train_accuracy']:.4f} ({results['train_accuracy']*100:.2f}%)")
            report_lines.append(f"  Точность на тесте: {results['test_accuracy']:.4f} ({results['test_accuracy']*100:.2f}%)")
        
        # Детальная классификация для лучшей модели
        best_model_name = max(self.training_history.items(), 
                             key=lambda x: x[1]['test_accuracy'])[0]
        best_results = self.training_history[best_model_name]
        
        report_lines.append(f"\n\n--- ЛУЧШАЯ МОДЕЛЬ: {best_results['model_name']} ---\n")
        
        # Classification report
        y_pred = np.array(best_results['predictions'])
        class_names = label_encoder.classes_
        
        report_lines.append("\nОтчет по классификации:\n")
        report_lines.append(classification_report(y_test, y_pred, target_names=class_names))
        
        report_text = "\n".join(report_lines)
        
        # Сохранение отчета
        report_path = os.path.join(LOGS_DIR, f"training_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        logger.info(f"Отчет сохранен: {report_path}")
        
        return report_text
    
    def plot_training_history(self):
        """Визуализация истории обучения"""
        for model_name, results in self.training_history.items():
            if 'history' in results:
                fig, axes = plt.subplots(1, 2, figsize=(15, 5))
                
                # Loss
                axes[0].plot(results['history']['loss'], label='Train Loss')
                axes[0].plot(results['history']['val_loss'], label='Val Loss')
                axes[0].set_title(f'{results["model_name"]} - Loss')
                axes[0].set_xlabel('Epoch')
                axes[0].set_ylabel('Loss')
                axes[0].legend()
                axes[0].grid(True)
                
                # Accuracy
                axes[1].plot(results['history']['accuracy'], label='Train Accuracy')
                axes[1].plot(results['history']['val_accuracy'], label='Val Accuracy')
                axes[1].set_title(f'{results["model_name"]} - Accuracy')
                axes[1].set_xlabel('Epoch')
                axes[1].set_ylabel('Accuracy')
                axes[1].legend()
                axes[1].grid(True)
                
                plt.tight_layout()
                plt.savefig(os.path.join(LOGS_DIR, f'{model_name}_history.png'), dpi=300, bbox_inches='tight')
                plt.close()
            
            elif 'feature_importance' in results:
                # Визуализация важности признаков
                feature_imp = np.array(results['feature_importance'])
                # Берем топ 20 признаков
                indices = np.argsort(feature_imp)[::-1][:20]
                
                plt.figure(figsize=(12, 6))
                plt.title(f'{results["model_name"]} - Top 20 Feature Importance')
                plt.bar(range(len(indices)), feature_imp[indices], align='center')
                plt.xticks(range(len(indices)), indices)
                plt.xlabel('Feature Index')
                plt.ylabel('Importance')
                plt.grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.savefig(os.path.join(LOGS_DIR, f'{model_name}_feature_importance.png'), dpi=300, bbox_inches='tight')
                plt.close()


def main():
    """Основная функция обучения"""
    print("Начало процесса обучения моделей...")
    
    # Подготовка данных
    preparer = DatasetPreparer()
    preparer.analyze_dataset()
    X_train, X_test, y_train, y_test = preparer.prepare_dataset()
    
    num_classes = len(np.unique(y_train))
    
    # Обучение моделей
    trainer = ModelTrainer()
    
    # 1. Neural Network
    trainer.train_neural_network(X_train, X_test, y_train, y_test, num_classes)
    
    # 2. Random Forest
    trainer.train_random_forest(X_train, X_test, y_train, y_test)
    
    # 3. Gradient Boosting
    trainer.train_gradient_boosting(X_train, X_test, y_train, y_test)
    
    # Генерация отчета
    label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.pkl'))
    report = trainer.generate_report(y_test, label_encoder)
    print("\n" + report)
    
    # Визуализация
    trainer.plot_training_history()
    
    print("\nОбучение завершено!")


if __name__ == "__main__":
    main()

