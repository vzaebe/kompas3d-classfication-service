# -*- coding: utf-8 -*-
"""
Модуль подготовки данных для обучения модели классификации
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import json
import logging
from typing import Tuple, List, Dict
from sklearn.preprocessing import LabelEncoder
import joblib

from shared.feature_extractor import FeatureExtractor
from shared.config import TRAIN_DIR, TEST_DIR, CLASS_NAMES_RU, MODELS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetPreparer:
    """Класс для подготовки датасета"""
    
    def __init__(self, train_dir: str = TRAIN_DIR, test_dir: str = TEST_DIR):
        """
        Инициализация препарера данных
        
        Args:
            train_dir: Директория с тренировочными данными
            test_dir: Директория с тестовыми данными
        """
        self.train_dir = train_dir
        self.test_dir = test_dir
        self.feature_extractor = FeatureExtractor()
        self.label_encoder = LabelEncoder()
        self.classes = []
        self.dataset_stats = {}
        
        logger.info("Инициализирован препарер данных")
    
    def analyze_dataset(self) -> Dict:
        """
        Анализ структуры датасета
        
        Returns:
            Статистика по датасету
        """
        logger.info("Начало анализа датасета...")
        
        stats = {
            'train': {},
            'test': {},
            'total': {},
            'classes': []
        }
        
        # Анализ тренировочной выборки
        if os.path.exists(self.train_dir):
            stats['train'] = self._analyze_directory(self.train_dir)
        
        # Анализ тестовой выборки
        if os.path.exists(self.test_dir):
            stats['test'] = self._analyze_directory(self.test_dir)
        
        # Общая статистика
        all_classes = set(stats['train'].keys()) | set(stats['test'].keys())
        stats['classes'] = sorted(list(all_classes))
        
        total_train = sum(stats['train'].values())
        total_test = sum(stats['test'].values())
        
        stats['total'] = {
            'train_samples': total_train,
            'test_samples': total_test,
            'total_samples': total_train + total_test,
            'num_classes': len(all_classes)
        }
        
        self.dataset_stats = stats
        self.classes = stats['classes']
        
        logger.info(f"Анализ завершен. Всего классов: {len(all_classes)}")
        logger.info(f"Тренировочных образцов: {total_train}")
        logger.info(f"Тестовых образцов: {total_test}")
        
        return stats
    
    def _analyze_directory(self, directory: str) -> Dict[str, int]:
        """Анализ директории с данными"""
        class_counts = {}
        
        for class_name in os.listdir(directory):
            class_path = os.path.join(directory, class_name)
            if os.path.isdir(class_path):
                files = [f for f in os.listdir(class_path) if f.endswith('.obj')]
                class_counts[class_name] = len(files)
        
        return class_counts
    
    def prepare_dataset(self, save_cache: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Подготовка датасета (извлечение признаков)
        
        Args:
            save_cache: Сохранить ли кэш признаков
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        logger.info("Начало подготовки датасета...")
        
        # Проверка наличия кэша
        cache_path = os.path.join(MODELS_DIR, "features_cache.npz")
        if os.path.exists(cache_path) and not save_cache:
            logger.info("Загрузка данных из кэша...")
            return self._load_from_cache(cache_path)
        
        # Извлечение признаков из тренировочных данных
        X_train, y_train = self._extract_features_from_directory(
            self.train_dir, "Обработка тренировочной выборки"
        )
        
        # Извлечение признаков из тестовых данных
        X_test, y_test = self._extract_features_from_directory(
            self.test_dir, "Обработка тестовой выборки"
        )
        
        # Кодирование меток
        all_labels = np.concatenate([y_train, y_test])
        self.label_encoder.fit(all_labels)
        
        y_train_encoded = self.label_encoder.transform(y_train)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        # Сохранение кэша
        if save_cache:
            self._save_to_cache(cache_path, X_train, X_test, y_train_encoded, y_test_encoded)
            
            # Сохранение label encoder
            joblib.dump(self.label_encoder, os.path.join(MODELS_DIR, "label_encoder.pkl"))
            
            # Сохранение списка классов
            classes_info = {
                'classes': self.label_encoder.classes_.tolist(),
                'classes_ru': {cls: CLASS_NAMES_RU.get(cls, cls) for cls in self.label_encoder.classes_}
            }
            with open(os.path.join(MODELS_DIR, "classes.json"), 'w', encoding='utf-8') as f:
                json.dump(classes_info, f, ensure_ascii=False, indent=2)
        
        logger.info("Подготовка датасета завершена")
        logger.info(f"Форма тренировочной выборки: {X_train.shape}")
        logger.info(f"Форма тестовой выборки: {X_test.shape}")
        
        return X_train, X_test, y_train_encoded, y_test_encoded
    
    def _extract_features_from_directory(self, directory: str, description: str) -> Tuple[np.ndarray, np.ndarray]:
        """Извлечение признаков из директории"""
        features_list = []
        labels_list = []
        
        # Получение списка всех файлов
        file_paths = []
        for class_name in os.listdir(directory):
            class_path = os.path.join(directory, class_name)
            if os.path.isdir(class_path):
                for file_name in os.listdir(class_path):
                    if file_name.endswith('.obj'):
                        file_paths.append((os.path.join(class_path, file_name), class_name))
        
        # Извлечение признаков с прогресс-баром
        for file_path, class_name in tqdm(file_paths, desc=description):
            try:
                features = self.feature_extractor.extract_features(file_path)
                features_list.append(features)
                labels_list.append(class_name)
            except Exception as e:
                logger.error(f"Ошибка при обработке {file_path}: {str(e)}")
        
        return np.array(features_list), np.array(labels_list)
    
    def _save_to_cache(self, cache_path: str, X_train, X_test, y_train, y_test):
        """Сохранение данных в кэш"""
        logger.info(f"Сохранение кэша в {cache_path}")
        np.savez_compressed(
            cache_path,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test
        )
    
    def _load_from_cache(self, cache_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Загрузка данных из кэша"""
        data = np.load(cache_path)
        return data['X_train'], data['X_test'], data['y_train'], data['y_test']
    
    def get_class_distribution(self) -> pd.DataFrame:
        """Получение распределения классов"""
        if not self.dataset_stats:
            self.analyze_dataset()
        
        data = []
        for class_name in self.dataset_stats['classes']:
            train_count = self.dataset_stats['train'].get(class_name, 0)
            test_count = self.dataset_stats['test'].get(class_name, 0)
            total_count = train_count + test_count
            
            data.append({
                'Класс (EN)': class_name,
                'Класс (RU)': CLASS_NAMES_RU.get(class_name, class_name),
                'Тренировка': train_count,
                'Тест': test_count,
                'Всего': total_count,
                'Процент': f"{(total_count / self.dataset_stats['total']['total_samples'] * 100):.2f}%"
            })
        
        df = pd.DataFrame(data)
        return df


def main():
    """Тестирование препарера данных"""
    preparer = DatasetPreparer()
    
    # Анализ датасета
    stats = preparer.analyze_dataset()
    print("\n=== Статистика датасета ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    
    # Распределение классов
    df = preparer.get_class_distribution()
    print("\n=== Распределение классов ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

