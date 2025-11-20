# -*- coding: utf-8 -*-
"""
Модуль для предсказания классов CAD моделей
"""

import os
import time
import numpy as np
import json
import joblib
import logging
from typing import Tuple, Dict, Optional

from tensorflow import keras

from shared.feature_extractor import FeatureExtractor
from services.loader.converter import ModelConverter
from services.reporting.statistics_logger import StatisticsLogger
from shared.config import MODELS_DIR, CLASS_NAMES_RU

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CADModelPredictor:
    """Класс для предсказания классов CAD моделей"""
    
    def __init__(self, model_type: str = 'neural_network'):
        """
        Инициализация предиктора
        
        Args:
            model_type: Тип модели ('neural_network', 'random_forest', 'gradient_boosting')
        """
        self.model_type = model_type
        self.model = None
        self.label_encoder = None
        self.classes_info = None
        self.feature_extractor = FeatureExtractor()
        self.converter = ModelConverter()
        self.stats_logger = StatisticsLogger()
        
        self._load_model()
        self._load_label_encoder()
        self._load_classes_info()
        
        logger.info(f"Инициализирован предиктор с моделью: {model_type}")
    
    def _load_model(self):
        """Загрузка модели"""
        model_paths = {
            'neural_network': os.path.join(MODELS_DIR, 'neural_network_model.h5'),
            'random_forest': os.path.join(MODELS_DIR, 'random_forest_model.pkl'),
            'gradient_boosting': os.path.join(MODELS_DIR, 'gradient_boosting_model.pkl')
        }
        
        model_path = model_paths.get(self.model_type)
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(f"Модель не найдена: {model_path}")
        
        if self.model_type == 'neural_network':
            self.model = keras.models.load_model(model_path)
        else:
            self.model = joblib.load(model_path)
        
        logger.info(f"Модель загружена: {model_path}")
    
    def _load_label_encoder(self):
        """Загрузка label encoder"""
        encoder_path = os.path.join(MODELS_DIR, 'label_encoder.pkl')
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"Label encoder не найден: {encoder_path}")
        
        self.label_encoder = joblib.load(encoder_path)
        logger.info("Label encoder загружен")
    
    def _load_classes_info(self):
        """Загрузка информации о классах"""
        classes_path = os.path.join(MODELS_DIR, 'classes.json')
        if os.path.exists(classes_path):
            with open(classes_path, 'r', encoding='utf-8') as f:
                self.classes_info = json.load(f)
        else:
            # Создаем базовую информацию о классах
            self.classes_info = {
                'classes': self.label_encoder.classes_.tolist(),
                'classes_ru': {cls: CLASS_NAMES_RU.get(cls, cls) for cls in self.label_encoder.classes_}
            }
    
    def predict(self, 
                model_path: str, 
                log_prediction: bool = True) -> Tuple[str, str, float, Dict]:
        """
        Предсказание класса модели
        
        Args:
            model_path: Путь к файлу модели
            log_prediction: Логировать ли предсказание
            
        Returns:
            (класс_англ, класс_рус, уверенность, доп_информация)
        """
        start_time = time.time()
        
        try:
            # Конвертация если необходимо
            if not model_path.endswith('.obj'):
                logger.info(f"Конвертация модели в OBJ формат...")
                model_path = self.converter.convert_to_obj(model_path)
            
            # Извлечение признаков
            logger.info(f"Извлечение признаков из модели...")
            features = self.feature_extractor.extract_features(model_path)
            features = features.reshape(1, -1)
            
            # Предсказание
            if self.model_type == 'neural_network':
                predictions = self.model.predict(features, verbose=0)
                predicted_idx = np.argmax(predictions[0])
                confidence = float(predictions[0][predicted_idx])
                
                # Топ-3 предсказания
                top_3_indices = np.argsort(predictions[0])[-3:][::-1]
                top_3_predictions = [
                    {
                        'class': self.label_encoder.classes_[idx],
                        'class_ru': self.classes_info['classes_ru'].get(
                            self.label_encoder.classes_[idx], 
                            self.label_encoder.classes_[idx]
                        ),
                        'confidence': float(predictions[0][idx])
                    }
                    for idx in top_3_indices
                ]
            else:
                predicted_idx = self.model.predict(features)[0]
                confidence = float(np.max(self.model.predict_proba(features)[0]))
                
                # Топ-3 предсказания
                probabilities = self.model.predict_proba(features)[0]
                top_3_indices = np.argsort(probabilities)[-3:][::-1]
                top_3_predictions = [
                    {
                        'class': self.label_encoder.classes_[idx],
                        'class_ru': self.classes_info['classes_ru'].get(
                            self.label_encoder.classes_[idx], 
                            self.label_encoder.classes_[idx]
                        ),
                        'confidence': float(probabilities[idx])
                    }
                    for idx in top_3_indices
                ]
            
            predicted_class = self.label_encoder.classes_[predicted_idx]
            predicted_class_ru = self.classes_info['classes_ru'].get(predicted_class, predicted_class)
            
            processing_time = time.time() - start_time
            
            # Информация о модели
            model_info = self.converter.get_model_info(model_path)
            
            additional_info = {
                'top_3_predictions': top_3_predictions,
                'model_info': model_info,
                'processing_time': processing_time
            }
            
            # Логирование
            if log_prediction:
                self.stats_logger.log_prediction(
                    model_path=model_path,
                    predicted_class=predicted_class,
                    predicted_class_ru=predicted_class_ru,
                    confidence=confidence,
                    model_name=self.model_type,
                    processing_time=processing_time,
                    model_info=model_info
                )
            
            logger.info(f"Предсказание: {predicted_class_ru} (уверенность: {confidence:.2%})")
            
            return predicted_class, predicted_class_ru, confidence, additional_info
            
        except Exception as e:
            logger.error(f"Ошибка при предсказании: {str(e)}")
            raise
    
    def batch_predict(self, model_paths: list) -> list:
        """
        Предсказание для нескольких моделей
        
        Args:
            model_paths: Список путей к моделям
            
        Returns:
            Список результатов предсказаний
        """
        results = []
        for model_path in model_paths:
            try:
                result = self.predict(model_path)
                results.append({
                    'model_path': model_path,
                    'success': True,
                    'prediction': result
                })
            except Exception as e:
                results.append({
                    'model_path': model_path,
                    'success': False,
                    'error': str(e)
                })
        
        return results


def main():
    """Тестирование предиктора"""
    predictor = CADModelPredictor(model_type='neural_network')
    print("Предиктор готов к работе!")


if __name__ == "__main__":
    main()

