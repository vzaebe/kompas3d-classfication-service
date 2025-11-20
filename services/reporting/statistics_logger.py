# -*- coding: utf-8 -*-
"""
Модуль логирования и сбора статистики работы системы
"""

import os
import json
import pandas as pd
from datetime import datetime
from typing import Dict, Optional
import logging

from shared.config import STATISTICS_DIR, LOGS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StatisticsLogger:
    """Класс для логирования статистики работы системы"""
    
    def __init__(self):
        """Инициализация логгера статистики"""
        self.predictions_log_file = os.path.join(STATISTICS_DIR, "predictions_log.json")
        self.session_log_file = os.path.join(STATISTICS_DIR, "sessions_log.json")
        
        # Создание файлов если не существуют
        for log_file in [self.predictions_log_file, self.session_log_file]:
            if not os.path.exists(log_file):
                with open(log_file, 'w', encoding='utf-8') as f:
                    json.dump([], f)
        
        logger.info("Инициализирован логгер статистики")
    
    def log_prediction(self, 
                      model_path: str, 
                      predicted_class: str, 
                      predicted_class_ru: str,
                      confidence: float,
                      model_name: str,
                      processing_time: float,
                      model_info: Optional[Dict] = None):
        """
        Логирование предсказания
        
        Args:
            model_path: Путь к модели
            predicted_class: Предсказанный класс (англ.)
            predicted_class_ru: Предсказанный класс (рус.)
            confidence: Уверенность модели
            model_name: Название используемой модели
            processing_time: Время обработки
            model_info: Дополнительная информация о модели
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'model_path': model_path,
            'model_filename': os.path.basename(model_path),
            'predicted_class': predicted_class,
            'predicted_class_ru': predicted_class_ru,
            'confidence': float(confidence),
            'model_name': model_name,
            'processing_time': float(processing_time),
            'model_info': model_info or {}
        }
        
        # Загрузка существующих логов
        try:
            with open(self.predictions_log_file, 'r', encoding='utf-8') as f:
                logs = json.load(f)
        except:
            logs = []
        
        # Добавление нового лога
        logs.append(log_entry)
        
        # Сохранение
        with open(self.predictions_log_file, 'w', encoding='utf-8') as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Логирование предсказания: {predicted_class_ru} (уверенность: {confidence:.2%})")
    
    def log_session(self, 
                   session_type: str,
                   duration: float,
                   details: Dict):
        """
        Логирование сессии работы
        
        Args:
            session_type: Тип сессии (training, prediction, etc.)
            duration: Длительность сессии
            details: Детали сессии
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'session_type': session_type,
            'duration': float(duration),
            'details': details
        }
        
        # Загрузка существующих логов
        try:
            with open(self.session_log_file, 'r', encoding='utf-8') as f:
                logs = json.load(f)
        except:
            logs = []
        
        # Добавление нового лога
        logs.append(log_entry)
        
        # Сохранение
        with open(self.session_log_file, 'w', encoding='utf-8') as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Логирование сессии: {session_type} (длительность: {duration:.2f} сек)")
    
    def get_predictions_statistics(self) -> Dict:
        """Получение статистики по предсказаниям"""
        try:
            with open(self.predictions_log_file, 'r', encoding='utf-8') as f:
                logs = json.load(f)
        except:
            return {}
        
        if not logs:
            return {}
        
        df = pd.DataFrame(logs)
        
        stats = {
            'total_predictions': len(logs),
            'unique_models': df['model_filename'].nunique(),
            'avg_confidence': float(df['confidence'].mean()),
            'avg_processing_time': float(df['processing_time'].mean()),
            'predictions_by_class': df['predicted_class_ru'].value_counts().to_dict(),
            'predictions_by_model': df['model_name'].value_counts().to_dict(),
            'recent_predictions': logs[-10:]  # Последние 10 предсказаний
        }
        
        return stats
    
    def get_sessions_statistics(self) -> Dict:
        """Получение статистики по сессиям"""
        try:
            with open(self.session_log_file, 'r', encoding='utf-8') as f:
                logs = json.load(f)
        except:
            return {}
        
        if not logs:
            return {}
        
        df = pd.DataFrame(logs)
        
        stats = {
            'total_sessions': len(logs),
            'total_duration': float(df['duration'].sum()),
            'avg_session_duration': float(df['duration'].mean()),
            'sessions_by_type': df['session_type'].value_counts().to_dict(),
            'recent_sessions': logs[-10:]  # Последние 10 сессий
        }
        
        return stats
    
    def generate_statistics_report(self) -> str:
        """Генерация отчета по статистике"""
        pred_stats = self.get_predictions_statistics()
        session_stats = self.get_sessions_statistics()
        
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("СТАТИСТИКА РАБОТЫ СИСТЕМЫ КЛАССИФИКАЦИИ CAD МОДЕЛЕЙ")
        report_lines.append("=" * 80)
        report_lines.append(f"\nДата и время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Статистика предсказаний
        if pred_stats:
            report_lines.append("\n--- СТАТИСТИКА ПРЕДСКАЗАНИЙ ---\n")
            report_lines.append(f"Всего предсказаний: {pred_stats['total_predictions']}")
            report_lines.append(f"Уникальных моделей обработано: {pred_stats['unique_models']}")
            report_lines.append(f"Средняя уверенность: {pred_stats['avg_confidence']:.2%}")
            report_lines.append(f"Среднее время обработки: {pred_stats['avg_processing_time']:.4f} сек")
            
            report_lines.append("\nПредсказания по классам:")
            for class_name, count in pred_stats['predictions_by_class'].items():
                report_lines.append(f"  {class_name}: {count}")
            
            report_lines.append("\nИспользование моделей:")
            for model_name, count in pred_stats['predictions_by_model'].items():
                report_lines.append(f"  {model_name}: {count}")
        
        # Статистика сессий
        if session_stats:
            report_lines.append("\n\n--- СТАТИСТИКА СЕССИЙ ---\n")
            report_lines.append(f"Всего сессий: {session_stats['total_sessions']}")
            report_lines.append(f"Общая длительность: {session_stats['total_duration']:.2f} сек ({session_stats['total_duration']/60:.2f} мин)")
            report_lines.append(f"Средняя длительность сессии: {session_stats['avg_session_duration']:.2f} сек")
            
            report_lines.append("\nСессии по типам:")
            for session_type, count in session_stats['sessions_by_type'].items():
                report_lines.append(f"  {session_type}: {count}")
        
        report_text = "\n".join(report_lines)
        
        # Сохранение отчета
        report_path = os.path.join(LOGS_DIR, f"statistics_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        return report_text
    
    def clear_logs(self):
        """Очистка логов"""
        for log_file in [self.predictions_log_file, self.session_log_file]:
            with open(log_file, 'w', encoding='utf-8') as f:
                json.dump([], f)
        logger.info("Логи очищены")


def main():
    """Тестирование логгера статистики"""
    stats_logger = StatisticsLogger()
    report = stats_logger.generate_statistics_report()
    print(report)


if __name__ == "__main__":
    main()

