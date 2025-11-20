# -*- coding: utf-8 -*-
"""
Модуль конвертации 3D моделей между различными форматами
Основная функция: STL -> OBJ
"""

import os
import trimesh
import numpy as np
from pathlib import Path
import logging
from typing import Optional

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelConverter:
    """Класс для конвертации 3D моделей между форматами"""
    
    def __init__(self, output_dir: str = "converted_models"):
        """
        Инициализация конвертера
        
        Args:
            output_dir: Директория для сохранения конвертированных моделей
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Инициализирован конвертер моделей. Выходная директория: {output_dir}")
    
    def stl_to_obj(self, stl_path: str, output_path: Optional[str] = None) -> str:
        """
        Конвертация STL файла в OBJ формат
        
        Args:
            stl_path: Путь к STL файлу
            output_path: Путь для сохранения OBJ файла (опционально)
            
        Returns:
            Путь к сохраненному OBJ файлу
        """
        try:
            # Загрузка STL модели
            logger.info(f"Загрузка STL модели: {stl_path}")
            mesh = trimesh.load(stl_path)
            
            # Определение выходного пути
            if output_path is None:
                filename = Path(stl_path).stem
                output_path = os.path.join(self.output_dir, f"{filename}.obj")
            
            # Экспорт в OBJ формат
            mesh.export(output_path, file_type='obj')
            logger.info(f"Модель успешно конвертирована: {output_path}")
            
            return output_path
            
        except Exception as e:
            logger.error(f"Ошибка при конвертации {stl_path}: {str(e)}")
            raise
    
    def convert_to_obj(self, input_path: str, output_path: Optional[str] = None) -> str:
        """
        Универсальная конвертация в OBJ формат
        
        Args:
            input_path: Путь к входному файлу
            output_path: Путь для сохранения OBJ файла (опционально)
            
        Returns:
            Путь к сохраненному OBJ файлу
        """
        file_ext = Path(input_path).suffix.lower()
        
        try:
            # Загрузка модели с помощью trimesh (поддерживает множество форматов)
            logger.info(f"Загрузка модели: {input_path} (формат: {file_ext})")
            mesh = trimesh.load(input_path)
            
            # Определение выходного пути
            if output_path is None:
                filename = Path(input_path).stem
                output_path = os.path.join(self.output_dir, f"{filename}.obj")
            
            # Экспорт в OBJ формат
            mesh.export(output_path, file_type='obj')
            logger.info(f"Модель успешно конвертирована: {output_path}")
            
            return output_path
            
        except Exception as e:
            logger.error(f"Ошибка при конвертации {input_path}: {str(e)}")
            raise
    
    def get_model_info(self, model_path: str) -> dict:
        """
        Получение информации о 3D модели
        
        Args:
            model_path: Путь к файлу модели
            
        Returns:
            Словарь с информацией о модели
        """
        try:
            mesh = trimesh.load(model_path)
            
            info = {
                'vertices_count': len(mesh.vertices),
                'faces_count': len(mesh.faces),
                'is_watertight': mesh.is_watertight,
                'volume': float(mesh.volume) if mesh.is_watertight else None,
                'surface_area': float(mesh.area),
                'bounds': mesh.bounds.tolist(),
                'center_mass': mesh.center_mass.tolist() if mesh.is_watertight else None
            }
            
            return info
            
        except Exception as e:
            logger.error(f"Ошибка при получении информации о модели {model_path}: {str(e)}")
            return {}


def main():
    """Тестирование конвертера"""
    converter = ModelConverter()
    
    # Пример использования
    print("Конвертер моделей готов к работе!")
    print("Поддерживаемые форматы: STL, PLY, OFF и другие")


if __name__ == "__main__":
    main()

