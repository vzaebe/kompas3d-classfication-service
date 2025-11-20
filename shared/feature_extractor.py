# -*- coding: utf-8 -*-
"""
Модуль извлечения признаков из 3D моделей для классификации
"""

import numpy as np
import trimesh
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Класс для извлечения признаков из 3D моделей"""
    
    def __init__(self, n_samples: int = 1024):
        """
        Инициализация экстрактора признаков
        
        Args:
            n_samples: Количество точек для семплирования поверхности
        """
        self.n_samples = n_samples
        logger.info(f"Инициализирован экстрактор признаков (n_samples={n_samples})")
    
    def extract_features(self, model_path: str) -> np.ndarray:
        """
        Извлечение признаков из 3D модели
        
        Args:
            model_path: Путь к файлу модели
            
        Returns:
            Вектор признаков
        """
        try:
            mesh = trimesh.load(model_path)
            features = []
            
            # 1. Геометрические признаки
            geometric_features = self._extract_geometric_features(mesh)
            features.extend(geometric_features)
            
            # 2. Топологические признаки
            topological_features = self._extract_topological_features(mesh)
            features.extend(topological_features)
            
            # 3. Признаки формы
            shape_features = self._extract_shape_features(mesh)
            features.extend(shape_features)
            
            # 4. Признаки на основе точек поверхности
            surface_features = self._extract_surface_features(mesh)
            features.extend(surface_features)
            
            return np.array(features, dtype=np.float32)
            
        except Exception as e:
            logger.error(f"Ошибка при извлечении признаков из {model_path}: {str(e)}")
            # Возвращаем нулевой вектор в случае ошибки
            return np.zeros(128, dtype=np.float32)
    
    def _extract_geometric_features(self, mesh: trimesh.Trimesh) -> List[float]:
        """Извлечение геометрических признаков"""
        features = []
        
        # Площадь поверхности
        features.append(float(mesh.area))
        
        # Объем (если модель замкнутая)
        if mesh.is_watertight:
            features.append(float(mesh.volume))
        else:
            features.append(0.0)
        
        # Габаритные размеры
        bounds = mesh.bounds
        dimensions = bounds[1] - bounds[0]
        features.extend(dimensions.tolist())
        
        # Центр масс
        if mesh.is_watertight:
            features.extend(mesh.center_mass.tolist())
        else:
            features.extend([0.0, 0.0, 0.0])
        
        # Радиус описанной сферы
        center = mesh.bounds.mean(axis=0)
        max_dist = np.max(np.linalg.norm(mesh.vertices - center, axis=1))
        features.append(float(max_dist))
        
        # Коэффициенты формы
        features.append(float(dimensions[0] / (dimensions[1] + 1e-6)))  # X/Y
        features.append(float(dimensions[1] / (dimensions[2] + 1e-6)))  # Y/Z
        features.append(float(dimensions[0] / (dimensions[2] + 1e-6)))  # X/Z
        
        # Сферичность
        if mesh.is_watertight and mesh.volume > 0:
            sphericity = (np.pi ** (1/3) * (6 * mesh.volume) ** (2/3)) / mesh.area
            features.append(float(sphericity))
        else:
            features.append(0.0)
        
        return features
    
    def _extract_topological_features(self, mesh: trimesh.Trimesh) -> List[float]:
        """Извлечение топологических признаков"""
        features = []
        
        # Количество вершин
        features.append(float(len(mesh.vertices)))
        
        # Количество граней
        features.append(float(len(mesh.faces)))
        
        # Количество рёбер
        features.append(float(len(mesh.edges)))
        
        # Эйлерова характеристика
        euler = len(mesh.vertices) - len(mesh.edges) + len(mesh.faces)
        features.append(float(euler))
        
        # Замкнутость модели
        features.append(1.0 if mesh.is_watertight else 0.0)
        
        # Количество связных компонентов
        components = mesh.split(only_watertight=False)
        features.append(float(len(components)))
        
        return features
    
    def _extract_shape_features(self, mesh: trimesh.Trimesh) -> List[float]:
        """Извлечение признаков формы"""
        features = []
        
        # Моменты инерции
        if mesh.is_watertight:
            inertia = mesh.moment_inertia
            # Главные моменты инерции
            eigenvalues = np.linalg.eigvals(inertia)
            features.extend(sorted(eigenvalues.real.tolist()))
        else:
            features.extend([0.0, 0.0, 0.0])
        
        # Статистика по нормалям граней
        normals = mesh.face_normals
        
        # Средние значения нормалей
        mean_normals = np.mean(np.abs(normals), axis=0)
        features.extend(mean_normals.tolist())
        
        # Стандартные отклонения нормалей
        std_normals = np.std(normals, axis=0)
        features.extend(std_normals.tolist())
        
        return features
    
    def _extract_surface_features(self, mesh: trimesh.Trimesh) -> List[float]:
        """Извлечение признаков поверхности"""
        features = []
        
        try:
            # Семплирование точек на поверхности
            points, face_indices = trimesh.sample.sample_surface(mesh, self.n_samples)
            
            # Статистика по координатам точек
            for axis in range(3):
                features.append(float(np.mean(points[:, axis])))
                features.append(float(np.std(points[:, axis])))
                features.append(float(np.min(points[:, axis])))
                features.append(float(np.max(points[:, axis])))
            
            # Расстояния от центра
            center = points.mean(axis=0)
            distances = np.linalg.norm(points - center, axis=1)
            features.append(float(np.mean(distances)))
            features.append(float(np.std(distances)))
            features.append(float(np.min(distances)))
            features.append(float(np.max(distances)))
            
            # Гистограмма расстояний (5 бинов)
            hist, _ = np.histogram(distances, bins=5)
            hist_normalized = hist / (np.sum(hist) + 1e-6)
            features.extend(hist_normalized.tolist())
            
        except Exception as e:
            logger.warning(f"Ошибка при извлечении признаков поверхности: {str(e)}")
            # Заполняем нулями если не получилось
            features.extend([0.0] * 29)
        
        return features
    
    def get_feature_dimension(self) -> int:
        """Получение размерности вектора признаков"""
        # Подсчет размерности
        # Геометрические: 14
        # Топологические: 6
        # Формы: 9
        # Поверхности: 29
        # Итого: 58 базовых признаков
        return 58


def main():
    """Тестирование экстрактора признаков"""
    extractor = FeatureExtractor()
    print(f"Размерность вектора признаков: {extractor.get_feature_dimension()}")


if __name__ == "__main__":
    main()

