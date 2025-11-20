# -*- coding: utf-8 -*-
"""
Конфигурационный файл для системы классификации CAD моделей
"""

import os

# Пути к данным
DATA_DIR = "MCB_B"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

# Пути для сохранения моделей и логов
MODELS_DIR = "models"
LOGS_DIR = "logs"
STATISTICS_DIR = "statistics"
CONVERTED_DIR = "converted_models"

# Создание директорий если они не существуют
for directory in [MODELS_DIR, LOGS_DIR, STATISTICS_DIR, CONVERTED_DIR]:
    os.makedirs(directory, exist_ok=True)

# Классы CAD моделей (на русском)
CLASS_NAMES_RU = {
    'bearing': 'Подшипник',
    'bushing': 'Втулка',
    'castors_and_wheels': 'Ролики и колеса',
    'clamp': 'Зажим',
    'disc': 'Диск',
    'fitting': 'Фитинг',
    'flange': 'Фланец',
    'fork_joint': 'Вилочное соединение',
    'gear': 'Шестерня',
    'handles': 'Ручка',
    'hinge': 'Петля',
    'hook': 'Крюк',
    'motor': 'Мотор',
    'nut': 'Гайка',
    'pin': 'Штифт',
    'plate': 'Пластина',
    'pulley': 'Шкив',
    'ring': 'Кольцо',
    'rivet': 'Заклепка',
    'rotor': 'Ротор',
    'screws_and_bolts': 'Винты и болты',
    'spring': 'Пружина',
    'stud': 'Шпилька',
    'switch': 'Переключатель',
    'washer': 'Шайба'
}

# Параметры обучения модели
MODEL_CONFIG = {
    'input_features': 128,  # Количество признаков для извлечения из модели
    'epochs': 50,
    'batch_size': 32,
    'learning_rate': 0.001,
    'validation_split': 0.2,
    'random_state': 42
}

# Параметры извлечения признаков из 3D моделей
FEATURE_EXTRACTION_CONFIG = {
    'n_samples': 1024,  # Количество точек для семплирования
    'use_normals': True,
    'use_curvature': True,
    'use_shape_descriptor': True
}

# Поддерживаемые форматы
SUPPORTED_FORMATS = ['.obj', '.stl', '.ply', '.off']

