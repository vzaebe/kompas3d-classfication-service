# Архитектура системы CLASS OIL CAD

## 1. Обзор системы

**CLASS OIL CAD** — это модульное приложение на Python, построенное по микросервисной (в рамках монолита) архитектуре. Система разделена на четкие слои: представление (UI), бизнес-логика (Services) и данные (Data/Models).

## 2. Технологический стек

*   **Язык:** Python 3.8+
*   **UI:** Streamlit
*   **ML Core:** Scikit-learn, TensorFlow (Keras)
*   **3D Processing:** Trimesh, NumPy-STL
*   **Data:** Pandas, NumPy
*   **Orchestration:** Prefect (экспериментально)
*   **Config:** Hydra / OmegaConf (частично), Config.py

## 3. Структура проекта

```
KurSyst/
├── app.py                  # Точка входа (Frontend слой)
├── services/               # Слой бизнес-логики
│   ├── loader/             # Загрузка и конвертация (STL <-> OBJ)
│   ├── training/           # Подготовка данных и обучение моделей
│   ├── inference/          # Логика предсказания
│   └── reporting/          # Логирование и статистика
├── shared/                 # Общие модули
│   ├── feature_extractor.py # Ядро системы (извлечение 58 признаков)
│   └── config.py           # Конфигурация
├── models/                 # Артефакты ML (сериализованные модели)
└── MCB_B/                  # Хранилище данных (Dataset)
```

## 4. Схемы архитектуры

### 4.1. Поток данных (Data Flow)

```mermaid
graph LR
    User[Пользователь / API] -->|Загрузка STL/OBJ| App[Streamlit App]
    App -->|Файл| Loader[Loader Service]
    Loader -->|Trimesh Object| Extractor[Feature Extractor]
    
    subgraph Core Engine
        Extractor -->|Вектор (58 признаков)| Predictor[Inference Service]
        Predictor -->|Запрос| Models[(ML Models)]
        Models -->|Класс + Уверенность| Predictor
    end
    
    Predictor -->|Результат| App
    App -->|Логирование| Stats[Statistics Service]
    Stats -->|JSON Logs| Disk[(Disk Storage)]
```

### 4.2. Диаграмма классов (Core Components)

```mermaid
classDiagram
    class App {
        +main()
        +render_ui()
    }
    
    class FeatureExtractor {
        +extract(mesh) Vector
        -get_geometric_features()
        -get_topological_features()
    }
    
    class DatasetPreparer {
        +prepare_dataset()
        +analyze_dataset()
    }
    
    class ModelTrainer {
        +train_random_forest()
        +train_gradient_boosting()
        +train_neural_network()
    }
    
    class CADModelPredictor {
        +predict(file_path)
        +load_model()
    }
    
    App --> CADModelPredictor : uses
    App --> DatasetPreparer : uses
    App --> ModelTrainer : uses
    DatasetPreparer ..> FeatureExtractor : uses
    CADModelPredictor ..> FeatureExtractor : uses
    ModelTrainer ..> FeatureExtractor : uses
```

## 5. Описание компонентов

### Frontend (app.py)
Реализован на Streamlit. Отвечает за взаимодействие с пользователем, визуализацию графиков (Plotly) и отображение 3D-моделей. Не содержит бизнес-логики, делегируя задачи сервисам.

### Feature Extractor (shared/feature_extractor.py)
**Ключевой компонент.** Преобразует "сырую" геометрию (вершины/грани) в математический вектор фиксированной длины (58 чисел). Реализует алгоритмы вычислительной геометрии (тензоры инерции, эйлеровы характеристики).

### Services
1.  **Loader:** Обрабатывает загрузку файлов. Включает `Converter` для трансформации STL в OBJ (требование датасета) и интеграцию с КОМПАС-3D (Windows-only).
2.  **Training:**
    *   `DatasetPreparer`: Сканирует папки, балансирует выборки, кэширует признаки.
    *   `ModelTrainer`: Обертка над Scikit-learn/Keras. Управляет процессом обучения, кросс-валидацией и сохранением `.pkl` / `.h5` файлов.
3.  **Inference:** `CADModelPredictor`. Загружает сохраненные модели, запускает экстрактор для нового файла и выполняет предсказание.
4.  **Reporting:** `StatisticsLogger`. Пишет JSON-логи использования для аналитики.

## 6. Пайплайн обучения

1.  **Ingestion:** Чтение `.obj` файлов из `MCB_B/train`.
2.  **Featurization:** Извлечение 58 признаков для каждого файла (параллельно или последовательно). Результат кэшируется в `models/features_cache.npz`.
3.  **Training:** Обучение выбранного алгоритма (Random Forest / Boosting) на матрице признаков.
4.  **Evaluation:** Оценка на отложенной выборке `MCB_B/test`.
5.  **Serialization:** Сохранение обученной модели в `models/`.

