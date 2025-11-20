# -*- coding: utf-8 -*-
"""
Пользовательский интерфейс системы классификации CAD моделей
"""

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import trimesh

from services.inference.predictor import CADModelPredictor
from services.reporting.statistics_logger import StatisticsLogger
from services.training.data_preparation import DatasetPreparer
from services.loader.converter import ModelConverter
try:
    from services.loader.loader_service import (
        KompasExporter,
        KompasAutomationError,
        rename_active_document_via_api,
    )
    KOMPAS_AUTOMATION_AVAILABLE = True
except Exception:
    KompasExporter = None
    rename_active_document_via_api = None

    class KompasAutomationError(Exception):
        """Заглушка для ошибок КОМПАС-автоматизации, если модуль недоступен."""

    KOMPAS_AUTOMATION_AVAILABLE = False
from shared.config import MODELS_DIR, CLASS_NAMES_RU, SUPPORTED_FORMATS

# Настройка страницы
st.set_page_config(
    page_title="CLASS OIL CAD: Интеллектуальная система для нефтегазовой отрасли",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Премиум стили в стиле нефтегазовой индустрии
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;600;700;900&family=Playfair+Display:wght@700;900&display=swap');
    
    /* === ОСНОВНЫЕ ПЕРЕМЕННЫЕ === */
    :root {
        --primary-dark: #0A1628;
        --secondary-dark: #1A2332;
        --accent-gold: #D4AF37;
        --accent-amber: #FFA500;
        --energy-blue: #00A8E1;
        --deep-blue: #004B87;
        --success-green: #00B894;
        --text-light: #ECEFF1;
        --card-bg: rgba(26, 35, 50, 0.85);
        --glass-bg: rgba(255, 255, 255, 0.05);
    }
    
    /* === АНИМАЦИЯ ФОНА === */
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-20px); }
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.8; transform: scale(1.05); }
    }
    
    @keyframes shimmer {
        0% { background-position: -1000px 0; }
        100% { background-position: 1000px 0; }
    }
    
    @keyframes slideInFromLeft {
        0% { transform: translateX(-100%); opacity: 0; }
        100% { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes slideInFromRight {
        0% { transform: translateX(100%); opacity: 0; }
        100% { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(20px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes glow {
        0%, 100% { box-shadow: 0 0 20px rgba(212, 175, 55, 0.3), 0 0 40px rgba(212, 175, 55, 0.1); }
        50% { box-shadow: 0 0 40px rgba(212, 175, 55, 0.5), 0 0 80px rgba(212, 175, 55, 0.2); }
    }
    
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    /* === ОСНОВНОЙ ФОН С ЧАСТИЦАМИ === */
    .stApp {
        background: linear-gradient(135deg, #0A1628 0%, #1A2332 25%, #0D2137 50%, #1A2332 75%, #0A1628 100%);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
        position: relative;
    }
    
    /* === ОБЕСПЕЧЕНИЕ ВИДИМОСТИ КОНТЕНТА === */
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > section,
    [data-testid="stAppViewContainer"] > section > div,
    .main .block-container,
    .main,
    #root {
        position: relative !important;
        z-index: 10 !important;
        background: transparent !important;
    }
    
    /* === ОСНОВНОЙ КОНТЕНТ ДОЛЖЕН БЫТЬ ВИДЕН === */
    .main .block-container {
        background: transparent !important;
        color: #ECEFF1 !important;
        max-width: 1200px;
        margin: 0 auto;
        padding: 0 2rem;
    }
    
    /* === УБЕДИТЕСЬ ЧТО ВСЕ ТЕКСТЫ ВИДНЫ === */
    body {
        color: #ECEFF1 !important;
        background: #0A1628 !important;
    }
    
    /* === ПЕРЕОПРЕДЕЛЕНИЕ СТИЛЕЙ STREAMLIT === */
    .stApp > header {
        background: rgba(26, 35, 50, 0.95) !important;
    }
    
    /* === ВИДИМОСТЬ ВСЕХ DIV ЭЛЕМЕНТОВ === */
    div[data-testid] {
        color: #ECEFF1 !important;
    }
    
    /* === УБЕДИТЕСЬ ЧТО КОНТЕНТ НЕ СКРЫТ === */
    section[data-testid="stSidebar"] {
        z-index: 100 !important;
    }
    
    /* Частицы на фоне */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background-image: 
            radial-gradient(2px 2px at 20% 30%, rgba(212, 175, 55, 0.15), transparent),
            radial-gradient(2px 2px at 60% 70%, rgba(0, 168, 225, 0.15), transparent),
            radial-gradient(1px 1px at 50% 50%, rgba(212, 175, 55, 0.1), transparent),
            radial-gradient(1px 1px at 80% 10%, rgba(0, 168, 225, 0.1), transparent),
            radial-gradient(2px 2px at 90% 60%, rgba(255, 165, 0, 0.1), transparent),
            radial-gradient(1px 1px at 30% 80%, rgba(212, 175, 55, 0.1), transparent);
        background-size: 200% 200%, 200% 200%, 300% 300%, 250% 250%, 200% 200%, 300% 300%;
        background-position: 0% 0%, 100% 100%, 50% 50%, 0% 100%, 100% 0%, 50% 50%;
        animation: particleFloat 20s ease-in-out infinite;
        pointer-events: none;
        z-index: 1;
    }
    
    @keyframes particleFloat {
        0%, 100% {
            background-position: 0% 0%, 100% 100%, 50% 50%, 0% 100%, 100% 0%, 50% 50%;
        }
        25% {
            background-position: 100% 100%, 0% 0%, 75% 25%, 50% 50%, 50% 100%, 25% 75%;
        }
        50% {
            background-position: 50% 50%, 50% 50%, 100% 0%, 100% 0%, 0% 100%, 100% 100%;
        }
        75% {
            background-position: 25% 75%, 75% 25%, 25% 75%, 75% 25%, 25% 75%, 75% 25%;
        }
    }
    
    /* === ГЛАВНЫЙ ЗАГОЛОВОК === */
    .main-header {
        font-family: 'Playfair Display', serif;
        font-size: 4rem;
        font-weight: 900;
        background: linear-gradient(135deg, #D4AF37 0%, #FFD700 50%, #FFA500 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 0 0 30px rgba(212, 175, 55, 0.5);
        animation: fadeIn 1.5s ease-out, pulse 3s ease-in-out infinite;
        letter-spacing: 2px;
        position: relative;
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: -20px;
        left: 50%;
        transform: translateX(-50%);
        width: 200px;
        height: 4px;
        background: linear-gradient(90deg, transparent, #D4AF37, transparent);
        animation: shimmer 2s infinite;
    }
    
    /* === ПОДЗАГОЛОВКИ === */
    .sub-header {
        font-family: 'Montserrat', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #D4AF37;
        margin-top: 2rem;
        margin-bottom: 1.5rem;
        padding-left: 36px;
        border-left: 4px solid #D4AF37;
        animation: slideInFromLeft 0.8s ease-out;
        text-transform: uppercase;
        letter-spacing: 3px;
    }
    .sub-header::before {
        content: '';
        position: absolute;
        width: 20px;
        height: 20px;
        margin-left: -32px;
        margin-top: 2px;
        background-color: currentColor;
        -webkit-mask: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><path d="M10 0 L20 10 L10 20 L0 10 Z"/></svg>') no-repeat center / contain;
        mask: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><path d="M10 0 L20 10 L10 20 L0 10 Z"/></svg>') no-repeat center / contain;
        opacity: 0.95;
    }
    
    /* === КАРТОЧКИ МЕТРИК === */
    .metric-card {
        background: linear-gradient(135deg, rgba(26, 35, 50, 0.9) 0%, rgba(13, 33, 55, 0.9) 100%);
        padding: 2rem;
        border-radius: 20px;
        margin: 1rem 0;
        border: 1px solid rgba(212, 175, 55, 0.3);
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4), 0 0 20px rgba(212, 175, 55, 0.1);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
        animation: fadeIn 0.6s ease-out;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(212, 175, 55, 0.1), transparent);
        transition: left 0.6s;
    }
    
    .metric-card:hover::before {
        left: 100%;
    }
    
    .metric-card:hover {
        transform: translateY(-10px) scale(1.02);
        box-shadow: 0 16px 48px rgba(0, 0, 0, 0.6), 0 0 40px rgba(212, 175, 55, 0.3);
        border-color: rgba(212, 175, 55, 0.6);
    }
    
    /* === УСПЕШНЫЙ БЛОК === */
    .success-box {
        background: linear-gradient(135deg, rgba(0, 184, 148, 0.2) 0%, rgba(0, 184, 148, 0.1) 100%);
        border: 2px solid #00B894;
        padding: 1.5rem;
        border-radius: 15px;
        color: #ECEFF1;
        box-shadow: 0 8px 32px rgba(0, 184, 148, 0.3), inset 0 0 20px rgba(0, 184, 148, 0.1);
        backdrop-filter: blur(10px);
        animation: glow 2s ease-in-out infinite, fadeIn 0.8s ease-out;
        font-family: 'Montserrat', sans-serif;
        font-weight: 600;
    }
    
    /* === ИНФОРМАЦИОННЫЙ БЛОК === */
    .info-box {
        background: linear-gradient(135deg, rgba(0, 168, 225, 0.2) 0%, rgba(0, 75, 135, 0.2) 100%);
        border: 2px solid #00A8E1;
        padding: 1.5rem;
        border-radius: 15px;
        color: #ECEFF1;
        box-shadow: 0 8px 32px rgba(0, 168, 225, 0.3), inset 0 0 20px rgba(0, 168, 225, 0.1);
        backdrop-filter: blur(10px);
        animation: fadeIn 0.8s ease-out;
        font-family: 'Montserrat', sans-serif;
        font-weight: 600;
    }
    
    /* === БОКОВАЯ ПАНЕЛЬ === */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0A1628 0%, #1A2332 100%);
        border-right: 2px solid rgba(212, 175, 55, 0.3);
        box-shadow: 4px 0 24px rgba(0, 0, 0, 0.5);
    }
    
    section[data-testid="stSidebar"] .stRadio > label {
        font-family: 'Montserrat', sans-serif;
        font-size: 1.1rem;
        color: #D4AF37;
        font-weight: 600;
        letter-spacing: 1px;
    }
    
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #ECEFF1;
        font-family: 'Montserrat', sans-serif;
    }
    
    /* === КНОПКИ === */
    .stButton > button {
        background: linear-gradient(135deg, #D4AF37 0%, #FFA500 100%);
        color: #0A1628;
        font-family: 'Montserrat', sans-serif;
        font-weight: 700;
        font-size: 1.1rem;
        padding: 0.8rem 2rem;
        border-radius: 50px;
        border: none;
        box-shadow: 0 8px 24px rgba(212, 175, 55, 0.4);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.05);
        box-shadow: 0 12px 36px rgba(212, 175, 55, 0.6);
        background: linear-gradient(135deg, #FFD700 0%, #D4AF37 100%);
    }
    
    .stButton > button:active {
        transform: translateY(-1px) scale(1.02);
    }
    
    /* === ТЕКСТОВЫЕ ЭЛЕМЕНТЫ === */
    .stMarkdown, p, li, span, div {
        color: #ECEFF1 !important;
        font-family: 'Montserrat', sans-serif;
        line-height: 1.8;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #D4AF37 !important;
        font-family: 'Montserrat', sans-serif;
        font-weight: 700;
    }
    
    /* === ОСНОВНОЙ КОНТЕЙНЕР === */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* === ВИДИМОСТЬ ВСЕХ ЭЛЕМЕНТОВ STREAMLIT === */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span {
        color: #ECEFF1 !important;
    }
    
    /* === БЕЛЫЙ ФОН ДЛЯ КОНТЕНТА === */
    .element-container,
    .stDataFrame,
    .stSelectbox,
    .stTextInput,
    .stTextArea {
        background: rgba(26, 35, 50, 0.6) !important;
        border-radius: 10px;
        padding: 0.5rem;
    }
    
    /* === МЕТРИКИ === */
    [data-testid="stMetricValue"] {
        font-family: 'Montserrat', sans-serif;
        font-size: 2.5rem;
        font-weight: 900;
        background: linear-gradient(135deg, #D4AF37 0%, #FFD700 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    [data-testid="stMetricLabel"] {
        color: #ECEFF1;
        font-family: 'Montserrat', sans-serif;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* === ТАБЛИЦЫ === */
    .stDataFrame {
        background: rgba(26, 35, 50, 0.8);
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        animation: fadeIn 0.8s ease-out;
    }
    
    /* === ЗАГРУЗЧИК ФАЙЛОВ === */
    [data-testid="stFileUploader"] {
        background: linear-gradient(135deg, rgba(26, 35, 50, 0.9) 0%, rgba(13, 33, 55, 0.9) 100%);
        border: 2px dashed rgba(212, 175, 55, 0.5);
        border-radius: 20px;
        padding: 2rem;
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #D4AF37;
        box-shadow: 0 0 30px rgba(212, 175, 55, 0.3);
    }
    
    /* === СЕЛЕКТЫ === */
    .stSelectbox > div > div {
        background: rgba(26, 35, 50, 0.9);
        border: 1px solid rgba(212, 175, 55, 0.3);
        border-radius: 10px;
        color: #ECEFF1;
    }
    
    /* === ЧЕКБОКСЫ === */
    .stCheckbox {
        color: #ECEFF1;
        font-family: 'Montserrat', sans-serif;
    }
    
    /* === ПРОГРЕСС БАР === */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #D4AF37 0%, #FFD700 50%, #FFA500 100%);
        animation: shimmer 2s infinite;
    }
    
    /* === СПИННЕР === */
    .stSpinner > div {
        border-top-color: #D4AF37;
        animation: pulse 1s ease-in-out infinite;
    }
    
    /* === ДЕКОРАТИВНЫЕ ЭЛЕМЕНТЫ === */
    .luxury-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #D4AF37, transparent);
        margin: 2rem 0;
        animation: shimmer 3s infinite;
    }
    
    /* === ГРАФИКИ PLOTLY === */
    .js-plotly-plot {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        animation: fadeIn 1s ease-out;
    }
    
    /* === SCROLLBAR === */
    ::-webkit-scrollbar {
        width: 12px;
        height: 12px;
    }
    
    ::-webkit-scrollbar-track {
        background: #0A1628;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #D4AF37, #FFA500);
        border-radius: 6px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #FFD700, #D4AF37);
    }
    
    /* === РАДИО КНОПКИ === */
    .stRadio > div {
        background: rgba(26, 35, 50, 0.6);
        padding: 1rem;
        border-radius: 15px;
        border: 1px solid rgba(212, 175, 55, 0.2);
    }
    
    .stRadio label {
        color: #ECEFF1;
        font-family: 'Montserrat', sans-serif;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .stRadio label:hover {
        color: #D4AF37;
        transform: translateX(5px);
    }
    
    /* === ЭКСПАНДЕР === */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, rgba(26, 35, 50, 0.9) 0%, rgba(13, 33, 55, 0.9) 100%);
        border: 1px solid rgba(212, 175, 55, 0.3);
        border-radius: 15px;
        color: #D4AF37;
        font-family: 'Montserrat', sans-serif;
        font-weight: 700;
    }
    
    .streamlit-expanderContent {
        background: rgba(26, 35, 50, 0.7);
        border: 1px solid rgba(212, 175, 55, 0.2);
        border-top: none;
        border-radius: 0 0 15px 15px;
    }
</style>
""", unsafe_allow_html=True)


# Инициализация компонентов
@st.cache_resource
def initialize_components():
    """Инициализация компонентов системы"""
    stats_logger = StatisticsLogger()
    converter = ModelConverter()
    return stats_logger, converter


def format_file_size(num_bytes):
    """Перевод размера файла в читаемый формат."""
    if num_bytes is None:
        return "—"
    size = float(max(num_bytes, 0))
    units = ["Б", "КБ", "МБ", "ГБ", "ТБ"]
    for unit in units:
        if size < 1024 or unit == units[-1]:
            if unit == "Б":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024


def slugify_label(label: str) -> str:
    """Создаёт безопасное имя файла из названия класса."""
    if not label:
        return "model"
    slug = label.strip().lower()
    slug = re.sub(r"\s+", "_", slug)
    slug = re.sub(r"[^a-z0-9_\-]", "", slug)
    return slug or "model"


def rename_model_file(file_path: str, class_slug: str) -> str:
    """Переименовывает файл согласно классу, избегая конфликтов."""
    path = Path(file_path)
    target_name = f"{class_slug}{path.suffix.lower()}"
    candidate = path.with_name(target_name)
    counter = 1
    while candidate.exists():
        candidate = path.with_name(f"{class_slug}_{counter}{path.suffix.lower()}")
        counter += 1
    path.rename(candidate)
    return str(candidate)


def render_model_preview(model_path: str, title: str = "Предпросмотр модели"):
    """Визуализирует 3D модель с помощью Plotly."""
    if not os.path.exists(model_path):
        return

    try:
        mesh = trimesh.load(model_path)
        if isinstance(mesh, trimesh.Scene):
            geometries = [
                g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)
            ]
            if not geometries:
                st.info("Сцена КОМПАС не содержит полигональных объектов.")
                return
            mesh = trimesh.util.concatenate(geometries)

        if not hasattr(mesh, "vertices") or mesh.vertices.size == 0:
            st.info("Не удалось построить 3D предпросмотр: отсутствуют вершины.")
            return

        faces = mesh.faces
        if faces.size == 0:
            st.info("Не удалось построить 3D предпросмотр: отсутствуют грани.")
            return

        max_faces = 15000
        if len(faces) > max_faces:
            step = max(1, len(faces) // max_faces)
            faces = faces[::step][:max_faces]

        fig = go.Figure(
            data=[
                go.Mesh3d(
                    x=mesh.vertices[:, 0],
                    y=mesh.vertices[:, 1],
                    z=mesh.vertices[:, 2],
                    i=faces[:, 0],
                    j=faces[:, 1],
                    k=faces[:, 2],
                    color="#FFD700",
                    opacity=1.0,
                    lighting=dict(ambient=0.5, diffuse=0.8, specular=0.2),
                    flatshading=True,
                    showscale=False,
                )
            ]
        )
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=18, color="#D4AF37", family="Montserrat"),
            ),
            scene=dict(
                xaxis=dict(showticklabels=False, backgroundcolor="#0A1628"),
                yaxis=dict(showticklabels=False, backgroundcolor="#0A1628"),
                zaxis=dict(showticklabels=False, backgroundcolor="#0A1628"),
                aspectmode="data",
            ),
            margin=dict(l=0, r=0, t=50, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:
        st.info(f"Не удалось построить 3D предпросмотр: {exc}")


def check_models_exist():
    """Проверка наличия обученной модели (Gradient Boosting)"""
    model_files = [
        'gradient_boosting_model.pkl',
        'label_encoder.pkl'
    ]
    
    existing_models = []
    for model_file in model_files:
        if os.path.exists(os.path.join(MODELS_DIR, model_file)):
            existing_models.append(model_file)
    
    return len(existing_models) == len(model_files), existing_models


def main():
    """Главная функция приложения"""
    
    # Премиум заголовок с SVG иконками
    st.markdown("""
    <div style="text-align: center; margin: 3rem 0;">
        <svg width="120" height="120" viewBox="0 0 120 120" style="margin-bottom: 1rem; animation: float 3s ease-in-out infinite;">
            <defs>
                <linearGradient id="goldGradient" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" style="stop-color:#D4AF37;stop-opacity:1" />
                    <stop offset="50%" style="stop-color:#FFD700;stop-opacity:1" />
                    <stop offset="100%" style="stop-color:#FFA500;stop-opacity:1" />
                </linearGradient>
                <filter id="glow">
                    <feGaussianBlur stdDeviation="4" result="coloredBlur"/>
                    <feMerge>
                        <feMergeNode in="coloredBlur"/>
                        <feMergeNode in="SourceGraphic"/>
                    </feMerge>
                </filter>
            </defs>
            <!-- Outer hexagon (oil & gas industry symbol) -->
            <polygon points="60,10 95,30 95,70 60,90 25,70 25,30" 
                     fill="none" 
                     stroke="url(#goldGradient)" 
                     stroke-width="3" 
                     filter="url(#glow)"
                     style="animation: pulse 2s ease-in-out infinite;"/>
            <!-- Inner gear (CAD/engineering symbol) -->
            <circle cx="60" cy="50" r="20" fill="none" stroke="url(#goldGradient)" stroke-width="2.5"/>
            <circle cx="60" cy="50" r="12" fill="url(#goldGradient)" opacity="0.3"/>
            <!-- Gear teeth -->
            <g fill="url(#goldGradient)">
                <rect x="58" y="26" width="4" height="8" rx="1"/>
                <rect x="58" y="66" width="4" height="8" rx="1"/>
                <rect x="78" y="48" width="8" height="4" ry="1"/>
                <rect x="34" y="48" width="8" height="4" ry="1"/>
                <rect x="72" y="32" width="6" height="4" rx="1" transform="rotate(45 75 34)"/>
                <rect x="42" y="32" width="6" height="4" rx="1" transform="rotate(-45 45 34)"/>
                <rect x="72" y="64" width="6" height="4" rx="1" transform="rotate(-45 75 66)"/>
                <rect x="42" y="64" width="6" height="4" rx="1" transform="rotate(45 45 66)"/>
            </g>
            <!-- Energy waves -->
            <path d="M 30 50 Q 45 40, 60 50 T 90 50" 
                  fill="none" 
                  stroke="url(#goldGradient)" 
                  stroke-width="1.5" 
                  opacity="0.6"
                  style="animation: shimmer 2s ease-in-out infinite;"/>
        </svg>
        <div class="main-header">CLASS OIL CAD</div>
        <div style="font-family: 'Montserrat', sans-serif; font-size: 1.2rem; color: #00A8E1; letter-spacing: 4px; font-weight: 300; margin-top: 0.5rem; animation: fadeIn 2s ease-out;">
            ИНТЕЛЛЕКТУАЛЬНАЯ СИСТЕМА КЛАССИФИКАЦИИ CAD-МОДЕЛЕЙ ДЛЯ НЕФТЕГАЗОВОЙ ОТРАСЛИ
        </div>
        <div class="luxury-divider" style="width: 300px; margin: 2rem auto;"></div>
    </div>
    """, unsafe_allow_html=True)
    
    # Инициализация компонентов
    stats_logger, converter = initialize_components()

    # Проверка наличия моделей
    models_exist, existing_models = check_models_exist()

    # Верхняя навигация (вкладки)
    main_tab, theory_tab, train_tab, classify_tab = st.tabs(
        [
            "Главная",
            "Теория и Отчет",
            "Обучение и Анализ",
            "Классификация",
        ]
    )

    with main_tab:
        # Обзор системы (статус)
        show_home_page(models_exist)
        
        st.markdown("<div class='luxury-divider'></div>", unsafe_allow_html=True)
        
        # Применение в нефтегазовой отрасли (перенесено из вкладки Система)
        show_oil_gas_page()

        st.markdown("<div class='luxury-divider'></div>", unsafe_allow_html=True)
        
        # Статистика системы (была на главной)
        show_statistics_page(stats_logger)

    with theory_tab:
        # Единый раздел Теории и Отчетов
        show_theory_page()

    with train_tab:
        # Аналитика + Обучение (единая методология)
        show_training_and_analysis_page()

    with classify_tab:
        show_classification_page(models_exist, converter)


def show_home_page(models_exist):
    """Главная страница"""
    st.markdown('<div class="sub-header">Статус системы</div>', 
                unsafe_allow_html=True)
    
    # Статус система с анимированным баннером
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, rgba(0, 168, 225, 0.2) 0%, rgba(212, 175, 55, 0.2) 100%); 
                padding: 2.5rem; 
                border-radius: 25px; 
                border: 2px solid {'#00B894' if models_exist else '#00A8E1'}; 
                margin: 2rem 0;
                box-shadow: 0 12px 48px rgba(0, 0, 0, 0.5), inset 0 0 40px rgba(212, 175, 55, 0.1);
                animation: fadeIn 1s ease-out;">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div>
                <div style="font-size: 1.8rem; font-weight: 700; color: #D4AF37; font-family: 'Montserrat', sans-serif; letter-spacing: 2px;">
                    {'СИСТЕМА АКТИВНА' if models_exist else 'СИСТЕМА ОЖИДАЕТ ОБУЧЕНИЯ'}
                </div>
                <div style="font-size: 1.1rem; color: #ECEFF1; margin-top: 0.5rem; font-family: 'Montserrat', sans-serif;">
                    {'Модель загружена и готова к классификации' if models_exist else 'Требуется обучение модели для начала работы'}
                </div>
            </div>
            <svg width="80" height="80" viewBox="0 0 80 80" style="animation: pulse 2s ease-in-out infinite;">
                <defs>
                    <linearGradient id="statusGradient">
                        <stop offset="0%" style="stop-color:{'#00B894' if models_exist else '#00A8E1'};stop-opacity:1" />
                        <stop offset="100%" style="stop-color:{'#00B894' if models_exist else '#FFA500'};stop-opacity:0.6" />
                    </linearGradient>
                </defs>
                <circle cx="40" cy="40" r="35" fill="none" stroke="url(#statusGradient)" stroke-width="4"/>
                <circle cx="40" cy="40" r="20" fill="url(#statusGradient)" opacity="0.4"/>
            </svg>
        </div>
    </div>
    """, unsafe_allow_html=True)


def show_theory_page():
    """Единая страница теории, отчетов и исследований"""
    st.markdown('<div class="sub-header">Теоретическая база и Аналитический отчет</div>', unsafe_allow_html=True)

    # 1. О системе и научные подходы (из show_about_page)
    st.markdown("""
    ### Научные подходы к классификации
    
    Система использует **метод глубокого обучения** (Deep Learning) для автоматической классификации CAD-моделей.
    
    #### Извлечение признаков
    Для подачи 3D-модели на вход нейросети извлекается вектор признаков (Feature Vector), описывающий геометрию:
    
    - **Геометрические признаки**: объем ($V$), площадь поверхности ($S$), габаритные размеры ($bbox$).
    - **Топологические признаки**: количество вершин ($|V|$), граней ($|F|$), рёбер ($|E|$), эйлерова характеристика ($\chi = |V|-|E|+|F|$).
    - **Признаки формы**: моменты инерции, распределение нормалей, сферичность ($\Psi$).
    - **Признаки поверхности**: статистика семплированных точек, гистограммы расстояний.
    
    #### Математическая модель
    Используется **Многослойный Персептрон (MLP)**.
    
    Вероятность принадлежности классу $k$ определяется функцией Softmax:
    $$
    p_\\theta(y=k\\mid x)=\\frac{e^{z_k(x)}}{\\sum_{j=1}^{K} e^{z_j(x)}}
    $$
    
    Обучение производится минимизацией функции потерь (Cross-Entropy Loss):
    $$
    \\mathcal{L}_{CE}=-\\frac{1}{N}\\sum_{i=1}^{N}\\log p_\\theta(y_i\\mid x_i)
    $$
    
    """, unsafe_allow_html=True)

    st.markdown("<div class='luxury-divider'></div>", unsafe_allow_html=True)

    # 2. Аналитический отчет (из файла)
    report_path = "TECHNICAL_REPORT.md"
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report_md = f.read()
        
        # Латекс фикс
        report_md = (
            report_md.replace("\\[", "$$")
            .replace("\\]", "$$")
            .replace("\\(", "$")
            .replace("\\)", "$")
        )
        st.markdown(report_md, unsafe_allow_html=False)
    else:
        st.info("Файл технического отчёта (TECHNICAL_REPORT.md) не найден.")

    st.markdown("<div class='luxury-divider'></div>", unsafe_allow_html=True)

    # 3. Результаты экспериментов (из logs)
    st.markdown('<div class="sub-header">Результаты экспериментов</div>', unsafe_allow_html=True)
    
    st.markdown("### Графики обучения")
    
    # Ищем графики для Gradient Boosting
    gb_history_path = os.path.join("logs", "gradient_boosting_feature_importance.png")
    
    if os.path.exists(gb_history_path):
        st.image(gb_history_path, caption="Важность признаков (Gradient Boosting)", use_column_width=True)
        st.markdown("""
        **Интерпретация графика:**
        - Показывает топ-20 наиболее важных признаков, влияющих на классификацию.
        """)
    else:
        st.info("График обучения отсутствует. Запустите обучение модели, чтобы сгенерировать отчет.")


def show_training_and_analysis_page():
    """Объединенная страница: Анализ данных + Обучение модели"""
    st.markdown('<div class="sub-header">Обучение и Анализ данных</div>', unsafe_allow_html=True)
    
    # 1. Анализ датасета
    with st.expander("Анализ датасета (Dataset Analytics)", expanded=False):
        st.markdown("### Статистика обучающей выборки")
        if st.button("Запустить анализ датасета", type="primary"):
             with st.spinner("Выполняется обработка аналитики..."):
                preparer = DatasetPreparer()
                stats = preparer.analyze_dataset()
                df = preparer.get_class_distribution()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Всего образцов", f"{stats['total']['total_samples']:,}")
                with col2:
                    st.metric("Тренировка", f"{stats['total']['train_samples']:,}")
                with col3:
                    st.metric("Тест", f"{stats['total']['test_samples']:,}")
                
                fig = px.bar(
                    df,
                    x='Класс (RU)',
                    y='Всего',
                    color='Всего',
                    title="Распределение по категориям",
                    color_continuous_scale=[[0, '#004B87'], [0.5, '#00A8E1'], [1, '#D4AF37']]
                )
                fig.update_layout(
                    xaxis_tickangle=-45,
                    plot_bgcolor='rgba(26, 35, 50, 0.8)',
                    paper_bgcolor='rgba(26, 35, 50, 0.8)',
                    font=dict(color='#ECEFF1', family='Montserrat')
                )
                st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("<div class='luxury-divider'></div>", unsafe_allow_html=True)

    # 2. Обучение модели (Gradient Boosting)
    st.markdown("""
    <div class="metric-card">
        <h3 style="color: #D4AF37; font-size: 1.5rem; margin-bottom: 1rem;">
            Обучение Gradient Boosting
        </h3>
        <div style="color: #ECEFF1; margin-bottom: 1rem;">
            Используется выбранный метод обучения: <strong>Gradient Boosting</strong>.
            Этот метод показал наилучшие результаты согласно анализу требований.
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("Начать обучение модели", type="primary", use_container_width=True):
        st.markdown("<div class='luxury-divider'></div>", unsafe_allow_html=True)
        st.markdown("### Процесс обучения")
        
        # Подготовка
        with st.spinner("Подготовка данных и извлечение признаков..."):
            preparer = DatasetPreparer()
            preparer.analyze_dataset()
            X_train, X_test, y_train, y_test = preparer.prepare_dataset()
            num_classes = len(preparer.classes)
        
        st.success(f"Данные подготовлены. Классов: {num_classes}. Образцов: {len(X_train)} (train) / {len(X_test)} (test).")
        
        # Обучение
        from services.training.model_trainer import ModelTrainer
        import joblib
        
        trainer = ModelTrainer()
        
        with st.spinner("Обучение Gradient Boosting..."):
            progress_bar = st.progress(0)
            # Обучаем только Gradient Boosting
            result = trainer.train_gradient_boosting(X_train, X_test, y_train, y_test)
            progress_bar.progress(100)
        
        st.success(f"Обучение завершено! Точность на тестовой выборке: {result['test_accuracy']:.2%}")
        st.info(f"Время обучения: {result['training_time']:.2f} сек")
        
        # Отчет
        label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.pkl'))
        report = trainer.generate_report(y_test, label_encoder)
        
        st.markdown("### Отчет о классификации")
        st.text(report)
        
        # Показываем график истории, если он создался
        gb_history_path = os.path.join("logs", "gradient_boosting_feature_importance.png")
        if os.path.exists(gb_history_path):
            st.image(gb_history_path, caption="Важность признаков", use_column_width=True)


def show_classification_page(models_exist, converter):
    """Страница классификации"""
    st.markdown('<div class="sub-header">Движок классификации ИИ</div>', 
                unsafe_allow_html=True)
    
    if not models_exist:
        st.warning("Модель ИИ не найдена. Пожалуйста, перейдите на вкладку 'Обучение и Анализ' и обучите систему.")
        return
    
    # Всегда используем gradient_boosting, так как она единственная
    model_type = "gradient_boosting"
    
    st.markdown("""
    <div class="info-box" style="margin-bottom: 1rem;">
        Используется модель: <strong>Gradient Boosting</strong>
    </div>
    """, unsafe_allow_html=True)
    
    upload_tab, kompas_tab = st.tabs([
        "Загрузка файла",
        "КОМПАС-3D (авто)"
    ])
    
    with upload_tab:
        uploaded_file = st.file_uploader(
            "Выберите файл модели",
            type=['obj', 'stl', 'ply', 'off'],
            help="Загрузите 3D CAD‑модель для классификации"
        )
        
        if uploaded_file is not None:
            os.makedirs("converted_models", exist_ok=True)
            temp_path = os.path.join("converted_models", uploaded_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            render_model_preview(temp_path, f"Предпросмотр: {uploaded_file.name}")
            
            if st.button("Классифицировать", type="primary", key="cls_btn_up"):
                run_classification_pipeline(temp_path, model_type, origin_label=uploaded_file.name)

    with kompas_tab:
        st.info("Функция экспорта из КОМПАС-3D.")
        kompas_ready = (os.name == "nt") and KOMPAS_AUTOMATION_AVAILABLE and KompasExporter is not None
        
        if not kompas_ready:
            st.warning("Доступно только на Windows с установленным КОМПАС-3D.")
        else:
            if st.button("Экспорт из КОМПАС и Классификация", type="primary", key="kompas_btn"):
                with st.spinner("Работа с КОМПАС-3D..."):
                    try:
                        with KompasExporter() as exporter:
                            export_info = exporter.export_active_document_to_stl()
                        
                        obj_path = converter.stl_to_obj(export_info["path"])
                        run_classification_pipeline(
                            obj_path, 
                            model_type, 
                            origin_label="КОМПАС-3D",
                            kompas_export_info=export_info,
                            kompas_obj_path=obj_path
                        )
                    except Exception as e:
                        st.error(f"Ошибка: {e}")


def run_classification_pipeline(model_path, model_type, origin_label=None, kompas_export_info=None, kompas_obj_path=None):
    """Запуск пайплайна классификации"""
    try:
        with st.spinner("Анализ модели нейросетью..."):
            predictor = CADModelPredictor(model_type=model_type)
            pred_class, pred_class_ru, confidence, info = predictor.predict(model_path)
        
        # Отображение результатов
        st.markdown("<div class='luxury-divider'></div>", unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="success-box" style="text-align: center; padding: 2rem;">
            <div style="font-size: 1rem; color: #ECEFF1;">Результат классификации</div>
            <div style="font-size: 2.5rem; font-weight: 900; color: #FFD700; margin: 1rem 0;">
                {pred_class_ru}
            </div>
            <div style="font-size: 1.2rem; color: #D4AF37;">Уверенность: {confidence:.1%}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Технические характеристики
        model_info = info.get('model_info', {})
        if model_info:
            st.markdown("### Технические характеристики")
            st.markdown("""
            <small style="color: #B0BEC5;">
            *Эти параметры определяют геометрическую сложность модели и используются нейросетью для формирования вектора признаков (см. вкладку Теория).*
            </small>
            """, unsafe_allow_html=True)
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Вершины", f"{model_info.get('vertices_count', 0):,}")
            with c2:
                st.metric("Грани", f"{model_info.get('faces_count', 0):,}")
            with c3:
                st.metric("Площадь", f"{model_info.get('surface_area', 0):.2f}")

    except Exception as e:
        st.error(f"Ошибка классификации: {e}")


def show_oil_gas_page():
    """Страница применения в нефтегазовой отрасли"""
    st.markdown('<div class="sub-header">Применение в нефтегазовой отрасли</div>', 
                unsafe_allow_html=True)

    with st.expander("Что даёт система отрасли", expanded=True):
        st.markdown("""
        - **Стандартизация**: быстрая идентификация деталей (подшипники, фланцы, шестерни).
        - **Сокращение сроков разработки**: авто‑классификация ускоряет подбор аналогов.
        - **Качество**: контроль соответствия стандартам.
        """)

    with st.expander("Где применяется", expanded=False):
        st.markdown("""
        1) **Проектирование и НИОКР**
        2) **Производство и снабжение**
        3) **Эксплуатация и ТОиР**
        """)


def show_statistics_page(stats_logger):
    """Страница статистики"""
    st.markdown('<div class="sub-header">Статистика использования</div>', 
                unsafe_allow_html=True)
    
    pred_stats = stats_logger.get_predictions_statistics()
    
    if pred_stats:
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Всего предсказаний", pred_stats['total_predictions'])
        with c2:
            st.metric("Средняя уверенность", f"{pred_stats['avg_confidence']:.2%}")
            
        # График
        class_df = pd.DataFrame([
            {'Класс': k, 'Количество': v}
            for k, v in pred_stats['predictions_by_class'].items()
        ]).sort_values('Количество', ascending=False)
        
        if not class_df.empty:
            fig = px.bar(class_df, x='Класс', y='Количество', title="Классы моделей")
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#ECEFF1')
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Нет данных для отображения статистики.")


if __name__ == "__main__":
    main()
