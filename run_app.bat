@echo off
chcp 65001 >nul
echo ====================================
echo Запуск системы классификации CAD моделей
echo ====================================
echo.

REM Проверка Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ОШИБКА: Python не установлен или не добавлен в PATH
    echo Установите Python 3.8+ с официального сайта python.org
    pause
    exit /b 1
)

echo Проверка зависимостей...
pip show streamlit >nul 2>&1
if errorlevel 1 (
    echo Установка зависимостей...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo ОШИБКА: Не удалось установить зависимости
        pause
        exit /b 1
    )
)

echo.
echo Запуск веб-интерфейса...
echo Браузер откроется автоматически.
echo Для остановки нажмите Ctrl+C
echo.

python -m streamlit run app.py

pause

