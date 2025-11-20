# -*- coding: utf-8 -*-
"""
Автоматизация экспорта активного документа КОМПАС-3D в нейтральные форматы.

Модуль предоставляет класс KompasExporter, который можно использовать для
интеграции с пользовательским интерфейсом (например, Streamlit) и запуска
цепочки КОМПАС-3D → STL → OBJ → классификация.
"""

import logging
import math
import os
from datetime import datetime
from typing import Dict, Optional

import pythoncom
from win32com.client import Dispatch, gencache

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

DEFAULT_EXPORT_DIR = os.path.join("converted_models", "kompas_exports")


class KompasAutomationError(Exception):
    """Пользовательское исключение для ошибок автоматизации КОМПАС-3D."""


class KompasExporter:
    """
    Высокоуровневая обертка для экспорта активного 3D документа из КОМПАС-3D.

    Использование:
        with KompasExporter() as exporter:
            info = exporter.export_active_document_to_stl()
    """

    DEFAULT_USER_SETTINGS: Dict[str, object] = {
        "objBody": True,
        "objSurface": False,
        "units": 0,  # 0=мм, 1=см, 2=дм, 3=м
        "formatBIN": True,
        "isLinear": True,
        "linearVal": 0.001,
        "isAngle": False,
        "angleVal": 7.2,
        "isRidge": False,
        "ridgeVal": 1.0,
    }

    def __init__(self, base_settings: Optional[Dict[str, object]] = None):
        self._com_initialized = False
        self._settings = self.DEFAULT_USER_SETTINGS.copy()
        if base_settings:
            self._settings.update(base_settings)
        self._initialize()

    def _initialize(self):
        """Инициализация COM и подключение к КОМПАС-3D."""
        try:
            pythoncom.CoInitialize()
            self._com_initialized = True

            self.const = gencache.EnsureModule(
                "{75C9F5D0-B5B8-4526-8681-9903C567D2ED}", 0, 1, 0
            ).constants
            self.const_3d = gencache.EnsureModule(
                "{2CAF168C-7961-4B90-9DA2-701419BEEFE3}", 0, 1, 0
            ).constants
            self.KAPI = gencache.EnsureModule(
                "{0422828C-F174-495E-AC5D-D31014DBBE87}", 0, 1, 0
            )

            application5 = Dispatch("Kompas.Application.5")
            self.iKompasObject = self.KAPI.KompasObject(
                application5._oleobj_.QueryInterface(
                    self.KAPI.KompasObject.CLSID, pythoncom.IID_IDispatch
                )
            )

            self.KAPI7 = gencache.EnsureModule(
                "{69AC2981-37C0-4379-84FD-5DD2F3C0A520}", 0, 1, 0
            )
            application7 = Dispatch("Kompas.Application.7")
            self.iApplication = self.KAPI7.IApplication(
                application7._oleobj_.QueryInterface(
                    self.KAPI7.IApplication.CLSID, pythoncom.IID_IDispatch
                )
            )

        except Exception as exc:
            self.close()
            raise KompasAutomationError(
                "Не удалось подключиться к КОМПАС-3D. "
                "Убедитесь, что приложение запущено, и попробуйте снова."
            ) from exc

    def export_active_document_to_stl(
        self,
        output_dir: Optional[str] = None,
        filename: Optional[str] = None,
        user_settings: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """
        Экспорт активного документа в STL.

        Args:
            output_dir: каталог, куда сохранить STL (по умолчанию converted_models/kompas_exports)
            filename: имя файла без расширения (если None — генерируется автоматически)
            user_settings: переопределение настроек экспорта

        Returns:
            dict: информация об экспорте (path, document_name, file_size, export_settings)
        """
        doc3d_dispatch = self.iKompasObject.ActiveDocument3D()
        if doc3d_dispatch is None:
            raise KompasAutomationError(
                "Активный 3D документ не найден. Откройте деталь или сборку в КОМПАС-3D."
            )

        settings = self._prepare_settings(user_settings)

        safe_output_dir = os.path.abspath(output_dir or DEFAULT_EXPORT_DIR)
        os.makedirs(safe_output_dir, exist_ok=True)

        timestamp_stub = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_stub = filename or f"kompas_model_{timestamp_stub}"
        output_path = os.path.join(safe_output_dir, f"{file_stub}.stl")

        export_info = self._save_document(
            doc3d_dispatch, self.const_3d.format_STL, output_path, settings
        )

        logger.info("КОМПАС-3D документ экспортирован в STL: %s", export_info["path"])
        return export_info

    def _prepare_settings(self, overrides: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        settings = self._settings.copy()
        if overrides:
            settings.update(overrides)
        return settings

    def _save_document(
        self,
        doc3d_dispatch,
        format_code,
        path: str,
        user_settings: Dict[str, object],
    ) -> Dict[str, object]:
        """Низкоуровневый экспорт с настройками триангуляции и шагов."""
        try:
            doc3d = self.KAPI.ksDocument3D(doc3d_dispatch)
        except Exception as exc:
            raise KompasAutomationError(
                "Не удалось получить интерфейс ksDocument3D."
            ) from exc

        if not doc3d:
            raise KompasAutomationError("Интерфейс ksDocument3D не получен.")

        try:
            document_path = doc3d.fileName
        except Exception:
            document_path = None

        format_param = doc3d.AdditionFormatParam()
        if not format_param:
            raise KompasAutomationError("Не удалось инициализировать параметры экспорта.")

        format_param.Init()
        format_param.SetObjectsOptions(0, user_settings.get("objBody", True))
        format_param.SetObjectsOptions(1, user_settings.get("objSurface", False))
        format_param.format = format_code
        format_param.topolgyIncluded = False

        units_value = user_settings.get("units")
        if units_value is None:
            units_value = getattr(self.const, "ksLUnMM", 0)
        format_param.lengthUnits = units_value
        format_param.formatBinary = not user_settings.get("formatBIN", True)  # True = бинарный

        step_type = 0
        if user_settings.get("isLinear", True):
            step_type |= 1
            format_param.step = user_settings.get("linearVal", 0.001)
        else:
            format_param.step = 1.0

        if user_settings.get("isAngle", False):
            step_type |= 2
            format_param.angle = user_settings.get("angleVal", 7.2) * math.pi / 180.0
        else:
            format_param.angle = 90.0 * math.pi / 180.0

        if user_settings.get("isRidge", False):
            step_type |= 4
            format_param.length = user_settings.get("ridgeVal", 1.0)
        else:
            format_param.length = 100.0

        format_param.stepType = step_type

        extension_map = {
            self.const_3d.format_STEP: ".stp",
            self.const_3d.format_STEP_AP203: ".stp",
            self.const_3d.format_STEP_AP214: ".stp",
            self.const_3d.format_STEP_AP242: ".stp",
            self.const_3d.format_IGES: ".igs",
            self.const_3d.format_XT: ".x_t",
            self.const_3d.format_STL: ".stl",
            self.const_3d.format_VRML: ".wrl",
            self.const_3d.format_SAT: ".sat",
        }

        ext = extension_map.get(format_code, ".stl")
        if not path.lower().endswith(ext.lower()):
            path += ext

        try:
            result = doc3d.SaveAsToAdditionFormat(path, format_param)
        except Exception as exc:
            raise KompasAutomationError(f"Ошибка при экспорте документа: {exc}") from exc

        if not result:
            raise KompasAutomationError("КОМПАС-3D вернул код ошибки при экспорте.")

        if not os.path.exists(path):
            raise KompasAutomationError("Файл экспорта не был создан на диске.")

        file_size = os.path.getsize(path)
        if file_size < 100:
            logger.warning(
                "Размер STL файла (%s байт) подозрительно мал — модель может быть пустой.",
                file_size,
            )

        return {
            "path": path,
            "document_path": document_path,
            "file_size": file_size,
            "export_settings": user_settings,
        }

    def rename_active_document(self, target_path: str, expected_source: Optional[str] = None) -> str:
        """Переименование активного документа средствами КОМПАС-3D."""
        doc3d_dispatch = self.iKompasObject.ActiveDocument3D()
        if doc3d_dispatch is None:
            raise KompasAutomationError("Активный 3D документ не найден в КОМПАС-3D.")

        try:
            doc3d = self.KAPI.ksDocument3D(doc3d_dispatch)
        except Exception as exc:
            raise KompasAutomationError("Не удалось получить интерфейс ksDocument3D для переименования.") from exc

        if not doc3d:
            raise KompasAutomationError("Интерфейс ksDocument3D недоступен для переименования.")

        try:
            current_path = doc3d.fileName
        except Exception:
            current_path = None

        if expected_source and current_path:
            if os.path.abspath(current_path) != os.path.abspath(expected_source):
                raise KompasAutomationError(
                    "Активный документ КОМПАС-3D отличается от ожидаемого и не будет переименован."
                )

        target_path_abs = os.path.abspath(target_path)
        os.makedirs(os.path.dirname(target_path_abs), exist_ok=True)

        try:
            result = doc3d.SaveAs(target_path_abs)
        except Exception as exc:
            raise KompasAutomationError(f"Ошибка КОМПАС-3D при переименовании документа: {exc}") from exc

        if not result:
            raise KompasAutomationError("КОМПАС-3D сообщил об ошибке при переименовании документа.")

        return target_path_abs

    def close(self):
        """Завершение COM-сеанса."""
        if self._com_initialized:
            try:
                pythoncom.CoUninitialize()
            finally:
                self._com_initialized = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()


def export_active_document_to_stl(
    output_dir: Optional[str] = None,
    filename: Optional[str] = None,
    user_settings: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Утилитарная функция для быстрого экспорта без явного создания класса.
    """
    with KompasExporter(user_settings) as exporter:
        return exporter.export_active_document_to_stl(
            output_dir=output_dir, filename=filename, user_settings=user_settings
        )


def rename_active_document_via_api(target_path: str, expected_source: Optional[str] = None) -> str:
    """
    Высокоуровневый хелпер для переименования активного документа средствами КОМПАС-3D.
    """
    with KompasExporter() as exporter:
        return exporter.rename_active_document(target_path, expected_source=expected_source)

