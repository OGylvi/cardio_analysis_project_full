"""
data_processor.py

Модуль обработки медицинских данных пациентов.

Назначение:
- очистка данных
- подготовка признаков
- нормализация перед машинным обучением

Этот этап ОБЯЗАТЕЛЕН перед кластеризацией и классификацией.
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


class DataProcessor:
    """
    Класс для обработки медицинских данных.

    Атрибуты:
        data (pd.DataFrame): исходные данные.
        processed_data (pd.DataFrame | None): обработанные данные.
        scaler (StandardScaler): объект стандартизации.
    """

    def __init__(self, data: pd.DataFrame):
        """
        Инициализация процессора данных.

        Args:
            data (pd.DataFrame): исходная таблица пациентов.
        """
        self.data = data
        self.processed_data: pd.DataFrame | None = None
        self.scaler = StandardScaler()

    def process(self) -> pd.DataFrame:
        """
        Выполняет полный цикл обработки данных.

        Последовательность:
        1. Очистка данных
        2. Кодирование категориальных признаков
        3. Нормализация числовых признаков

        Returns:
            pd.DataFrame: обработанные данные.
        """
        cleaned_data = self._clean_data()
        encoded_data = self._encode_categorical(cleaned_data)
        normalized_data = self._normalize_data(encoded_data)

        self.processed_data = normalized_data
        return self.processed_data

    def save_processed_data(self, filename: str) -> None:
        """
        Сохраняет обработанные данные в CSV-файл.

        Args:
            filename (str): путь к файлу.
        """
        if self.processed_data is None:
            raise ValueError(
                "Данные ещё не обработаны. "
                "Сначала вызовите process()."
            )

        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.processed_data.to_csv(path, index=False)

    # ---------- Приватные методы ----------

    def _clean_data(self) -> pd.DataFrame:
        """
        Очистка данных от пропусков.

        Returns:
            pd.DataFrame: очищенные данные.
        """
        return self.data.dropna().copy()

    def _encode_categorical(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Кодирование категориальных признаков.

        В текущей версии все признаки числовые,
        поэтому метод является заготовкой.

        Args:
            data (pd.DataFrame): данные для кодирования.

        Returns:
            pd.DataFrame: данные без изменений.
        """
        return data

    def _normalize_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Стандартизация признаков (Z-score).

        Args:
            data (pd.DataFrame): данные для нормализации.

        Returns:
            pd.DataFrame: нормализованные данные.
        """
        scaled_values = self.scaler.fit_transform(data)

        return pd.DataFrame(
            scaled_values,
            columns=data.columns
        )


# ---------- Точка входа ----------

if __name__ == "__main__":
    raw_data = pd.read_csv("data/patients.csv")

    processor = DataProcessor(raw_data)
    processor.process()
    processor.save_processed_data("data/patients_normalized.csv")

    print("Файл data/patients_normalized.csv успешно создан.")
