"""
data_generator.py

Модуль для генерации синтетических медицинских данных пациентов.

Назначение:
- создание демонстрационного набора данных
- имитация реальных клинических показателей
- сохранение данных в CSV-файл для последующей обработки

Этот модуль НЕ выполняет анализ, НЕ нормализует данные
и НЕ обучает модели.
"""

import random
from pathlib import Path

import pandas as pd


class DataGenerator:
    """
    Генератор синтетических медицинских данных.

    Атрибуты:
        num_patients (int): количество пациентов.
        random_state (int): зерно генератора случайных чисел.
        data (pd.DataFrame | None): сгенерированные данные.
    """

    def __init__(self, num_patients: int = 100, random_state: int = 42):
        """
        Инициализация генератора данных.

        Args:
            num_patients (int): количество пациентов.
            random_state (int): фиксированное зерно случайности.
        """
        self.num_patients = num_patients
        self.random_state = random_state
        self.data: pd.DataFrame | None = None

        # Фиксируем генератор случайных чисел
        random.seed(self.random_state)

    def generate(self) -> pd.DataFrame:
        """
        Генерирует таблицу медицинских данных.

        Returns:
            pd.DataFrame: таблица с синтетическими данными пациентов.
        """
        self.data = pd.DataFrame(
            {
                "age": self._generate_age(),
                "blood_pressure": self._generate_blood_pressure(),
                "cholesterol": self._generate_cholesterol(),
                "heart_rate": self._generate_heart_rate(),
            }
        )

        return self.data

    def save_to_csv(self, filepath: str) -> None:
        """
        Сохраняет сгенерированные данные в CSV-файл.

        Args:
            filepath (str): путь к CSV-файлу.
        """
        if self.data is None:
            raise ValueError(
                "Данные не сгенерированы. "
                "Сначала вызовите метод generate()."
            )

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.data.to_csv(path, index=False)

    # ---------- Приватные методы генерации ----------

    def _generate_age(self) -> list[int]:
        """Генерация возраста пациентов."""
        return [
            random.randint(20, 80)
            for _ in range(self.num_patients)
        ]

    def _generate_blood_pressure(self) -> list[int]:
        """Генерация артериального давления."""
        return [
            random.randint(90, 180)
            for _ in range(self.num_patients)
        ]

    def _generate_cholesterol(self) -> list[float]:
        """Генерация уровня холестерина."""
        return [
            round(random.uniform(150.0, 300.0), 1)
            for _ in range(self.num_patients)
        ]

    def _generate_heart_rate(self) -> list[int]:
        """Генерация частоты сердечных сокращений."""
        return [
            random.randint(60, 100)
            for _ in range(self.num_patients)
        ]


# ---------- Точка входа ----------

if __name__ == "__main__":
    generator = DataGenerator(num_patients=50)
    generator.generate()
    generator.save_to_csv("data/patients.csv")

    print("Файл data/patients.csv успешно создан.")
