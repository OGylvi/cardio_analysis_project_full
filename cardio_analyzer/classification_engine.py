"""
classification_engine.py

Модуль классификации медицинских данных пациентов.

Назначение:
- обучение модели классификации на размеченных данных
- автоматическое отнесение пациентов к категориям риска / классам
- демонстрация отличий классификации от кластеризации

ВАЖНО:
Классификация — это обучение с учителем.
Мы предполагаем, что целевая переменная (target) известна заранее.
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression


class ClassificationEngine:
    """
    Класс для классификации медицинских данных.

    Атрибуты:
        data (pd.DataFrame): признаки для обучения модели.
        target (pd.Series): целевая переменная.
        model (LogisticRegression | None): модель классификации.
        predictions (pd.Series | None): предсказанные классы.
    """

    def __init__(self, data: pd.DataFrame, target: pd.Series):
        """
        Инициализация классификатора.

        Args:
            data (pd.DataFrame): таблица признаков.
            target (pd.Series): целевая переменная.
        """
        self.data = data
        self.target = target
        self.model: LogisticRegression | None = None
        self.predictions: pd.Series | None = None

    def train(self) -> None:
        """
        Обучает модель классификации.

        Последовательность:
        1. Проверка корректности данных
        2. Инициализация модели
        3. Обучение модели на данных
        """
        self._validate_data()
        self._initialize_model()

        if self.model is None:
            raise RuntimeError("Модель не инициализирована.")

        self.model.fit(self.data, self.target)

    def predict(self, new_data: pd.DataFrame) -> pd.Series:
        """
        Выполняет предсказание классов для новых данных.

        Args:
            new_data (pd.DataFrame): новые данные пациентов.

        Returns:
            pd.Series: предсказанные классы.
        """
        if self.model is None:
            raise ValueError(
                "Модель не обучена. "
                "Сначала вызовите train()."
            )

        predictions = self.model.predict(new_data)
        self.predictions = pd.Series(predictions)

        return self.predictions

    def save_predictions(self, filename: str) -> None:
        """
        Сохраняет предсказания модели в CSV-файл.

        Args:
            filename (str): путь к CSV-файлу.
        """
        if self.predictions is None:
            raise ValueError(
                "Предсказания отсутствуют. "
                "Сначала вызовите predict()."
            )

        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        output_data = self.data.copy()
        output_data["prediction"] = self.predictions.values
        output_data.to_csv(path, index=False)

    # ---------- Приватные методы ----------

    def _initialize_model(self) -> None:
        """
        Инициализирует модель классификации.

        Используется логистическая регрессия как
        интерпретируемый и учебно понятный алгоритм.
        """
        self.model = LogisticRegression(
            max_iter=1000,
            random_state=42
        )

    def _validate_data(self) -> None:
        """
        Проверяет корректность входных данных.

        Raises:
            ValueError: если данные некорректны.
        """
        if self.data.empty:
            raise ValueError("Таблица признаков пуста.")

        if len(self.data) != len(self.target):
            raise ValueError(
                "Размеры data и target не совпадают."
            )


# ---------- Точка входа ----------

if __name__ == "__main__":
    # Пример использования:
    # предполагаем, что целевая переменная уже существует

    full_data = pd.read_csv("data/patients_clustered.csv")

    X = full_data.drop(columns=["cluster"])
    y = full_data["cluster"]

    classifier = ClassificationEngine(
        data=X,
        target=y
    )

    classifier.train()
    classifier.predict(X)
    classifier.save_predictions("data/patients_predictions.csv")

    print("Файл data/patients_predictions.csv успешно создан.")
