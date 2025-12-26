"""
clustering_engine.py

Модуль кластеризации медицинских данных.

Назначение:
- выявление скрытых групп пациентов
- формирование клинических гипотез
"""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans


class ClusteringEngine:
    """
    Класс для кластеризации медицинских данных.

    Атрибуты:
        data (pd.DataFrame): нормализованные данные.
        model (KMeans | None): модель кластеризации.
        cluster_labels (list[int] | None): метки кластеров.
        num_clusters (int): количество кластеров.
    """

    def __init__(self, data: pd.DataFrame, num_clusters: int = 3):
        """
        Инициализация движка кластеризации.

        Args:
            data (pd.DataFrame): нормализованные данные.
            num_clusters (int): количество кластеров.
        """
        self.data = data
        self.num_clusters = num_clusters
        self.model: KMeans | None = None
        self.cluster_labels: list[int] | None = None

    def fit(self) -> pd.DataFrame:
        """
        Запускает процесс кластеризации.

        Returns:
            pd.DataFrame: данные с метками кластеров.
        """
        self._initialize_model()
        self._assign_labels()

        clustered_data = self.data.copy()
        clustered_data["cluster"] = self.cluster_labels

        return clustered_data

    def save_clusters(self, filename: str) -> None:
        """
        Сохраняет данные с метками кластеров.

        Args:
            filename (str): путь к CSV-файлу.
        """
        if self.cluster_labels is None:
            raise ValueError(
                "Кластеризация ещё не выполнена. "
                "Сначала вызовите fit()."
            )

        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        output_data = self.data.copy()
        output_data["cluster"] = self.cluster_labels
        output_data.to_csv(path, index=False)

    # ---------- Приватные методы ----------

    def _initialize_model(self) -> None:
        """Инициализация модели KMeans."""
        self.model = KMeans(
            n_clusters=self.num_clusters,
            random_state=42
        )

    def _assign_labels(self) -> None:
        """Вычисление меток кластеров."""
        if self.model is None:
            raise RuntimeError("Модель не инициализирована.")

        self.cluster_labels = self.model.fit_predict(self.data)


# ---------- Точка входа ----------

if __name__ == "__main__":
    normalized_data = pd.read_csv("data/patients_normalized.csv")

    engine = ClusteringEngine(
        data=normalized_data,
        num_clusters=3
    )
    engine.fit()
    engine.save_clusters("data/patients_clustered.csv")

    print("Файл data/patients_clustered.csv успешно создан.")
