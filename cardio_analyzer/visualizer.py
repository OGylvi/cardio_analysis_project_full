"""
visualizer.py
=================================
Визуализация результатов кластеризации и классификации
медицинских данных пациентов.

Совместимо с seaborn >= 0.13
Без FutureWarning.
"""

from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA


class Visualizer:
    """
    Визуализатор результатов анализа медицинских данных.

    Возможности:
    - Boxplot клинических показателей по кластерам
    - PCA-визуализация кластеров
    - Распределение пациентов по группам риска
    """

    def __init__(
        self,
        data: pd.DataFrame,
        clusters: Optional[pd.Series] = None,
        predictions: Optional[pd.Series] = None,
    ) -> None:
        self.data = data.copy()
        self.clusters = clusters
        self.predictions = predictions

        self.feature_names_ru = {
            "age": "Возраст (лет)",
            "blood_pressure": "Артериальное давление (мм рт. ст.)",
            "cholesterol": "Холестерин (мг/дл)",
            "heart_rate": "ЧСС (уд./мин)",
        }

        # Классы риска (фиксированная семантика)
        self.risk_labels = {
            0: "Низкий риск",
            1: "Средний риск",
            2: "Высокий риск",
        }

        self.risk_colors = {
            0: "green",
            1: "gold",
            2: "red",
        }

    # ==================================================
    # ВСПОМОГАТЕЛЬНОЕ
    # ==================================================

    @staticmethod
    def _save_plot(filename: str) -> None:
        plt.savefig(f"data/{filename}", dpi=300, bbox_inches="tight")
        print(f"График сохранён: data/{filename}")

    # ==================================================
    # КЛАСТЕРИЗАЦИЯ
    # ==================================================

    def plot_cluster_boxplots(self) -> None:
        """
        Boxplot клинических показателей по кластерам.
        """
        if self.clusters is None:
            raise ValueError("Нет меток кластеров.")

        df = self.data.rename(columns=self.feature_names_ru)
        df["Кластер"] = self.clusters

        features = list(self.feature_names_ru.values())

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()

        for ax, feature in zip(axes, features):
            sns.boxplot(
                data=df,
                x="Кластер",
                y=feature,
                hue="Кластер",     # ← ЯВНОЕ соответствие цвету
                palette="Set2",
                legend=False,      # ← убираем лишнюю легенду
                ax=ax,
            )
            ax.set_title(feature)
            ax.grid(True, linestyle="--", alpha=0.3)

        fig.suptitle(
            "Сравнение клинических показателей по кластерам",
            fontsize=16,
            fontweight="bold",
        )

        plt.tight_layout()
        self._save_plot("clusters_boxplot.png")
        plt.show()

    # --------------------------------------------------

    def plot_clusters_pca(self) -> None:
        """
        2D PCA-визуализация кластеров пациентов.
        """
        if self.clusters is None:
            raise ValueError("Нет меток кластеров.")

        pca = PCA(n_components=2)
        components = pca.fit_transform(self.data)

        df_pca = pd.DataFrame(
            components,
            columns=["PC1", "PC2"],
        )
        df_pca["Кластер"] = self.clusters

        plt.figure(figsize=(10, 7))
        sns.scatterplot(
            data=df_pca,
            x="PC1",
            y="PC2",
            hue="Кластер",
            palette="Set2",
            s=80,
            edgecolor="black",
        )

        plt.title(
            "PCA-визуализация кластеров пациентов",
            fontsize=15,
            fontweight="bold",
        )
        plt.grid(True, linestyle="--", alpha=0.3)

        self._save_plot("clusters_pca.png")
        plt.show()

    # ==================================================
    # КЛАССИФИКАЦИЯ
    # ==================================================

    def plot_risk_distribution(self) -> None:
        """
        Распределение пациентов по группам риска.
        """
        if self.predictions is None:
            raise ValueError("Нет результатов классификации.")

        counts = (
            self.predictions
            .value_counts()
            .sort_index()
        )

        labels = [self.risk_labels[i] for i in counts.index]
        colors = [self.risk_colors[i] for i in counts.index]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Столбчатая диаграмма
        bars = ax1.bar(
            labels,
            counts.values,
            color=colors,
            edgecolor="black",
        )

        ax1.set_title("Количество пациентов по группам риска")
        ax1.set_ylabel("Число пациентов")
        ax1.grid(axis="y", linestyle="--", alpha=0.3)

        for bar in bars:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                int(bar.get_height()),
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        # Круговая диаграмма
        ax2.pie(
            counts.values,
            labels=labels,
            colors=colors,
            autopct="%1.1f%%",
            startangle=90,
        )
        ax2.set_title("Процентное распределение риска")

        fig.suptitle(
            "Результаты классификации пациентов",
            fontsize=16,
            fontweight="bold",
        )

        plt.tight_layout()
        self._save_plot("risk_distribution.png")
        plt.show()
