"""
report_generator.py

Модуль генерации отчётов по результатам анализа
медицинских данных.

Назначение:
- формирование итогового отчёта для врача
- интерпретация кластеризации
- интерпретация классификации
- подготовка данных для документации и истории болезни

Методическая идея:
Модель не имеет ценности без интерпретации.
Отчёт — это перевод языка данных
на язык клинических решений.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


class ReportGenerator:
    """
    Класс для формирования текстового медицинского отчёта.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        clusters: Optional[pd.Series] = None,
        predictions: Optional[pd.Series] = None,
        cluster_names: Optional[Dict[int, str]] = None,
        risk_names: Optional[Dict[int, str]] = None,
    ) -> None:
        """
        Инициализация генератора отчёта.

        Args:
            data: Таблица с признаками пациентов
            clusters: Метки кластеров
            predictions: Предсказанные классы
            cluster_names: Названия клинических групп
            risk_names: Названия групп риска
        """
        self.data = data.copy()
        self.clusters = clusters
        self.predictions = predictions

        self.feature_names = {
            "age": ("Возраст", "лет"),
            "blood_pressure": ("Артериальное давление", "мм рт. ст."),
            "cholesterol": ("Уровень холестерина", "мг/дл"),
            "heart_rate": (
                "Частота сердечных сокращений",
                "уд./мин",
            ),
        }

        self.cluster_names = cluster_names or {
            0: "Группа 1: Пациенты с нормальными показателями",
            1: "Группа 2: Пациенты с повышенным АД",
            2: "Группа 3: Пациенты с высоким холестерином",
            3: "Группа 4: Комплексные нарушения",
        }

        self.risk_names = risk_names or {
            0: "Низкий сердечно-сосудистый риск",
            1: "Средний сердечно-сосудистый риск",
            2: "Высокий сердечно-сосудистый риск",
            3: "Очень высокий сердечно-сосудистый риск",
        }

        self.report: str = ""

    # ==================================================
    # ПУБЛИЧНЫЕ МЕТОДЫ
    # ==================================================

    def generate_report(self) -> str:
        """
        Формирует полный текст медицинского отчёта.

        Returns:
            Текст отчёта
        """
        sections: list[str] = []

        sections.extend(
            [
                "=" * 70,
                "МЕДИЦИНСКИЙ АНАЛИТИЧЕСКИЙ ОТЧЁТ",
                "Кардиологическое обследование",
                "=" * 70,
                f"Дата формирования: "
                f"{datetime.now().strftime('%d.%m.%Y %H:%M')}",
                "Врач-аналитик: Кардиологическое отделение",
                "-" * 70,
            ]
        )

        sections.append(
            "\n1. ОБЩАЯ ХАРАКТЕРИСТИКА ПАЦИЕНТОВ"
        )
        sections.append(self._get_general_info())

        sections.append(
            "\n2. СТАТИСТИЧЕСКИЙ АНАЛИЗ ПОКАЗАТЕЛЕЙ"
        )
        sections.append(self._get_statistical_analysis())

        sections.append(
            "\n3. КЛИНИЧЕСКАЯ ИНТЕРПРЕТАЦИЯ"
        )
        sections.append(self._get_clinical_interpretation())

        if self.clusters is not None:
            sections.append(
                "\n4. АНАЛИЗ КЛИНИЧЕСКИХ ГРУПП"
            )
            sections.append(self._analyze_clusters())

        if self.predictions is not None:
            sections.append(
                "\n5. ПРОГНОСТИЧЕСКАЯ ОЦЕНКА РИСКОВ"
            )
            sections.append(self._analyze_predictions())

        sections.append(
            "\n6. КЛИНИЧЕСКИЕ РЕКОМЕНДАЦИИ"
        )
        sections.append(self._get_recommendations())

        sections.extend(
            [
                "\n" + "=" * 70,
                "ЗАКЛЮЧЕНИЕ",
                "=" * 70,
                self._get_conclusion(),
                "\n" + "=" * 70,
                "Отчёт подготовлен автоматизированной системой",
                "для использования в клинической практике.",
                "=" * 70,
            ]
        )

        self.report = "\n".join(sections)
        return self.report

    def save_report(self, filename: str | Path) -> None:
        """
        Сохраняет отчёт в текстовый файл.
        """
        if not self.report:
            raise ValueError(
                "Отчёт не сформирован. "
                "Вызовите generate_report()."
            )

        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            file.write(self.report)

        print(f" Отчёт сохранён: {path}")

    # ==================================================
    # ПРИВАТНЫЕ МЕТОДЫ
    # ==================================================

    def _get_feature_display_name(self, feature: str) -> str:
        if feature in self.feature_names:
            name, unit = self.feature_names[feature]
            return f"{name} ({unit})"
        return feature

    def _get_general_info(self) -> str:
        lines: list[str] = ["-" * 50]
        lines.append(
            f"Общее количество пациентов: {len(self.data)}"
        )

        if "age" in self.data.columns:
            age = self.data["age"]
            lines.extend(
                [
                    "\nВозрастная характеристика:",
                    f"  • Средний возраст: {age.mean():.1f} лет",
                    f"  • Минимальный возраст: {age.min():.0f} лет",
                    f"  • Максимальный возраст: {age.max():.0f} лет",
                ]
            )

        lines.append("\nОцениваемые показатели:")
        for col in self.data.columns:
            lines.append(
                f"  • {self._get_feature_display_name(col)}"
            )

        return "\n".join(lines)

    def _get_statistical_analysis(self) -> str:
        lines = ["-" * 50]

        for col, (name, unit) in self.feature_names.items():
            if col in self.data.columns:
                series = self.data[col]
                lines.extend(
                    [
                        f"\n{name}:",
                        f"  • Среднее: {series.mean():.1f} {unit}",
                        f"  • Медиана: {series.median():.1f} {unit}",
                        f"  • SD: {series.std():.1f} {unit}",
                        f"  • Диапазон: "
                        f"{series.min():.1f}–{series.max():.1f} {unit}",
                    ]
                )

        return "\n".join(lines)

    def _get_clinical_interpretation(self) -> str:
        lines = ["-" * 50]

        if "blood_pressure" in self.data.columns:
            bp = self.data["blood_pressure"]
            lines.extend(
                [
                    "\nАртериальное давление:",
                    f"  • <120: {(bp < 120).mean() * 100:.1f}%",
                    f"  • 120–139: "
                    f"{((bp >= 120) & (bp < 140)).mean() * 100:.1f}%",
                    f"  • ≥140: {(bp >= 140).mean() * 100:.1f}%",
                ]
            )

        return "\n".join(lines)

    def _analyze_clusters(self) -> str:
        lines = ["-" * 50]
        data = self.data.copy()
        data["cluster"] = self.clusters

        for cluster_id in sorted(data["cluster"].unique()):
            subset = data[data["cluster"] == cluster_id]
            name = self.cluster_names.get(
                cluster_id,
                f"Группа {cluster_id}",
            )

            lines.append(f"\n{name}:")
            lines.append(
                f"  • Пациентов: {len(subset)} "
                f"({len(subset) / len(data) * 100:.1f}%)"
            )

        return "\n".join(lines)

    def _analyze_predictions(self) -> str:
        lines = ["-" * 50]
        counts = self.predictions.value_counts().sort_index()

        for risk_id, count in counts.items():
            name = self.risk_names.get(
                risk_id,
                f"Риск {risk_id}",
            )
            lines.append(f"\n{name}: {count} пациентов")

        return "\n".join(lines)

    def _get_recommendations(self) -> str:
        return "\n".join(
            [
                "-" * 50,
                "Общие рекомендации:",
                "• Контроль АД",
                "• Контроль липидного профиля",
                "• Профилактический осмотр",
            ]
        )

    def _get_conclusion(self) -> str:
        lines = [
            "На основании анализа:",
            f"• Обследовано {len(self.data)} пациентов",
            "• Модель используется как вспомогательный инструмент",
            "",
            "ВАЖНО: не заменяет клиническое решение врача.",
        ]
        return "\n".join(lines)


def main() -> None:
    """Демонстрационный запуск генератора отчёта."""
    import numpy as np

    np.random.seed(42)

    data = pd.DataFrame(
        {
            "age": np.random.randint(30, 80, 100),
            "blood_pressure": np.random.randint(100, 180, 100),
            "cholesterol": np.random.randint(150, 300, 100),
            "heart_rate": np.random.randint(60, 110, 100),
        }
    )

    clusters = pd.Series(np.random.choice([0, 1, 2], 100))
    predictions = pd.Series(np.random.choice([0, 1, 2], 100))

    generator = ReportGenerator(data, clusters, predictions)
    generator.generate_report()
    generator.save_report("medical_report.txt")


if __name__ == "__main__":
    main()
