"""
main.py

Точка входа в демонстрационный pipeline анализа
медицинских данных пациентов.

Pipeline:
1. Генерация данных
2. Предобработка и нормализация
3. Кластеризация пациентов
4. Классификация (обучение на кластерах)
5. Визуализация результатов
6. Формирование отчёта
"""

from pathlib import Path

from sklearn.metrics import accuracy_score

from cardio_analyzer.classification_engine import ClassificationEngine
from cardio_analyzer.clustering_engine import ClusteringEngine
from cardio_analyzer.data_generator import DataGenerator
from cardio_analyzer.data_processor import DataProcessor
from cardio_analyzer.report_generator import ReportGenerator
from cardio_analyzer.visualizer import Visualizer


DATA_DIR = Path("data")


def main() -> None:
    """Запуск полного аналитического pipeline."""
    print("=" * 70)
    print("АВТОМАТИЗИРОВАННАЯ СИСТЕМА АНАЛИЗА "
          "КАРДИОЛОГИЧЕСКИХ ДАННЫХ")
    print("=" * 70)

    DATA_DIR.mkdir(exist_ok=True)

    # ==================================================
    # 1. Генерация данных
    # ==================================================
    print("\n1. ГЕНЕРАЦИЯ ДАННЫХ ПАЦИЕНТОВ")
    print("-" * 50)

    generator = DataGenerator(num_patients=100)
    raw_data = generator.generate()
    generator.save_to_csv(DATA_DIR / "patients.csv")

    print(f"   ✓ Созданы данные для {len(raw_data)} пациентов")
    print(f"   ✓ Файл: {DATA_DIR / 'patients.csv'}")
    print("\n   Пример данных:")
    print(raw_data.head().to_string())

    # ==================================================
    # 2. Предобработка и нормализация
    # ==================================================
    print("\n2. ПРЕДОБРАБОТКА И НОРМАЛИЗАЦИЯ")
    print("-" * 50)

    processor = DataProcessor(raw_data)
    processed_data = processor.process()
    processor.save_processed_data(
        DATA_DIR / "patients_normalized.csv"
    )

    print("   ✓ Данные очищены и нормализованы")
    print(f"   ✓ Файл: {DATA_DIR / 'patients_normalized.csv'}")

    # ==================================================
    # 3. Кластеризация
    # ==================================================
    print("\n3. КЛАСТЕРИЗАЦИЯ ПАЦИЕНТОВ")
    print("-" * 50)

    clustering_engine = ClusteringEngine(
        data=processed_data,
        num_clusters=3,
    )

    clustered_data = clustering_engine.fit()
    clustering_engine.save_clusters(
        DATA_DIR / "patients_clustered.csv"
    )

    print(
        f"   ✓ Выделено {clustering_engine.num_clusters} "
        f"клинические группы"
    )
    print(f"   ✓ Файл: {DATA_DIR / 'patients_clustered.csv'}")

    cluster_counts = (
        clustered_data["cluster"]
        .value_counts()
        .sort_index()
    )

    print("\n   Распределение по кластерам:")
    for cluster_id, count in cluster_counts.items():
        percent = count / len(clustered_data) * 100
        print(
            f"     • Кластер {cluster_id}: "
            f"{count} пациентов ({percent:.1f}%)"
        )

    # ==================================================
    # 4. Классификация
    # ==================================================
    print("\n4. КЛАССИФИКАЦИЯ ПО ГРУППАМ РИСКА")
    print("-" * 50)

    features = clustered_data.drop(columns=["cluster"])
    target = clustered_data["cluster"]

    classifier = ClassificationEngine(
        data=features,
        target=target,
    )

    classifier.train()
    predictions = classifier.predict(features)
    classifier.save_predictions(
        DATA_DIR / "patients_predictions.csv"
    )

    accuracy = accuracy_score(target, predictions)

    print("   ✓ Модель обучена")
    print(f"   ✓ Файл: {DATA_DIR / 'patients_predictions.csv'}")
    print(f"   ✓ Точность: {accuracy * 100:.1f}%")

    # ==================================================
    # 5. Визуализация
    # ==================================================
    print("\n5. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
    print("-" * 50)
    print("   Откроются три графика:")
    print("   1. Boxplot клинических показателей по кластерам")
    print("   2. PCA-визуализация кластеров")
    print("   3. Распределение по группам риска")

    visualizer = Visualizer(
        data=raw_data,
        clusters=clustered_data["cluster"],
        predictions=predictions,
    )

    visualizer.plot_cluster_boxplots()
    visualizer.plot_clusters_pca()
    visualizer.plot_risk_distribution()

    print("   ✓ Графики построены и сохранены")

    # ==================================================
    # 6. Медицинский отчёт
    # ==================================================
    print("\n6. ФОРМИРОВАНИЕ МЕДИЦИНСКОГО ОТЧЁТА")
    print("-" * 50)

    report_generator = ReportGenerator(
        data=raw_data,
        clusters=clustered_data["cluster"],
        predictions=predictions,
    )

    report_text = report_generator.generate_report()
    report_generator.save_report(
        DATA_DIR / "medical_report.txt"
    )

    print("   ✓ Отчёт сформирован")
    print(f"   ✓ Файл: {DATA_DIR / 'medical_report.txt'}")
    print(f"   ✓ Объём: {len(report_text)} символов")

    print("\n   Начало отчёта:")
    print("-" * 50)
    for line in report_text.splitlines()[:15]:
        print(f"   {line}")

    # ==================================================
    # 7. Итоговая сводка
    # ==================================================
    print("\n" + "=" * 70)
    print("РЕЗЮМЕ АНАЛИЗА")
    print("=" * 70)

    print(f"\n Пациентов обработано: {len(raw_data)}")
    print(f" Клинических показателей: {len(raw_data.columns)}")

    print("\n Кластеры:")
    for cluster_id, count in cluster_counts.items():
        print(f"   • Кластер {cluster_id}: {count} пациентов")

    print("\n Группы риска:")
    risk_counts = predictions.value_counts().sort_index()
    for risk_id, count in risk_counts.items():
        print(f"   • Группа риска {risk_id}: {count} пациентов")

    print("\n Созданные файлы:")
    for filename in (
        "patients.csv",
        "patients_normalized.csv",
        "patients_clustered.csv",
        "patients_predictions.csv",
        "medical_report.txt",
    ):
        path = DATA_DIR / filename
        if path.exists():
            size_kb = path.stat().st_size / 1024
            print(f"   • {filename}: {size_kb:.1f} KB")

    print("\n" + "=" * 70)
    print("АНАЛИЗ УСПЕШНО ЗАВЕРШЁН")
    print("=" * 70)


if __name__ == "__main__":
    main()
