import os
import sys
from pathlib import Path

# Путь к модулям проекта
project_root = Path(__file__).parents[2]  # Два уровня вверх от docs/source/conf.py
src_path = project_root / "cardio_analyzer"

# Добавляем путь к модулям
sys.path.insert(0, str(project_root))  # Корень проекта
sys.path.insert(0, str(src_path))      # Папка с модулями

# Основные настройки
project = 'Cardio Analysis Project'
copyright = '2024, Ваше имя'
author = 'Ваше имя'
release = '1.0.0'

# Расширения
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.todo',
    'sphinxcontrib.plantuml',
]

# Настройки для русского языка
language = 'ru'
locale_dirs = ['locale/']
gettext_compact = False

# Настройки для автодокументации
autodoc_member_order = 'bysource'
autodoc_default_options = {
    'members': True,
    'show-inheritance': True,
    'special-members': '__init__',
}
templates_path = ['_templates']
exclude_patterns = []

# Настройки HTML
html_theme = 'alabaster'
html_static_path = ['_static']

# Настройки PlantUML
# Вариант 1: Используйте полный путь к JAR файлу
plantuml = 'java -jar "C:\plantuml\plantuml.jar"'

# Вариант 2: Если plantuml установлен через pip и добавлен в PATH
# plantuml = 'plantuml'

# Вариант 3: Онлайн-сервер (если нет локального)
# plantuml = 'http://www.plantuml.com/plantuml/img/'

# Укажите путь к папке с диаграммами
# plantuml_output_format = 'svg'