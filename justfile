# Список команд
default:
    just --list

# Запуск точки входа
run:
    uv run script.py

# Линтинг
lint:
    uv run ruff check .

# Линтинг с автоисправлением
fix:
    uv run ruff check --fix .

# Форматирование
format:
    uv run ruff format .
