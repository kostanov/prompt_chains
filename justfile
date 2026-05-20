set positional-arguments := true

# Список команд
default:
    just --list

# Запуск точки входа для бота
bot *args:
    uv run script.py "$@"

# Запуск точки входа для CLI
cli *args:
    uv run hw-script.py "$@"

# Линтинг
lint:
    uv run ruff check .

# Линтинг с автоисправлением
fix:
    uv run ruff check --fix .

# Форматирование
format:
    uv run ruff format .
