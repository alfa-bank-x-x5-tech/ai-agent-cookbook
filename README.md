# AI Agent Cookbook Chat Bot

Чат-бот для работы с кукбуком по ИИ-агентам от Альфа Банк и X5 Tech.

## Возможности

- Поиск информации в кукбуке по ИИ-агентам
- Ответы на вопросы о методологии, архитектуре и практиках
- Векторный поиск с использованием Qdrant
- LangGraph для управления диалогом

## Технологии

- **LangGraph 0.2.58** - для создания агента
- **LangChain 0.3.13** - фреймворк для работы с LLM
- **langchain-openai 0.2.14** - интеграция с OpenAI-совместимыми API
- **Qdrant** - векторная база данных
- **FastAPI** - веб-интерфейс
- **Docker Compose** - контейнеризация
- **Ruff + MyPy** - линтинг и типизация

## Быстрый старт

### 1. Настройка окружения

```bash
# Клонирование репозитория
git clone https://github.com/alfa-bank-x-x5-tech/ai-agent-cookbook
cd ai-agent-cookbook

# Копирование конфигурации
cp env.example .env

# Редактирование .env файла - добавьте ваши API ключи
nano .env
```

### 2. Запуск с Docker Compose

```bash
docker-compose up --build -d
```

### 3. Доступ к приложению

- **Веб-интерфейс**: http://localhost:8000
- **API документация**: http://localhost:8000/docs
- **Qdrant UI**: http://localhost:6333/dashboard

### 4. Альтернативный запуск (без Docker)

```bash
# Установка зависимостей
make install

# Запуск Qdrant (отдельно)
docker run -p 6333:6333 qdrant/qdrant

# Индексация документов
python scripts/index_documents.py

# Запуск приложения
python -m uvicorn app.main:app --reload
```

## Структура проекта

```
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI приложение
│   ├── config.py            # Конфигурация
│   ├── models/              # Pydantic модели
│   ├── services/            # Бизнес-логика
│   │   ├── __init__.py
│   │   ├── vector_store.py  # Qdrant интеграция
│   │   ├── llm_service.py   # LLM сервис
│   │   └── agent.py         # LangGraph агент
│   ├── utils/               # Утилиты
│   │   ├── __init__.py
│   │   └── prompt_loader.py # Загрузчик промптов
│   └── api/                 # API роуты
│       ├── __init__.py
│       └── chat.py          # Чат эндпоинты
├── prompts/                 # Промпты в Markdown
│   ├── README.md
│   ├── system_prompt.md     # Системный промпт
│   └── reflection_prompt.md # Промпт рефлексии
├── data/                    # Данные для индексации
├── scripts/                 # Скрипты
│   └── index_documents.py   # Индексация документов
├── tests/                   # Тесты
├── docker-compose.yml       # Docker Compose
├── Dockerfile              # Docker образ
├── requirements.txt        # Python зависимости
├── pyproject.toml         # Конфигурация проекта
└── .pre-commit-config.yaml # Pre-commit хуки
```
