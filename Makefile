.PHONY: help install dev test lint format clean build up down logs index frontend

help: ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Targets:'
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install dependencies
	pip install -r requirements.txt
	pip install -e ".[dev]"

dev: ## Install development dependencies
	pip install -r requirements.txt
	pip install -e ".[dev]"
	pre-commit install

test: ## Run tests
	pytest

lint: ## Run linting
	ruff check .
	mypy .

format: ## Format code
	ruff format .

clean: ## Clean up
	docker-compose down -v
	docker system prune -f

build: ## Build Docker images
	docker-compose build

up: ## Start services
	docker-compose up -d

down: ## Stop services
	docker-compose down

logs: ## Show logs
	docker-compose logs -f

index: ## Index documents
	docker-compose --profile indexing up indexer

start: build up index ## Build, start services and index documents

restart: down up ## Restart services

frontend: ## Start frontend server locally
	cd front && python server.py

frontend-docker: ## Start frontend in Docker
	docker-compose up frontend -d
