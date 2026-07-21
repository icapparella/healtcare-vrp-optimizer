.PHONY: help setup install app experiments test coverage lint clean docker

PYTHON := python
VENV := .venv
ACTIVATE := $(VENV)/bin/activate

help:  ## Mostra esta ajuda
	@echo "Comandos disponíveis:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'
	@echo ""

setup:  ## Cria ambiente virtual e instala dependências
	$(PYTHON) -m venv $(VENV)
	@echo ""
	@echo "✅ Ambiente virtual criado em $(VENV)/"
	@echo ""
	@echo "Ative com:"
	@echo "  source $(VENV)/bin/activate    # Linux/macOS"
	@echo "  $(VENV)\\Scripts\\activate         # Windows"
	@echo ""
	@echo "Depois rode:"
	@echo "  make install"

install:  ## Instala dependências (dentro do ambiente ativo)
	pip install --upgrade pip
	pip install -r requirements.txt
	@echo ""
	@echo "✅ Dependências instaladas."
	@echo ""
	@echo "Rode agora:"
	@echo "  make app             # abrir interface Streamlit"
	@echo "  make experiments     # rodar os experimentos"
	@echo "  make test            # rodar testes"

app:  ## Roda a interface Streamlit
	streamlit run app.py

experiments:  ## Roda os experimentos comparativos (SP + Brasil)
	$(PYTHON) run_experiments.py

test:  ## Roda a suíte de testes
	pytest tests/ -v --tb=short

coverage:  ## Roda testes com relatório de cobertura
	pytest tests/ --cov=src --cov-report=term-missing --cov-report=html
	@echo ""
	@echo "📊 Relatório HTML em htmlcov/index.html"

lint:  ## Verifica o código com ruff (se instalado)
	@which ruff > /dev/null 2>&1 && ruff check src/ tests/ app.py || echo "ruff não instalado — pip install ruff"

clean:  ## Remove arquivos temporários e caches
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	@echo "🧹 Limpeza concluída."

# Comandos "atalhos" úteis
notebook:  ## Abre o Jupyter Notebook
	jupyter notebook notebooks/otimizacao_rotas.ipynb

zip:  ## Empacota o projeto (excluindo caches)
	@rm -f tech-challenge-fase2.zip
	@zip -r tech-challenge-fase2.zip . \
		-x "*__pycache__*" ".pytest_cache/*" ".ruff_cache/*" \
		   "$(VENV)/*" "htmlcov/*" "*.egg-info/*" ".git/*"
	@ls -lh tech-challenge-fase2.zip
