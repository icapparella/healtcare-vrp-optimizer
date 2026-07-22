# VRP Saúde da Mulher — Otimização de Rotas com Algoritmo Genético + LLM

Sistema de **Vehicle Routing Problem (VRP)** que usa **Algoritmo Genético** para roteirizar uma frota heterogênea de veículos entre pontos de atendimento à saúde da mulher (emergência obstétrica, violência doméstica, medicamentos hormonais, pós-parto, insumos), respeitando prioridade, capacidade, autonomia, janelas de tempo e compatibilidade veículo-tipo. Integra uma **LLM** (Groq/Llama) para gerar manual operacional, roteiro de motorista, relatório de eficiência e Q&A sobre a rota.


![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![Streamlit](https://img.shields.io/badge/streamlit-1.28%2B-red.svg) ![Tests](https://img.shields.io/badge/tests-87%20passing-brightgreen.svg) ![Coverage](https://img.shields.io/badge/coverage-96%25-brightgreen.svg) ![License](https://img.shields.io/badge/license-academic-lightgrey.svg)

---

## Requisitos

- **Python 3.10+**
- **Poetry** (recomendado) ou `pip` + `venv`
- Sem banco de dados — todo o estado roda em memória por sessão
- **Chave da API do Groq** — opcional. Sem ela, o sistema usa um provider `template` offline e determinístico. Gratuita em [console.groq.com/keys](https://console.groq.com/keys)

---

## Instalação

```bash
git clone https://github.com/icapparella/healtcare-vrp-optimizer.git
cd healtcare-vrp-optimizer
```

**Poetry (recomendado):**

```bash
poetry install
poetry shell
```

**venv + pip:**

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Configuração

Nenhuma variável é obrigatória para rodar o app — sem elas, o sistema cai em fallbacks seguros (LLM offline, mapa OpenStreetMap). Não há arquivo `.env.example` no repositório; as chaves podem ser exportadas no shell, informadas via `st.secrets` (Streamlit) ou coladas diretamente na sidebar do app.

| Variável | Obrigatória | Descrição |
|---|---|---|
| `GROQ_API_KEY` | Não | Habilita respostas de IA reais (Groq/Llama). Sem ela, usa o provider `template` (offline, sem custo) |

```bash
export GROQ_API_KEY="gsk_..."     # Windows (PowerShell): $env:GROQ_API_KEY="gsk_..."
```

---

## Como usar

```bash
streamlit run app.py
# ou: make app
```

O app abre em `http://localhost:8501`. Fluxo básico:

1. Na sidebar, ajuste o **tamanho da operação** (quantidade de atendimentos) e a **frota** (motos, vans frigoríficas, veículo padrão).
2. Escolha o **modo de otimização** (Rápido / Padrão / Caprichado) e clique em **"▶️ Otimizar rotas"**.
3. Acompanhe o progresso do algoritmo genético em tempo real e explore as abas de resultado: **Resumo**, **Mapa**, **Por veículo**, **Manual**, **Roteiro**, **Relatório**, **Pergunte** (chat) e **Detalhes técnicos**.

Outros comandos úteis:

```bash
make experiments   # roda GA × baselines no cenário de São Paulo, gera outputs/
make notebook       # abre o notebook de demonstração ponta a ponta
```

---

## Estrutura do Projeto

```
healtcare-vrp-optimizer/
├── app.py                        # Interface Streamlit — ponto de entrada
├── run_experiments.py            # Script standalone: GA × baselines, gera outputs/
├── pyproject.toml                # Dependências (Poetry)
├── requirements.txt              # Dependências (pip)
├── Makefile                      # make setup / app / test / experiments / coverage / lint
│
├── src/
│   ├── vrp/                      # Núcleo do algoritmo genético
│   │   ├── models.py             # AttentionType, DeliveryPoint, Vehicle, Route, VRPSolution
│   │   ├── genome.py             # Codificação: permutação + separadores de rota
│   │   ├── operators.py          # Seleção (torneio), crossover (OX), 3 mutações
│   │   ├── fitness.py            # Função fitness multi-objetivo (9 termos ponderados)
│   │   ├── ga.py                 # Loop evolutivo principal (GAConfig, run_ga)
│   │   └── baselines.py          # Nearest Neighbor e Priority-First (comparação)
│   │
│   ├── data/                     # Geração de cenário
│   │   ├── synthetic.py          # Cenário SP: pontos sintéticos/reais + frota
│   │   └── sp_real_locations.py  # Base de endereços reais de SP (hospitais, UBSs...)
│   │
│   ├── llm/                      # Integração com IA
│   │   ├── client.py             # LLMClient — resolve provider e chama a API
│   │   ├── prompts.py            # 4 prompts (manual, roteiro, relatório, Q&A) + preâmbulo ético
│   │   └── templates.py          # Fallback determinístico (sem custo, sem internet)
│   │
│   └── visualization/            # Mapas e gráficos
│       ├── maps.py                # Folium (interativo) + Matplotlib (convergência/fallback)
│       ├── plotly_map.py          # Mapa Plotly nativo do Streamlit
│       └── routing.py             # Geometria de rota real via OSRM
│
├── tests/                        # pytest — genoma, operadores, fitness, GA, LLM, mapas
├── notebooks/
│   └── otimizacao_rotas.ipynb    # Pipeline ponta a ponta executável fora do Streamlit
├── docs/
│   ├── RELATORIO_TECNICO.md      # Decisões de projeto, experimentos, ética
│   └── ARQUITETURA.md            # Estrutura de pastas, camadas, diagramas
└── outputs/                      # Gerado por run_experiments.py / app.py: gráficos, mapas, JSON, logs de LLM
```

---

## Testes

```bash
pytest tests/ -v                                          # completo
pytest tests/ --cov=src --cov-report=term-missing         # com cobertura no terminal
make coverage                                             # cobertura + relatório HTML em htmlcov/
```
