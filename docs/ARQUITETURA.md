# Arquitetura do Projeto

Este documento descreve a arquitetura de software do sistema de otimização de rotas para atendimento à saúde da mulher.
---

## 1. Arquitetura de Software

### 1.1 Visão geral
V
Quatro camadas com responsabilidades separadas: dados de entrada, núcleo de otimização, visualização e IA de apoio. A interface Streamlit orquestra as quatro.

```
+------------------+     +------------------+     +------------------+
|      DATA        |     |       VRP        |     |   VISUALIZATION  |
| (cenário/frota)   |---->| (algoritmo       |---->|  (mapas e        |
|                   |     |  genético)       |     |   gráficos)      |
+------------------+     +------------------+     +------------------+
                                  |
                                  v
                          +------------------+
                          |       LLM        |
                          |  (manual, relat., |
                          |   Q&A)            |
                          +------------------+
                                  ^
                                  |
                          +------------------+
                          |     app.py       |
                          |   (Streamlit)    |
                          +------------------+
```

### 1.2 Camadas

| Camada | Diretório | Responsabilidade |
|---|---|---|
| **VRP** | `src/vrp/` | Codificação genética, operadores, fitness, loop evolutivo, baselines de comparação |
| **Data** | `src/data/` | Geração do cenário (pontos de atendimento, frota) — São Paulo, com endereços reais |
| **LLM** | `src/llm/` | Cliente unificado de IA, prompts, fallback offline |
| **Visualization** | `src/visualization/` | Mapas (Folium/Plotly/Google Maps), roteamento por ruas reais, gráficos de convergência |
| **UI** | `app.py` | Interface Streamlit — ponto de entrada único da aplicação |

### 1.3 Estrutura de pastas

```
.
|-- app.py                        # Interface Streamlit — ponto de entrada
|-- run_experiments.py            # Script standalone: roda GA x baselines e salva outputs/
|-- pyproject.toml                # Dependências (Poetry)
|-- requirements.txt              # Dependências (pip, alternativa ao Poetry)
|-- Makefile                      # make setup / app / test / experiments
|
|-- src/
|   |-- vrp/                          # Núcleo do algoritmo genético
|   |   |-- models.py                 # AttentionType, DeliveryPoint, Vehicle, Route, VRPSolution
|   |   |-- genome.py                 # Codificação: permutação + separadores de rota
|   |   |-- operators.py              # Seleção (torneio), crossover (OX), 3 mutações
|   |   |-- fitness.py                # Função fitness multi-objetivo (8 termos)
|   |   |-- ga.py                     # Loop evolutivo principal (run_ga)
|   |   `-- baselines.py              # Nearest Neighbor e Priority-First, para comparação
|   |
|   |-- data/                         # Geração de cenário
|   |   |-- synthetic.py              # Cenário SP: pontos + frota sintética
|   |   `-- sp_real_locations.py      # Base de endereços reais de SP (hospitais, UBSs...)
|   |
|   |-- llm/                          # Integração com IA
|   |   |-- client.py                 # LLMClient — resolve provider e chama a API
|   |   |-- prompts.py                # 4 prompts (manual, roteiro, relatório, Q&A) + preâmbulo ético
|   |   `-- templates.py              # Fallback determinístico (sem custo, sem internet)
|   |
|   `-- visualization/                # Mapas e gráficos
|       |-- maps.py                   # Folium (mapa interativo) + Matplotlib (convergência, fallback estático)
|       |-- plotly_map.py             # Mapa Plotly nativo do Streamlit (sem token)
|       `-- routing.py                # Geometria de rota real via OSRM
|
|-- tests/                        # pytest — cobre genoma, operadores, fitness, GA, LLM, mapas
|-- notebooks/
|   `-- otimizacao_rotas.ipynb    # Pipeline ponta-a-ponta executável fora do Streamlit
|-- docs/
|   |-- RELATORIO_TECNICO.md      # Decisões de projeto e experimentos, em detalhe
|   `-- ARQUITETURA.md            # Este documento
`-- outputs/                      # Gerado por run_experiments.py: gráficos, mapas, JSON de resultados
```

### 1.4 Núcleo VRP — algoritmo genético

```
+-------------------+
|      ga.py        |  <-- run_ga(): orquestra o loop evolutivo
+-------------------+
         |
         v
+-------------------+
|   operators.py    |  <-- operadores genéticos
+-------------------+
    |    |    |
    v    v    v
 Torneio  OX   Mutações
          (+ reparo)  (swap, inversão, realocação de separador)
         |
         v
+-------------------+
|    fitness.py     |  <-- avalia cada indivíduo (8 termos ponderados)
+-------------------+
```

| Arquivo | Contém |
|---|---|
| `genome.py` | `Genome`, `make_random_genome`, `make_priority_biased_genome` — a estrutura de dados da solução |
| `operators.py` | `tournament_select`, `order_crossover`, `swap_mutation`, `inversion_mutation`, `separator_relocation_mutation` |
| `fitness.py` | `FitnessConfig`, `evaluate_solution` — custo, atraso por prioridade, janela de tempo, capacidade, autonomia, tipo permitido |
| `ga.py` | `GAConfig`, `run_ga` — população, elitismo, parada por estagnação, callback de progresso |
| `baselines.py` | `nearest_neighbor_solution`, `priority_first_solution` — usados só para comparação no relatório |

### 1.5 Interface Streamlit

```
+-------------+     +--------------------+     +-------------------+
|   Sidebar   |---->|  _run_optimization |---->|   Abas de saída    |
| (parâmetros,|     |  (roda o GA e      |     |  Mapa / Por veículo |
|  chave LLM) |     |   guarda em        |     |  / Documentos (LLM) |
|             |     |   session_state)   |     |  / Q&A              |
+-------------+     +--------------------+     +-------------------+
```

Tudo roda num único arquivo, `app.py` — não há módulos separados de view porque o projeto é pequeno o suficiente pra isso não virar um problema.

### 1.6 Integração com LLM

```
        src/llm/client.py
        LLMClient(provider="auto")
              |
       +------+------+
       |             |
       v             v
     groq         template
  (único provider  (offline,
   de IA — sem      determinístico,
   SDK, free tier,   sem custo)
   retry em 429)
```

**Resolução em `provider="auto"`:** usa Groq se `GROQ_API_KEY` estiver configurada no ambiente, senão cai pro Template. Groq é o único provider de IA do projeto — já testamos Gemini, OpenAI e Anthropic durante o desenvolvimento, mas tiramos os três do código: Gemini vinha descontinuando modelo sem aviso, e manter três SDKs opcionais só pra cobrir "alternativas" não compensava a complexidade extra.

| Arquivo | Função |
|---|---|
| `client.py` | `LLMClient.generate()` — ponto único de entrada, chama Groq ou cai pro fallback offline |
| `prompts.py` | monta os 4 prompts (manual, roteiro, relatório, Q&A), sempre com o preâmbulo ético e o payload da rota em JSON |
| `templates.py` | gera as mesmas 4 respostas sem chamar API nenhuma — usado em CI e em demos offline |

### 1.7 Visualização

Três formas de desenhar o mapa, escolhidas conforme o que está instalado / configurado — não é redundância, é fallback em cascata:

```
build_folium_map()  ---- padrão, interativo, sem configuração
       |
       v (se streamlit-folium não estiver instalado)
PNG estático (Matplotlib)  ---- sempre funciona, é o fallback final

build_plotly_map()  ---- alternativa nativa ao Streamlit, sem token
```

Independente do backend escolhido, as rotas passam por `routing.py::get_route_geometry()` antes de desenhar — ele busca a geometria real das ruas via OSRM e cai para linha reta automaticamente se a API estiver fora do ar.

### 1.8 Fluxo de dados principal

```
1. Operador escolhe cenário e modo de otimização na sidebar
                    |
                    v
2. src/data/ gera pontos de atendimento + frota
                    |
                    v
3. src/vrp/ga.py roda o algoritmo genético até convergir
                    |
                    v
4. src/visualization/ desenha o mapa e o gráfico de convergência
                    |
                    v
5. Operador pede manual/relatório/pergunta na aba de Documentos ou Q&A
                    |
                    v
6. src/llm/ gera a resposta (via API ou fallback offline) e loga em outputs/llm_calls.jsonl
```

---

## 2. Testes

### 2.1 Estrutura

```
tests/
|-- conftest.py                        # fixtures compartilhadas
|-- test_genome.py                     # codificação e decodificação
|-- test_operators.py                  # seleção, crossover, mutações
|-- test_fitness.py                    # cada termo da função fitness
|-- test_ga_integration.py             # loop completo, ponta a ponta
|-- test_llm_template.py               # provider offline
|-- test_templates_extra.py            # branches extras do fallback offline (Q&A, protocolos, JSON malformado)
|-- test_prompts.py                    # os 4 prompts (manual, roteiro, relatório, Q&A)
|-- test_groq_and_plotly.py            # Groq (retry/erros/log), mapa Plotly
|-- test_maps.py                       # mapa Folium + fallback estático (matplotlib)
|-- test_real_addresses_and_fleet.py   # base de endereços reais de SP + roteamento OSRM
`-- test_new_features.py               # parada por estagnação, viés de prioridade, pesos de janela, baseline Priority-First
```

Não há separação unit/integration porque nada aqui depende de rede por padrão — os testes de LLM usam mocks de `urllib.request`, não chamadas reais.

### 2.2 Comandos

```bash
pytest tests/ -v          # roda tudo
pytest tests/ --cov=src   # com cobertura
make coverage              
```

### 2.3 Cobertura (medida em 22/07/2026)

**87 testes, 100% passando, 96% de cobertura de linha em `src/`** (`pytest --cov=src --cov-report=term-missing`):

| Módulo | Cobertura | Observação |
|---|---:|---|
| `vrp/fitness.py`, `llm/client.py` | 100% | todos os 9 termos da fitness e os 2 providers (Groq + template), incluindo retry/erros HTTP e log JSONL |
| `vrp/models.py`, `vrp/genome.py` | 96% | ramos principais cobertos; falta borda de validação |
| `visualization/maps.py` | 99% | Folium (com/sem OSRM) e fallback estático matplotlib, ambos ponta a ponta |
| `vrp/ga.py` | 95% | loop evolutivo completo, parada por estagnação |
| `llm/prompts.py` | 98% | os 4 prompts (manual, roteiro, relatório, Q&A), com/sem janela de tempo e horário seguro |
| `llm/templates.py` | 94% | fallback determinístico — os 5 protocolos do manual, os 6 ramos do Q&A, JSON malformado |
| `visualization/routing.py` | 98% | integração OSRM — sucesso, sem rota, timeout e sem rede, para geometria e distância |
| `vrp/baselines.py` | 93% | Nearest Neighbor e Priority-First |
| `vrp/operators.py` | 98% | seleção, crossover, 3 mutações |
| `visualization/plotly_map.py` | 85% | mapa nativo do Streamlit |
| **Total** | **96%** | 1079 statements, 43 não cobertos |

O núcleo do algoritmo genético (`vrp/`) e a integração com LLM (`llm/`) estão praticamente 100% cobertos, por serem a parte mais crítica do sistema. O que resta não coberto é majoritariamente código defensivo difícil de forçar em teste (ex.: `if not progressed: break` em `baselines.py`, que é uma rede de segurança que nunca deveria disparar) ou variações menores de conteúdo sem valor adicional de teste.

---

## 3. Desenvolvimento local

```bash
make setup      # cria o ambiente virtual
make install    # instala dependências
make app        # sobe o Streamlit
make experiments  # roda GA x baselines, gera outputs/
make test       # roda a suíte de testes
make clean      # limpa __pycache__, .pytest_cache etc.
```

Veja `make help` para a lista completa.

---

## 4. Diagrama complementar

Visão consolidada de dependências entre módulos (útil pra navegar o código; para o funcionamento interno do GA, ver o relatório técnico):

```mermaid
flowchart TB
    subgraph UI["app.py"]
        APP[Streamlit]
    end

    subgraph VRP["src/vrp"]
        GENOME[genome.py]
        OPS[operators.py]
        FIT[fitness.py]
        GA[ga.py]
        BASE[baselines.py]
    end

    subgraph DATA["src/data"]
        SYN[synthetic.py]
        SPR[sp_real_locations.py]
    end

    subgraph LLM["src/llm"]
        CLIENT[client.py]
        PROMPTS[prompts.py]
        TPL[templates.py]
    end

    subgraph VIS["src/visualization"]
        MAPS[maps.py]
        PLOT[plotly_map.py]
        ROUTE[routing.py]
    end

    subgraph EXT["Externo"]
        GROQ[Groq]
        OSRMAPI[OSRM]
    end

    APP --> SYN
    APP --> GA
    APP --> CLIENT
    APP --> MAPS
    APP --> PLOT

    GA --> GENOME
    GA --> OPS
    GA --> FIT
    BASE --> FIT

    CLIENT --> PROMPTS
    CLIENT --> TPL
    CLIENT -.único provider.-> GROQ

    MAPS --> ROUTE
    PLOT --> ROUTE
    ROUTE -.opcional.-> OSRMAPI

    style VRP fill:#e8f5e9,stroke:#43a047
    style LLM fill:#fff3e0,stroke:#fb8c00
    style UI fill:#e3f2fd,stroke:#1976d2
    style VIS fill:#f3e5f5,stroke:#8e24aa
```
