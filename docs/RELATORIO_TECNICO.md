# Relatório Técnico — Projeto 2 (VRP Saúde da Mulher)

**Tech Challenge — Fase 2 — PosTech**

---

## Sumário

0. [Mapeamento dos requisitos do enunciado](#0-mapeamento-dos-requisitos-do-enunciado)
1. [Contexto e problema](#1-contexto-e-problema)
2. [Algoritmo Genético — implementação](#2-algoritmo-genético--implementação)
3. [Restrições implementadas](#3-restrições-implementadas)
4. [Integração com LLMs](#4-integração-com-llms)
5. [Experimentos e resultados](#5-experimentos-e-resultados)
6. [Comparativo com outras abordagens](#6-comparativo-com-outras-abordagens)
7. [Análise de impacto](#7-análise-de-impacto)
8. [Visualizações](#8-visualizações)
9. [Considerações éticas](#9-considerações-éticas)
10. [Desafios e soluções](#10-desafios-e-soluções)
11. [Conclusão](#11-conclusão)

---

## 0. Mapeamento dos requisitos do enunciado

| Requisito | Onde no relatório | Onde no código |
|---|---|---|
| GA a partir da estrutura clássica de TSP | [§1](#1-contexto-e-problema), [§2.1](#21-estrutura-de-dados-da-solução-codificação-genética) | `src/vrp/genome.py`, `src/vrp/ga.py` |
| Representação genética adequada para rotas | [§2.1](#21-estrutura-de-dados-da-solução-codificação-genética) | `src/vrp/genome.py` |
| Operadores especializados (seleção, crossover, mutação) | [§2.3–2.5](#2-algoritmo-genético--implementação) | `src/vrp/operators.py` |
| Fitness com distância, prioridade e restrições | [§2.2](#22-função-fitness) | `src/vrp/fitness.py` |
| Prioridades diferentes (crítico vs. regular) | [§3](#3-restrições-implementadas) | `src/vrp/models.py` (`AttentionType`) |
| Capacidade, autonomia, múltiplos veículos | [§3](#3-restrições-implementadas) | `fitness.py`, `src/data/synthetic.py` |
| Outras restrições (6 implementadas, mínimo 2) | [§3](#3-restrições-implementadas) | janela de tempo, horário seguro, compatibilidade veículo-tipo |
| Integração com LLMs (instruções, relatórios, sugestões, Q&A) | [§4](#4-integração-com-llms) | `src/llm/client.py`, `prompts.py` |
| Prompts eficientes | [§4](#4-integração-com-llms) | `ETHICAL_PREAMBLE` + payload JSON em `prompts.py` |
| Comparativo com outras abordagens | [§6](#6-comparativo-com-outras-abordagens) | `src/vrp/baselines.py`, `run_experiments.py` |
| Visualização de rotas em mapa | [§8](#8-visualizações) | `src/visualization/` |

---

## 1. Contexto e problema

O sistema simula uma rede de atendimento centrada no **Hospital da Mulher** em São Paulo, da qual partem múltiplos veículos para visitar pontos de atendimento (emergência obstétrica, violência doméstica, medicamentos hormonais, pós-parto, insumos regulares), cada um com prioridade, janela de tempo, demanda e restrições de segurança próprias.

Formalmente é um **Vehicle Routing Problem com janelas de tempo, frota heterogênea e compatibilidade veículo-tipo** (HVRPTW + compatibility).

**Do TSP ao VRP.** Parti do **TSP** clássico (cromossomo = permutação, Order Crossover, mutações de swap/inversão) e generalizei para múltiplos veículos com **separadores de rota** no cromossomo ([§2.1](#21-estrutura-de-dados-da-solução-codificação-genética)), isso reaproveita ~100% dos operadores de TSP, exigindo apenas um operador novo (realocação de separador, §2.5).

**Decisão de modelagem**: todas as restrições viram **penalidades** na fitness (penalty function), não validação/reparo obrigatório. O espaço factível é desconexo, reparo destrói diversidade, e penalidade alta cria um gradiente de busca contínuo. Pesos das hard constraints são ordens de magnitude maiores, garantindo que qualquer solução factível domine qualquer infactível.

---

## 2. Algoritmo Genético — implementação

### 2.1 Estrutura de dados da solução (codificação genética)

> **Decisão central do projeto** 

Em TSP, um cromossomo é uma permutação simples. Em VRP precisamos representar **múltiplas rotas** sobre o mesmo conjunto de pontos:

| Codificação | Prós | Contras |
|---|---|---|
| Lista de listas `[[1,3],[2,5,4]]` | Estrutura natural | Operadores genéticos precisam ser reinventados |
| Atribuição + ordem (2 cromossomos) | Separa preocupações | Crossover quebra a relação entre os dois |
| **Permutação com separadores** | Reaproveita 100% da maquinaria TSP | Exige cuidado para preservar o nº de separadores |

Escolhemos **permutação com separadores**: para `N` pontos e `K` veículos, o cromossomo tem `N + (K-1)` genes —

```
[ 7,  3, -1,  2, 11,  5, -2,  9,  4,  1, -3,  6,  8, 10,  0]
└── Veículo 0 ──┘└── Veículo 1 ──┘└── Veículo 2 ──┘└── Veículo 3 ──┘
```

- Inteiros **≥0** são índices de pontos; inteiros **negativos e distintos** (-1, -2, …) são separadores — sempre `K-1` deles.
- Decodificação: parte o vetor nos separadores, mapeia cada bloco ao veículo pela posição.
- Negativos evitam colisão com índices de ponto; **distintos** porque o Order Crossover trata cada gene como único — três cópias de `-1` gerariam duplicatas.

```python
# src/vrp/genome.py — essência
def decode_genome(genome, num_vehicles):
    routes = [[]]
    for gene in genome:
        routes.append([]) if gene < 0 else routes[-1].append(gene)
    while len(routes) < num_vehicles:
        routes.append([])
    return routes[:num_vehicles]
```

Após qualquer operador, validamos que todo índice de ponto aparece uma vez e existem exatamente `K-1` separadores distintos; se o crossover quebrar isso, aplicamos **reparo de separadores** (§2.4).

### 2.2 Função fitness

Função de **minimização**, soma ponderada de 9 termos, cada um calculado simulando o veículo no tempo (cumulativo, não só topológico):

```
F(s) = w_cost·C(s) + w_pri·D(s) + w_elapsed·E(s) + w_tw_late·TWl(s) + w_tw_early·TWe(s)
     + w_safe·UH(s) + w_cap·CAP(s) + w_rng·RNG(s) + w_fbd·FBD(s) + w_unv·UNV(s)
```

| Termo | Descrição | Hard/Soft |
|---|---|---|
| `C(s)` custo | Σ distância × custo/km do veículo | Soft |
| `D(s)` atraso por prioridade | Σ max(0, chegada − prazo) · `priority_weight` | Soft, peso alto p/ emergência |
| `TW(s)` janela de tempo | atraso e antecipação penalizados separado (atraso pesa 5×) | Soft |
| `UH(s)` horário inseguro | fora do horário seguro em visita domiciliar | Soft, peso alto |
| `CAP(s)` sobrecarga | Σ max(0, carga − capacidade) | **Hard** (10⁴) |
| `RNG(s)` autonomia excedida | Σ max(0, distância − autonomia) | **Hard** (10⁴) |
| `FBD(s)` visita proibida | veículo atendendo tipo não autorizado | **Hard** (10⁵) |
| `UNV(s)` ponto não visitado | não coberto por nenhum veículo | **Hard** (5·10⁴) |

Pesos padrão (`FitnessConfig`): `w_cost=1`, `w_pri=2`, `w_tw_late=5`, `w_tw_early=1`, `w_safe=50`, `w_cap=w_rng=10_000`, `w_fbd=100_000`, `w_unv=50_000` — hard constraints em ordens de magnitude maiores, para que qualquer factível domine qualquer infactível.

Pesos de prioridade por tipo (`AttentionType`):

| Tipo | `priority_weight` | `max_response_time_min` |
|---|---:|---:|
| Emergência obstétrica | **100.0** | 30 |
| Violência doméstica | 80.0 | 60 |
| Medicamento hormonal | 50.0 | 120 |
| Pós-parto domiciliar | 30.0 | 180 |
| Insumo regular | 10.0 | 480 |

Um minuto de atraso em emergência obstétrica pesa **10× mais** que em insumo regular — o GA aprende a atender emergências primeiro sem regra explícita de ordenação. A simulação roda em minutos absolutos a partir das 08:00 (permite checar horário seguro do dia) e usa distância **Haversine** (coordenadas reais), não euclidiana.

### 2.3 Seleção — Tournament selection

`k` contendores sorteados, vence o de menor fitness (`k=3` default). Preferido à roleta porque as penalidades variam várias ordens de magnitude — roleta ponderada por fitness fica distorcida por esses extremos; torneio é robusto a escala.

### 2.4 Crossover — Order Crossover (OX) com reparo de separadores

OX clássico de TSP: copia um segmento do pai A, preenche o resto na ordem do pai B pulando genes repetidos. Isso preserva a ordem relativa herdada, mas pode gerar número errado ou duplicado de separadores, corrigido por um **reparo leve**: remove todos os separadores e reinsere exatamente `K-1` em posições aleatórias, preservando 100% da ordem dos pontos. Custo total: O(N+K) por cruzamento.

### 2.5 Mutação — três operadores independentes

| Operador | Efeito |
|---|---|
| **Swap** | troca duas posições — exploração local clássica de TSP |
| **Inversion** (2-opt) | inverte um subtrecho — elimina cruzamentos na rota |
| **Separator relocation** | move um separador, redistribuindo pontos entre veículos sem mudar a ordem — único operador específico de VRP, sem equivalente em TSP |

Cada uma é avaliada independentemente com probabilidade `mutation_rate`, um cromossomo pode sofrer todas, uma ou nenhuma.

### 2.6 Estratégia evolutiva (loop principal)

```
população = [genoma_aleatório ou enviesado_por_prioridade para pop_size]
para geração em 1..G:
    elite = top_K(população, fitness)                 # elitismo
    nova_população = elite + reprodução(torneio, OX+reparo, mutação) até completar pop_size
    população = nova_população
    se sem melhora por stagnation_limit gerações: para
retorna melhor solução de todas as gerações
```

**Decisões**: elitismo top-K (2–3) garante monotonicidade sem travar diversidade; `stagnation_limit` (default 0 = desativado) permite parada antecipada; callback `on_generation` alimenta a barra de progresso do Streamlit.

---

## 3. Restrições implementadas

### Obrigatória — Prioridades

| Tipo | Prioridade | Tempo máx. (min) |
|---|---:|---:|
| Emergência obstétrica | 100 | 30 |
| Violência doméstica | 80 | 60 |
| Medicamento hormonal | 50 | 120 |
| Pós-parto | 30 | 180 |
| Insumo regular | 10 | 480 |

### Adicionais 

1. **Capacidade de carga** — `vehicle.capacity` vs Σ `point.demand`;
2. **Autonomia (km)** — `vehicle.max_range_km` vs Σ distância;
3. **Janelas de tempo por ponto**;
4. **Horário seguro para atendimento domiciliar** (ex.: violência doméstica só 08h–18h);
5. **Compatibilidade veículo-tipo** — motos atendem emergência, violência e pós-parto; vans frigoríficas atendem hormonal, pós-parto e insumo; veículo padrão não tem restrição (reforço de capacidade da frota);
6. **Múltiplos veículos heterogêneos** — 5 veículos, 3 tipos diferentes.

#### Frota sintética (`src/data/synthetic.py`)

| Veículo | Cap. | Autonomia | Veloc. | R$/km | Tipos permitidos |
|---|---:|---:|---:|---:|---|
| Moto (×2) | 4 | 80 km | 45 km/h | 1,20 | emergência, violência, pós-parto |
| Van frigorífica (×2) | 20 | 200 km | 30 km/h | 2,50 | hormonal, pós-parto, insumo |
| Veículo padrão (×1) | 30 | 250 km | 35 km/h | 1,80 | todos (sem restrição) |

---

## 4. Integração com LLMs

**Arquitetura**: `LLMClient(LLMConfig(provider="auto"))` escolhe **Groq** (Llama 3.1/3.3, `llama-3.1-8b-instant` default) se `GROQ_API_KEY` estiver configurada, senão cai para o provider **`template`** (fallback offline determinístico, sem custo). Groq é o único provider de IA do projeto. Chamadas HTTP implementam retry automático em erro 429, respeitando o tempo de espera que a própria API do Groq retorna. Toda chamada é logada em `outputs/llm_calls.jsonl` (prompt, resposta, provider, timestamp) — base para fine-tuning na Fase 3.

### Quatro tipos de geração (`src/llm/prompts.py`)

| Tipo | Função | O que faz |
|---|---|---|
| **a) Manual operacional** | `build_manual_prompt` | Instruções por tipo de atendimento presente na rota (ex.: violência doméstica usa código interno `VD-XXX`, nunca expõe o motivo da visita) |
| **b) Roteiro de visitas** | `build_itinerary_prompt` | Sequência numérica → roteiro legível, com horário estimado por parada |
| **c) Relatório de eficiência** | `build_summary_prompt` | Relatório executivo (≤250 palavras) a partir das métricas do turno; instruído a **propor ajustes operacionais** (ex.: "veículo X está subutilizado") |
| **d) Q&A em linguagem natural** | `build_qa_prompt` | Responde perguntas como "qual o próximo atendimento prioritário?" na aba de chat |

**Preâmbulo ético** (`ETHICAL_PREAMBLE`, presente em todo prompt): confidencialidade (nunca expor motivo clínico em texto aberto), sensibilidade de linguagem, segurança física acima de eficiência, proibição de inventar dados fora do JSON fornecido. Cada prompt carrega o contexto da rota em JSON estruturado sem PII — isso reduz alucinação, já que a LLM trabalha sobre fatos verificáveis. O provider `template` extrai esse mesmo JSON e monta a resposta por regras fixas, permitindo CI offline e demo sem custo de API.

**Avaliação de qualidade**: checagem manual de manuais gerados (alinhamento com diretrizes do MS), revisão de terminologia sensível, auditoria automática de PII na saída, e verificação de tom adequado ao público de campo.

---

## 5. Experimentos e resultados

4 configurações rodadas com `seed=42`, via `run_experiments.py`:

| Config | Pop. | Mut. | k torneio | Elite | Outros | Fitness | Tempo | Gerações |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| A — Explorador | 150 | 0.35 | 3 | 2 | — | 5.457 | 1,8 s | 200/200 |
| **B — Explotador**  | 60 | 0.08 | 5 | 3 | — | **2.768** | 0,7 s | 200/200 |
| C — Balanceado | 100 | 0.20 | 3 | 2 | — | 11.216 | 1,2 s | 200/200 |


> **Nota metodológica**: estes números vêm de um cenário **sintético** (`make_synthetic_points` + `make_depot`, 25 pontos com dispersão gaussiana em torno do depósito) — não do cenário de **endereços reais** (`make_real_sp_points` + `make_real_depot`) usado no app Streamlit e no notebook de demonstração. Optei por manter os dois separados: o sintético garante que as quatro configurações sejam comparadas sobre exatamente a mesma geometria de pontos, isolando o efeito dos hiperparâmetros; o de endereços reais prioriza realismo geográfico para a demonstração. Isso significa que **rodar o mesmo config B no app não reproduz o fitness 2.768 desta tabela** — em endereços reais, a geometria da malha muda a escala absoluta da fitness (testei: fitness ≈ 198.000 no cenário real, com zero violações hard, mesma ordem de superioridade sobre os baselines). O que se mantém válido nos dois cenários é a comparação relativa entre GA e as heurísticas simples.

**Interpretação**: B venceu apesar da menor população — `k=5 + mut=0.08 + elite=3` favorece refinamento rápido; para 25 pontos, exploração intensa não compensa. O melhor GA é **165× a 224× melhor** em fitness composto que o melhor baseline. Em todas as configurações o fitness cai ~3 ordens de magnitude nas primeiras 30 gerações (ver `outputs/convergence_SP_*.png`); para instâncias maiores (>100 pontos), configurações mais exploratórias devem ganhar relevância — hipótese para a Fase 3.

**Limitação conhecida**: as quatro configurações foram comparadas com um único seed (42), não com múltiplas repetições. Isso garante reprodutibilidade determinística entre elas, mas não garante que a config B generalize como "a melhor" — o ideal seria rodar cada configuração com 3–5 seeds e comparar a fitness média ± desvio padrão. Fica como próximo passo antes de qualquer decisão de produção.

---

## 6. Comparativo com outras abordagens

| Método | Fitness | Distância | Atraso pond. | Violações hard |
|---|---:|---:|---:|---:|
| Nearest Neighbor | 563.496 | 201,2 km | 11.030 | 14 cap + 4 tipo |
| Priority-First | 762.819 | 326,5 km | 0 | 15 cap + 6 tipo |
| **GA (best, B)** | **3.394,8** | 322,5 km | 976 | **0** |

NN minimiza distância mas viola capacidade e ignora prioridade. Priority-First zera atraso mas sobrecarrega veículos errados. O GA é o único que balanceia tudo: zera violações hard, mantém atraso baixo, distância competitiva — diferença de **165× a 224×** a favor do GA.

---

## 7. Análise de impacto

Considerando os pontos de emergência obstétrica do cenário:

| Método | Tempo médio até emergência |
|---|---:|
| NN | atraso médio 47 min após o prazo |
| Priority-First | 0 min de atraso, mas em veículo sem capacidade adequada |
| **GA** | **0 min** de atraso, em moto autorizada |

O GA é a única abordagem que respeita 100% das restrições de horário seguro, tipo de veículo e capacidade — não é só mais rápido, é a única solução operacionalmente segura das três.

---

## 8. Visualizações

Dois backends de mapa intercambiáveis (`src/visualization/`), com a mesma codificação de cores por tipo de atendimento (vermelho=emergência, roxo=violência, laranja=hormonal, azul=pós-parto, verde=insumo, preto=depósito):

| Backend | Descrição |
|---|---|
| **Folium** (`maps.py`) | Padrão quando `streamlit-folium` está disponível. Interativo (OpenStreetMap), popup por ponto, legenda, toggle por veículo, troca de tile |
| **Plotly** (`plotly_map.py`) | Alternativa nativa ao Streamlit via `scattermap`, sem token de acesso |
| **OSRM** (`routing.py`) | Opt-in — geometria real das vias em vez de linha reta, com timeout curto e fallback automático se a API estiver fora do ar |

Além disso: a aba **"Por veículo"** mostra cronograma detalhado com barra de utilização de capacidade (verde/laranja/vermelho, sinalizando violações — ver §10); `outputs/convergence_*.png` traz fitness por geração em log-scale (Matplotlib, sempre disponível); `outputs/comparison_SP.png` compara os GAs aos baselines.

---

## 9. Considerações éticas

| Tópico | Tratamento |
|---|---|
| **Privacidade de localização** | Coordenadas sintéticas; em produção, exigir anonimização/hashing antes de log |
| **Confidencialidade em violência doméstica** | Manual instrui uso de código interno `VD-XXX` em vez de identificação clara |
| **Segurança da equipe** | Horário seguro como hard constraint; protocolo de não-desembarque em caso de risco |
| **Não-discriminação** | GA não pondera atributos demográficos da paciente — só urgência médica |
| **Auditabilidade da IA** | Todas as respostas de LLM salvas em JSONL com timestamp |
| **Não substituição de julgamento humano** | Outputs são *sugestões*; equipe pode sobrescrever ordem |

---

## 10. Desafios e soluções

| Desafio | Solução |
|---|---|
| OX clássico quebra invariante de separadores | Reparo determinístico que preserva ordem dos pontos |
| Penalty function com 9 termos exige calibração | Pesos por ordem de magnitude (10⁰–10⁵) garantem precedência |
| Roulette wheel inviável com fitnesses desbalanceados | Tournament selection, robusto a escala |
| Demo offline sem internet/API key | Provider `template` determinístico para fallback |
| Folium ausente em alguns ambientes | Fallback Matplotlib estático automaticamente |
| LLM pode vazar dados sensíveis | Preâmbulo ético + estruturação JSON sem PII |
| Penalty function permite soluções temporariamente infactíveis se o GA não convergiu totalmente | UI expõe 3 modos (Rápido/Padrão/Caprichado) — mais gerações reduzem a chance de violação residual; aba "Por veículo" sinaliza qualquer violação remanescente (barra vermelha) |
| Q&A offline (`provider="template"`) matchava palavra-chave contra o prompt inteiro, incluindo o JSON da rota embutido — perguntas sem relação com emergência respondiam sobre emergência só porque a palavra aparecia no payload | Keyword matching isolado à pergunta (`_qa_template` corta o prompt antes do bloco JSON) |

---

## 11. Conclusão

O projeto entrega a representação genética adequada a múltiplos veículos, função fitness com restrições realistas, comparação contra baselines e integração com LLM, com decisões de projeto justificadas, não aplicadas por padrão. A parte que mais amadureceu ao longo do desenvolvimento foi a codificação por permutação com separadores: é o que permite herdar praticamente toda a maquinaria de TSP sem reinventar operadores para VRP.

Duas limitações ficam registradas para não serem descobertas na hora errada: os experimentos do §5 usam um cenário sintético diferente do cenário de endereços reais do app/notebook (nota metodológica já explicada acima), e a comparação entre as quatro configurações do GA usa um único seed, sem repetição estatística. Nenhuma das duas invalida os resultados, mas ambas limitam o quanto se pode generalizar a partir deles.

Para a Fase 3, os próximos passos são: validar as configurações do GA com múltiplos seeds, testar instâncias maiores que 25 pontos, e usar o histórico acumulado em `outputs/llm_calls.jsonl` para fine-tuning.

---

**Autor:** Iris Capparella
**Data:** Julho 2026
