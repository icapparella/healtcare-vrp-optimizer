"""
Operadores genéticos pro VRP com separadores.

Seleção por torneio (k=3 por padrão): sorteia k indivíduos e fica com o
melhor. Preferivel torneio a roleta porque a fitness aqui varia de escala, 
de centenas a milhões, por causa das penalidades — e roleta
ponderada por fitness fica toda distorcida por esses extremos. Torneio não
olha pra isso.

Crossover é Order Crossover clássico, aplicado na sequência inteira
(pontos + separadores). OX preserva a ordem relativa dos genes, então o
filho herda boa parte da "opinião" dos pais sobre qual ponto vem antes de
qual. Como o corte pode bagunçar a contagem de separadores, tem um passo de
reparo depois garantindo que sobrem exatamente `num_vehicles - 1`.

Mutação tem três variantes independentes: swap (troca dois genes),
inversão (inverte um trecho — clássico de TSP) e realocação de separador
(move um separador de lugar, redistribuindo pontos entre veículos). As duas
primeiras vêm direto do TSP; a terceira é a que dá ao GA alguma chance de
rebalancear carga entre veículos — sem ela, dificilmente ele descobriria
esse movimento sozinho.
"""

from __future__ import annotations

import random
from typing import List, Tuple

from .genome import Genome, is_separator, make_separators


# --- SELEÇÃO ---------------------------------------------------------------

def tournament_select(
    population: List[Genome],
    fitnesses: List[float],
    k: int,
    rng: random.Random,
) -> Genome:
    """Torneio de tamanho k. Retorna o indivíduo de menor fitness (minimização)."""
    contenders = rng.sample(range(len(population)), k)
    best = min(contenders, key=lambda i: fitnesses[i])
    return population[best]


# --- CROSSOVER -------------------------------------------------------------

def _ox_on_sequence(p1: List[int], p2: List[int], rng: random.Random) -> List[int]:
    """
    Order Crossover (OX) genérico sobre duas listas que são permutações
    do mesmo conjunto de elementos.

    1. Sorteia um intervalo [a, b] no pai 1 e copia esse pedaço para o filho.
    2. Preenche as posições restantes com os elementos do pai 2 na ordem
       em que aparecem, pulando os que já estão no filho.
    """
    size = len(p1)
    a, b = sorted(rng.sample(range(size), 2))
    child: List[int] = [None] * size  # type: ignore
    # Copia o segmento do pai 1
    segment = p1[a:b + 1]
    child[a:b + 1] = segment
    segment_set = set(segment)
    # Preenche o resto com elementos do pai 2 na ordem
    fill = [g for g in p2 if g not in segment_set]
    j = 0
    for i in range(size):
        if child[i] is None:
            child[i] = fill[j]
            j += 1
    return child  # type: ignore


def _repair_separators(genes: List[int], num_vehicles: int, rng: random.Random) -> List[int]:
    """
    Depois do OX o filho pode sair com o número errado de separadores —
    o OX trata -1, -2... como genes distintos como qualquer outro, então
    corte e preenchimento podem duplicar um e perder outro.

    Reparo simples: tira todos os separadores que sobraram e reinsere
    exatamente `num_vehicles - 1` em posições aleatórias. Adiciona um
    pouco de ruído extra, mas garante um cromossomo válido.
    """
    points_only = [g for g in genes if not is_separator(g)]
    separators = make_separators(num_vehicles)
    for sep in separators:
        pos = rng.randrange(len(points_only) + 1)
        points_only.insert(pos, sep)
    return points_only


def order_crossover(parent1: Genome, parent2: Genome, rng: random.Random) -> Tuple[Genome, Genome]:
    """OX com reparo de separadores. Retorna dois filhos."""
    # Trabalhamos só sobre os pontos (sem separadores) — assim os filhos
    # respeitam a invariante "cada ponto aparece exatamente uma vez".
    p1 = parent1.point_ids()
    p2 = parent2.point_ids()
    c1 = _ox_on_sequence(p1, p2, rng)
    c2 = _ox_on_sequence(p2, p1, rng)
    nv = parent1.num_vehicles
    return (
        Genome(genes=_repair_separators(c1, nv, rng), num_vehicles=nv),
        Genome(genes=_repair_separators(c2, nv, rng), num_vehicles=nv),
    )


# --- MUTAÇÃO ---------------------------------------------------------------

def swap_mutation(genome: Genome, rng: random.Random) -> Genome:
    """Troca dois genes de posição (qualquer tipo: ponto ou separador)."""
    genes = list(genome.genes)
    if len(genes) >= 2:
        i, j = rng.sample(range(len(genes)), 2)
        genes[i], genes[j] = genes[j], genes[i]
    return Genome(genes=genes, num_vehicles=genome.num_vehicles)


def inversion_mutation(genome: Genome, rng: random.Random) -> Genome:
    """Inverte um subtrecho da sequência. Clássico para TSP."""
    genes = list(genome.genes)
    if len(genes) >= 2:
        a, b = sorted(rng.sample(range(len(genes)), 2))
        genes[a:b + 1] = list(reversed(genes[a:b + 1]))
    return Genome(genes=genes, num_vehicles=genome.num_vehicles)


def separator_relocation_mutation(genome: Genome, rng: random.Random) -> Genome:
    """
    Move um separador para uma nova posição aleatória.

    Re-balanceia a distribuição de pontos entre veículos.
    """
    genes = list(genome.genes)
    sep_positions = [i for i, g in enumerate(genes) if is_separator(g)]
    if not sep_positions:
        return Genome(genes=genes, num_vehicles=genome.num_vehicles)
    pos = rng.choice(sep_positions)
    sep_value = genes.pop(pos)
    new_pos = rng.randrange(len(genes) + 1)
    genes.insert(new_pos, sep_value)
    return Genome(genes=genes, num_vehicles=genome.num_vehicles)


def mutate(genome: Genome, mutation_rate: float, rng: random.Random) -> Genome:
    """
    Roda os três tipos de mutação, cada um com probabilidade `mutation_rate`
    independente entre si, funciona melhor do que sortear só um por geração,
    já que cada mutação explora uma vizinhança diferente do espaço de busca.
    """
    if rng.random() < mutation_rate:
        genome = swap_mutation(genome, rng)
    if rng.random() < mutation_rate:
        genome = inversion_mutation(genome, rng)
    if rng.random() < mutation_rate:
        genome = separator_relocation_mutation(genome, rng)
    return genome
