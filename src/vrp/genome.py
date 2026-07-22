r"""
Representação genética do VRP: permutação com separadores.

Um cromossomo é uma lista de inteiros. Valores >= 0 são IDs de pontos de
atendimento; valores negativos marcam a troca de veículo.

Exemplo, 8 pontos (IDs 0..7) e 3 veículos:

    [3, 1, 5, -1, 0, 7, -2, 2, 4, 6]
    veículo 0 -> pontos 3, 1, 5  
    veículo 1 -> pontos 0, 7     
    veículo 2 -> pontos 2, 4, 6  

No fundo é uma permutação de TSP com uns marcadores extras, o que deixa
reaproveitar o Order Crossover quase sem adaptação e não fixa quantos
pontos cada veículo recebe (o GA pode até deixar uma rota vazia se sobrar
capacidade nos outros). O mapeamento separador → veículo é por posição
(1º bloco = veículo 0, 2º = veículo 1...), então não precisa guardar
metadado nenhum sobre qual separador pertence a qual veículo.

Lista de listas (crossover complica) e atribuição direta
ponto→veículo (perde a ordem de visita, que é o core do problema). 
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .models import Route, VRPSolution


# Separadores são inteiros negativos: -1, -2, ..., -(num_vehicles - 1)
def make_separators(num_vehicles: int) -> List[int]:
    """Retorna a lista de separadores para `num_vehicles` veículos."""
    return [-i for i in range(1, num_vehicles)]


def is_separator(gene: int) -> bool:
    return gene < 0


@dataclass
class Genome:
    """
    Cromossomo: lista de IDs de pontos + separadores.

    Invariantes:
      - Cada ID de ponto aparece exatamente uma vez.
      - O número de separadores é num_vehicles - 1.
    """

    genes: List[int]
    num_vehicles: int

    def decode(self) -> VRPSolution:
        """
        Converte o cromossomo em uma VRPSolution (lista de rotas por veículo).

        Veículos sem nenhum ponto têm rota vazia, mas continuam na lista
        — assim a indexação `routes[vehicle_id]` permanece consistente.
        """
        routes: List[Route] = [Route(vehicle_id=v) for v in range(self.num_vehicles)]
        current_vehicle = 0
        for gene in self.genes:
            if is_separator(gene):
                current_vehicle += 1
                # separador sobrando não deveria acontecer, mas se acontecer
                # só empurra pro último veículo em vez de estourar o índice
                if current_vehicle >= self.num_vehicles:
                    current_vehicle = self.num_vehicles - 1
            else:
                routes[current_vehicle].point_ids.append(gene)
        return VRPSolution(routes=routes)

    def point_ids(self) -> List[int]:
        return [g for g in self.genes if not is_separator(g)]

    def __len__(self) -> int:
        return len(self.genes)


def make_random_genome(num_points: int, num_vehicles: int, rng) -> Genome:
    """
    Gera um cromossomo aleatório válido.

    Embaralha todos os IDs de pontos, depois insere os separadores em
    posições aleatórias dentro da lista.
    """
    ids = list(range(num_points))
    rng.shuffle(ids)
    separators = make_separators(num_vehicles)
    # Insere cada separador em uma posição aleatória
    for sep in separators:
        pos = rng.randrange(len(ids) + 1)
        ids.insert(pos, sep)
    return Genome(genes=ids, num_vehicles=num_vehicles)


def make_priority_biased_genome(
    points, num_vehicles: int, rng, jitter: float = 0.15
) -> Genome:
    """
    Gera um cromossomo com pontos prioritários já perto do início.

    Se a população inicial já nasce tentando atender emergência primeiro,
    o GA converge mais rápido — desde que não elimine toda a
    diversidade no processo.

    Ordena por prioridade decrescente, embaralha um pouco (jitter, pra não
    gerar clones do mesmo indivíduo enviesado) e insere os separadores em
    posições aleatórias.

    Args:
        points: lista de DeliveryPoint (com attention_type).
        num_vehicles: quantos veículos.
        rng: random.Random.
        jitter: probabilidade de swap entre vizinhos (0 = totalmente ordenado).
    """
    sorted_points = sorted(
        points, key=lambda p: p.attention_type.priority_weight, reverse=True
    )
    ids = [p.id for p in sorted_points]

    for i in range(len(ids) - 1):
        if rng.random() < jitter:
            ids[i], ids[i + 1] = ids[i + 1], ids[i]

    separators = make_separators(num_vehicles)
    for sep in separators:
        pos = rng.randrange(len(ids) + 1)
        ids.insert(pos, sep)
    return Genome(genes=ids, num_vehicles=num_vehicles)
