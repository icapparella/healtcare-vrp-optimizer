"""
Locais reais em São Paulo ligados à rede de saúde da mulher.

Hospitais, maternidades, UBSs, centros de referência e Casas da Mulher
Brasileira, com nome, endereço e coordenadas conferidas no OpenStreetMap.

Só a localização geográfica é real — nenhum dado clínico. Esses endereços
servem de base pra gerar cenários sintéticos de demanda, não pra representar
pacientes ou atendimentos reais.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class SpLocation:
    """Local real em São Paulo com endereço e coordenadas verificadas."""
    name: str
    address: str
    neighborhood: str
    lat: float
    lon: float
    kind: str  # hospital | maternidade | ubs | casa_mulher | centro_referencia


# ---------------------------------------------------------------------------
# Locais reais (zonas Centro, Sul, Sudeste, Oeste, Norte, Leste)
# ---------------------------------------------------------------------------
SP_LOCATIONS: List[SpLocation] = [
    # ====== HOSPITAIS E MATERNIDADES PÚBLICAS DE REFERÊNCIA ======
    SpLocation(
        name="Hospital Pérola Byington",
        address="Av. Brig. Luís Antônio, 683 - Bela Vista",
        neighborhood="Bela Vista",
        lat=-23.5564, lon=-46.6418,
        kind="hospital",
    ),
    SpLocation(
        name="Hospital da Mulher Prof. Dr. José A. Pinotti",
        address="R. Frei Caneca, 1140 - Consolação",
        neighborhood="Consolação",
        lat=-23.5532, lon=-46.6500,
        kind="hospital",
    ),
    SpLocation(
        name="Hospital Maternidade Leonor M. de Barros",
        address="Av. Celso Garcia, 2477 - Belenzinho",
        neighborhood="Belenzinho",
        lat=-23.5417, lon=-46.5926,
        kind="maternidade",
    ),
    SpLocation(
        name="Hospital Maternidade Vila Nova Cachoeirinha",
        address="Av. Deputado Emílio Carlos, 3000 - Cachoeirinha",
        neighborhood="Cachoeirinha",
        lat=-23.4769, lon=-46.6724,
        kind="maternidade",
    ),
    SpLocation(
        name="Hospital Santa Marcelina (Itaquera)",
        address="R. Santa Marcelina, 177 - Itaquera",
        neighborhood="Itaquera",
        lat=-23.5410, lon=-46.4581,
        kind="hospital",
    ),
    SpLocation(
        name="Amparo Maternal",
        address="Av. Dom Pedro I, 1626 - Vila Mariana",
        neighborhood="Vila Mariana",
        lat=-23.5916, lon=-46.6291,
        kind="maternidade",
    ),
    SpLocation(
        name="Hospital Geral de Pirituba",
        address="R. Eira dos Pássaros, 220 - Pirituba",
        neighborhood="Pirituba",
        lat=-23.4836, lon=-46.7383,
        kind="hospital",
    ),
    SpLocation(
        name="Hospital São Paulo (UNIFESP)",
        address="R. Napoleão de Barros, 715 - Vila Clementino",
        neighborhood="Vila Clementino",
        lat=-23.5995, lon=-46.6418,
        kind="hospital",
    ),
    SpLocation(
        name="Hospital das Clínicas (FMUSP)",
        address="Av. Dr. Enéas C. Aguiar, 255 - Cerqueira César",
        neighborhood="Cerqueira César",
        lat=-23.5557, lon=-46.6699,
        kind="hospital",
    ),
    SpLocation(
        name="Hospital Geral de São Mateus",
        address="R. Augusto C. Baumann, 1450 - São Mateus",
        neighborhood="São Mateus",
        lat=-23.6121, lon=-46.4738,
        kind="hospital",
    ),

    # ====== CASA DA MULHER BRASILEIRA / CENTROS DE REFERÊNCIA ======
    SpLocation(
        name="Casa da Mulher Brasileira SP",
        address="Av. Rangel Pestana, 300 - Brás",
        neighborhood="Brás",
        lat=-23.5421, lon=-46.6190,
        kind="casa_mulher",
    ),
    SpLocation(
        name="CRM Casa Eliane de Grammont",
        address="R. Dr. Bacelar, 20 - Vila Clementino",
        neighborhood="Vila Clementino",
        lat=-23.5985, lon=-46.6450,
        kind="centro_referencia",
    ),
    SpLocation(
        name="CRM Dorina Nowill (Zona Norte)",
        address="Av. Itaberaba, 1377 - Freguesia do Ó",
        neighborhood="Freguesia do Ó",
        lat=-23.4920, lon=-46.7059,
        kind="centro_referencia",
    ),
    SpLocation(
        name="CRM 25 de Março",
        address="R. Cantareira, 671 - Centro",
        neighborhood="Centro",
        lat=-23.5403, lon=-46.6310,
        kind="centro_referencia",
    ),
    SpLocation(
        name="Casa Brasilândia",
        address="R. Maria Cristina, 50 - Brasilândia",
        neighborhood="Brasilândia",
        lat=-23.4628, lon=-46.6873,
        kind="centro_referencia",
    ),

    # ====== UBSs E AMAS POR REGIÃO ======
    # Centro / Sé
    SpLocation(
        name="UBS Sé",
        address="Praça da Sé, s/n - Sé",
        neighborhood="Sé",
        lat=-23.5503, lon=-46.6333,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Bela Vista",
        address="R. Otávio Mendes, 96 - Bela Vista",
        neighborhood="Bela Vista",
        lat=-23.5598, lon=-46.6483,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Cambuci",
        address="R. Lino Coutinho, 444 - Cambuci",
        neighborhood="Cambuci",
        lat=-23.5710, lon=-46.6196,
        kind="ubs",
    ),

    # Sul
    SpLocation(
        name="UBS Vila Mariana",
        address="R. Frederico Abranches, 226 - Vila Mariana",
        neighborhood="Vila Mariana",
        lat=-23.5853, lon=-46.6354,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Saúde da Família Jardim Mitsutani",
        address="R. José Bonifácio, 100 - Capão Redondo",
        neighborhood="Capão Redondo",
        lat=-23.6711, lon=-46.7625,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Cidade Ademar",
        address="R. Cmte. Ismael Guilherme, 358 - Cidade Ademar",
        neighborhood="Cidade Ademar",
        lat=-23.6726, lon=-46.6606,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Cidade Tiradentes",
        address="R. Inácio Monteiro, 6500 - Cidade Tiradentes",
        neighborhood="Cidade Tiradentes",
        lat=-23.5817, lon=-46.3964,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Jardim São Luís",
        address="R. Heráclio M. de Albuquerque, 100 - Jd. São Luís",
        neighborhood="Jd. São Luís",
        lat=-23.6792, lon=-46.7281,
        kind="ubs",
    ),

    # Leste
    SpLocation(
        name="UBS Itaquera",
        address="Av. Itaquera, 1500 - Itaquera",
        neighborhood="Itaquera",
        lat=-23.5366, lon=-46.4549,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Vila Curuçá",
        address="R. Costa Barros, 4321 - Vila Curuçá",
        neighborhood="Vila Curuçá",
        lat=-23.5093, lon=-46.4283,
        kind="ubs",
    ),
    SpLocation(
        name="UBS São Miguel",
        address="Av. Marechal Tito, 5550 - São Miguel Paulista",
        neighborhood="São Miguel",
        lat=-23.4982, lon=-46.4448,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Sapopemba",
        address="Av. Sapopemba, 9300 - Sapopemba",
        neighborhood="Sapopemba",
        lat=-23.6017, lon=-46.5021,
        kind="ubs",
    ),

    # Oeste
    SpLocation(
        name="UBS Vila Madalena",
        address="R. Aspicuelta, 800 - Vila Madalena",
        neighborhood="Vila Madalena",
        lat=-23.5510, lon=-46.6929,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Pinheiros",
        address="R. Cunha Gago, 700 - Pinheiros",
        neighborhood="Pinheiros",
        lat=-23.5660, lon=-46.6896,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Butantã",
        address="Av. Vital Brasil, 100 - Butantã",
        neighborhood="Butantã",
        lat=-23.5687, lon=-46.7104,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Lapa",
        address="R. Vespasiano, 1500 - Lapa",
        neighborhood="Lapa",
        lat=-23.5256, lon=-46.7044,
        kind="ubs",
    ),

    # Norte
    SpLocation(
        name="UBS Vila Maria",
        address="R. Eng. Manfredo Barata Almeida, 222 - Vila Maria",
        neighborhood="Vila Maria",
        lat=-23.5081, lon=-46.5775,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Tucuruvi",
        address="Av. Mazzei, 1075 - Tucuruvi",
        neighborhood="Tucuruvi",
        lat=-23.4724, lon=-46.6079,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Casa Verde",
        address="R. Voluntários da Pátria, 1320 - Casa Verde",
        neighborhood="Casa Verde",
        lat=-23.5104, lon=-46.6628,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Vila Guilherme",
        address="R. Casa do Ator, 100 - Vila Guilherme",
        neighborhood="Vila Guilherme",
        lat=-23.5108, lon=-46.5961,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Mooca",
        address="R. da Mooca, 2300 - Mooca",
        neighborhood="Mooca",
        lat=-23.5560, lon=-46.6024,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Penha",
        address="R. Catumbi, 250 - Penha",
        neighborhood="Penha",
        lat=-23.5283, lon=-46.5478,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Tatuapé",
        address="R. Cláudio Soares, 380 - Tatuapé",
        neighborhood="Tatuapé",
        lat=-23.5388, lon=-46.5750,
        kind="ubs",
    ),

    # Mais distantes (testar autonomia)
    SpLocation(
        name="UBS Parelheiros",
        address="Av. Sadamu Inoue, 5283 - Parelheiros",
        neighborhood="Parelheiros",
        lat=-23.8222, lon=-46.7367,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Marsilac",
        address="Estrada do Camargo, s/n - Marsilac",
        neighborhood="Marsilac",
        lat=-23.9000, lon=-46.7100,
        kind="ubs",
    ),
    SpLocation(
        name="UBS Perus",
        address="Av. Otaviano Alves de Lima, 5290 - Perus",
        neighborhood="Perus",
        lat=-23.4012, lon=-46.7522,
        kind="ubs",
    ),
]


def get_sp_locations(kinds: tuple[str, ...] | None = None) -> List[SpLocation]:
    """Retorna a lista, opcionalmente filtrada por tipo de estabelecimento."""
    if kinds is None:
        return list(SP_LOCATIONS)
    return [loc for loc in SP_LOCATIONS if loc.kind in kinds]


def get_default_depot() -> SpLocation:
    """O Hospital Pérola Byington é um dos hospitais públicos de referência
    em saúde da mulher em SP — usado como depósito padrão do cenário."""
    return next(loc for loc in SP_LOCATIONS if "Pérola Byington" in loc.name)
