"""
Roteamento por ruas reais via OSRM (Open Source Routing Machine).

Usamos a instância pública do OSRM (router.project-osrm.org) pra pegar a
geometria real da rota entre pontos, seguindo o sistema viário em vez de
linha reta.

Essa instância pública não tem SLA e pede uso moderado (~1 req/s) — serve
bem pra demo, mas em produção o certo seria hospedar uma instância própria.
Por isso `get_route_geometry` é opt-in (desligado por padrão), com timeout
curto e fallback automático pra linha reta se der erro, timeout ou faltar
rede.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

# Endpoint público (HTTP). Pode ser sobrescrito por uma instância privada.
OSRM_PUBLIC_BASE = "https://router.project-osrm.org"


def get_route_geometry(
    coords: List[Tuple[float, float]],
    use_osrm: bool = False,
    base_url: str = OSRM_PUBLIC_BASE,
    profile: str = "driving",
    timeout: float = 5.0,
) -> List[Tuple[float, float]]:
    """
    Retorna a polilinha (lista de (lat, lon)) que percorre os waypoints.

    Args:
        coords: lista de (lat, lon) na ordem desejada de visita.
                Inclua depósito no início e no fim se quiser o retorno.
        use_osrm: se True, chama a API OSRM. Se False ou em caso de erro,
                  retorna a lista original (linhas retas entre os pontos).
        base_url: endpoint OSRM. Default = instância pública.
        profile: 'driving', 'walking' ou 'cycling'. Default 'driving'.
        timeout: timeout HTTP em segundos.

    Returns:
        Lista de (lat, lon). Se use_osrm e a chamada funcionar, contém
        muito mais pontos que a entrada (seguindo as ruas). Caso contrário,
        retorna exatamente os coords de entrada.
    """
    if not use_osrm or len(coords) < 2:
        return list(coords)

    try:
        import urllib.parse
        import urllib.request
        import json
    except ImportError:  # pragma: no cover
        return list(coords)

    # OSRM espera "lon,lat" separados por ";"
    coord_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in coords)
    url = (
        f"{base_url}/route/v1/{profile}/{coord_str}"
        f"?overview=full&geometries=geojson"
    )

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "vrp-saude-mulher/1.0 (academic project)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 — qualquer erro vira fallback
        logger.warning(
            "OSRM falhou (%s). Caindo para linha reta.", exc.__class__.__name__,
        )
        return list(coords)

    if data.get("code") != "Ok" or not data.get("routes"):
        logger.warning("OSRM resposta sem rota válida: %s", data.get("code"))
        return list(coords)

    # GeoJSON usa [lon, lat]; convertemos para (lat, lon)
    geometry = data["routes"][0]["geometry"]["coordinates"]
    return [(lat, lon) for lon, lat in geometry]


def get_route_distance_km(
    coords: List[Tuple[float, float]],
    use_osrm: bool = False,
    base_url: str = OSRM_PUBLIC_BASE,
    profile: str = "driving",
    timeout: float = 5.0,
) -> float | None:
    """
    Retorna a distância real (em km) percorrida pela rota OSRM.

    Útil para corrigir distância de viagem na matriz: hoje usamos Haversine
    (linha reta), mas as ruas reais são mais longas em ~25-40%.

    Returns:
        Distância em km, ou None em caso de falha.
    """
    if not use_osrm or len(coords) < 2:
        return None

    try:
        import urllib.parse
        import urllib.request
        import json
    except ImportError:  # pragma: no cover
        return None

    coord_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in coords)
    url = (
        f"{base_url}/route/v1/{profile}/{coord_str}"
        f"?overview=false"
    )

    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "vrp-saude-mulher/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None

    if data.get("code") != "Ok" or not data.get("routes"):
        return None

    return data["routes"][0]["distance"] / 1000.0  # metros → km
