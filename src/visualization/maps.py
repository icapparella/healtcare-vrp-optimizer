"""
Visualização das rotas otimizadas e da convergência do GA.

Duas saídas principais:

  1. map_html: mapa interativo (folium) com marcadores codificados por
     tipo de atendimento (cor = tipo, ícone = veículo) e linhas
     conectando as paradas de cada veículo.

  2. plot_convergence: gráfico matplotlib mostrando a evolução da
     fitness ao longo das gerações (média ± desvio + best).

Codificação de cores (mapa):
   - vermelho:    emergência obstétrica
   - roxo:        violência doméstica
   - laranja:     medicamento hormonal
   - azul:        pós-parto
   - verde:       insumo regular
   - preto:       depósito

Cores das ROTAS (linhas): uma por veículo (paleta categórica).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt

# folium é opcional — se não estiver instalado, usamos fallback matplotlib
try:
    import folium  # type: ignore
    _HAS_FOLIUM = True
except ImportError:  # pragma: no cover
    _HAS_FOLIUM = False

from ..vrp.ga import GAResult
from ..vrp.models import AttentionType, DeliveryPoint, Vehicle, VRPSolution


COLOR_BY_TYPE = {
    AttentionType.EMERGENCIA_OBSTETRICA: "red",
    AttentionType.VIOLENCIA_DOMESTICA: "purple",
    AttentionType.MEDICAMENTO_HORMONAL: "orange",
    AttentionType.POS_PARTO: "blue",
    AttentionType.INSUMO_REGULAR: "green",
}

# Paleta categórica para rotas (uma cor por veículo)
ROUTE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def build_folium_map(
    solution: VRPSolution,
    points_by_id: Dict[int, DeliveryPoint],
    vehicles_by_id: Dict[int, Vehicle],
    depot: DeliveryPoint,
    use_osrm: bool = False,
):
    """Constrói e retorna o objeto `folium.Map` da solução, SEM salvar em disco.

    Útil para integração com Streamlit via `streamlit-folium` (st_folium),
    que precisa do objeto Map em memória — não de um HTML pré-renderizado.

    Args:
        use_osrm: Se True, busca a geometria real das rotas (seguindo ruas)
                  via OSRM. Se False ou em caso de erro de rede, desenha
                  linhas retas entre os pontos.

    Levanta RuntimeError se folium não estiver instalado.
    """
    if not _HAS_FOLIUM:
        raise RuntimeError(
            "folium não está instalado. Instale com `pip install folium` "
            "ou use `plot_routes_on_map` que cai para o fallback estático."
        )
    return _build_folium_map(solution, points_by_id, vehicles_by_id, depot, use_osrm)


def plot_routes_on_map(
    solution: VRPSolution,
    points_by_id: Dict[int, DeliveryPoint],
    vehicles_by_id: Dict[int, Vehicle],
    depot: DeliveryPoint,
    output_path: Path,
    use_osrm: bool = False,
) -> Path:
    """Salva uma visualização da solução em disco.

    Se folium estiver disponível, gera HTML interativo. Caso contrário,
    cai para uma versão estática em PNG/HTML feita com matplotlib.

    Args:
        use_osrm: Se True, usa OSRM para geometria real (linha das ruas).
    """
    if not _HAS_FOLIUM:
        return _plot_routes_static(solution, points_by_id, vehicles_by_id, depot, output_path)
    m = _build_folium_map(solution, points_by_id, vehicles_by_id, depot, use_osrm)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))
    return output_path


def _build_folium_map(
    solution: VRPSolution,
    points_by_id: Dict[int, DeliveryPoint],
    vehicles_by_id: Dict[int, Vehicle],
    depot: DeliveryPoint,
    use_osrm: bool = False,
):
    """Construção interna do mapa folium com tiles do OpenStreetMap.

    Funciona em qualquer escala geográfica porque usa `fit_bounds` automático
    com base nas coordenadas dos pontos.

    Recursos:
      - Múltiplos tiles (OpenStreetMap + CartoDB) com `LayerControl`;
      - FeatureGroups por veículo (cada veículo pode ser ligado/desligado);
      - Popups ricos com nome, tipo, prioridade, ordem na rota;
      - Marcador especial para o depósito (estrela).
    """
    # Coordenadas iniciais: centro do depósito (será sobrescrito por fit_bounds)
    m = folium.Map(location=[depot.lat, depot.lon], zoom_start=4, tiles=None)

    # Camadas de tiles disponíveis para o usuário escolher
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", control=True).add_to(m)
    folium.TileLayer(
        "CartoDB positron",
        name="CartoDB (claro)",
        control=True,
        attr="© OpenStreetMap contributors © CARTO",
    ).add_to(m)
    folium.TileLayer(
        "CartoDB dark_matter",
        name="CartoDB (escuro)",
        control=True,
        attr="© OpenStreetMap contributors © CARTO",
    ).add_to(m)

    # ---- Depósito (sempre visível) ------------------------------------------
    depot_group = folium.FeatureGroup(name="🏥 Depósito", show=True)
    folium.Marker(
        [depot.lat, depot.lon],
        tooltip=depot.name,
        popup=folium.Popup(
            f"<b>🏥 {depot.name}</b><br>"
            f"Lat: {depot.lat:.4f}, Lon: {depot.lon:.4f}",
            max_width=300,
        ),
        icon=folium.Icon(color="black", icon="star", prefix="fa"),
    ).add_to(depot_group)
    depot_group.add_to(m)

    # ---- Coleta todas as coordenadas para fit_bounds ------------------------
    all_lats: List[float] = [depot.lat]
    all_lons: List[float] = [depot.lon]

    # ---- Um FeatureGroup por veículo (toggle individual) --------------------
    for ri, route in enumerate(solution.routes):
        if not route.point_ids:
            continue
        vehicle = vehicles_by_id[route.vehicle_id]
        color = ROUTE_COLORS[ri % len(ROUTE_COLORS)]

        group = folium.FeatureGroup(
            name=f"🚚 V{vehicle.id} — {vehicle.kind} ({len(route.point_ids)} paradas)",
            show=True,
        )

        # Linha conectando: depósito -> pontos -> depósito
        coords = [(depot.lat, depot.lon)]
        for pid in route.point_ids:
            pt = points_by_id[pid]
            coords.append((pt.lat, pt.lon))
            all_lats.append(pt.lat)
            all_lons.append(pt.lon)
        coords.append((depot.lat, depot.lon))

        # Geometria da linha: real (OSRM) ou direta entre os pontos
        polyline_coords = coords
        if use_osrm:
            from .routing import get_route_geometry
            polyline_coords = get_route_geometry(coords, use_osrm=True)

        folium.PolyLine(
            polyline_coords,
            color=color,
            weight=4 if use_osrm else 3,
            opacity=0.80,
            tooltip=f"V{vehicle.id} — {vehicle.kind}"
                    + (" (rota real)" if use_osrm and len(polyline_coords) > len(coords) else ""),
        ).add_to(group)

        # Marcadores dos pontos
        for i, pid in enumerate(route.point_ids, 1):
            pt = points_by_id[pid]
            tw_str = ""
            if pt.time_window:
                tw_str = (
                    f"<br>⏰ Janela: "
                    f"{pt.time_window.start_min // 60:02d}:{pt.time_window.start_min % 60:02d}–"
                    f"{pt.time_window.end_min // 60:02d}:{pt.time_window.end_min % 60:02d}"
                )
            safe_str = ""
            if pt.safe_hours:
                safe_str = f"<br>🌞 Horário seguro: {pt.safe_hours[0]:02d}h–{pt.safe_hours[1]:02d}h"
            addr_str = ""
            if getattr(pt, "address", None):
                addr_str = f"<br>📌 Endereço: {pt.address}"

            popup_html = (
                f"<b>{pt.name}</b><br>"
                f"🏷️ Tipo: {pt.attention_type.value.replace('_', ' ').title()}<br>"
                f"⚖️ Prioridade: {pt.attention_type.priority_weight}<br>"
                f"📦 Demanda: {pt.demand}<br>"
                f"🚚 Veículo: V{vehicle.id} ({vehicle.kind})<br>"
                f"🔢 Ordem na rota: {i} de {len(route.point_ids)}"
                f"{tw_str}{safe_str}{addr_str}<br>"
                f"📍 Lat: {pt.lat:.4f}, Lon: {pt.lon:.4f}"
            )

            folium.CircleMarker(
                [pt.lat, pt.lon],
                radius=8,
                color=COLOR_BY_TYPE[pt.attention_type],
                weight=2,
                fill=True,
                fill_color=COLOR_BY_TYPE[pt.attention_type],
                fill_opacity=0.85,
                tooltip=f"#{i} — {pt.name}",
                popup=folium.Popup(popup_html, max_width=350),
            ).add_to(group)

        group.add_to(m)

    # ---- Ajusta o zoom para enquadrar TODOS os pontos -----------------------
    if all_lats:
        # Adiciona padding (~5% em cada lado) para os pontos não ficarem na borda
        lat_pad = max(0.05, (max(all_lats) - min(all_lats)) * 0.05)
        lon_pad = max(0.05, (max(all_lons) - min(all_lons)) * 0.05)
        m.fit_bounds([
            [min(all_lats) - lat_pad, min(all_lons) - lon_pad],
            [max(all_lats) + lat_pad, max(all_lons) + lon_pad],
        ])

    # ---- LayerControl: toggle de camadas e veículos -------------------------
    folium.LayerControl(collapsed=False, position="topright").add_to(m)

    # ---- Legenda HTML (cores por tipo) --------------------------------------
    legend_html = """
    <div style="position: fixed; bottom: 20px; left: 20px; z-index: 9999;
                background: white; padding: 12px 14px; border: 2px solid #444;
                border-radius: 6px; box-shadow: 0 2px 6px rgba(0,0,0,0.3);
                font-family: sans-serif; font-size: 12px; line-height: 1.7;">
      <b style="font-size:13px;">Tipo de atendimento</b><br>
      <span style="color:red; font-size:18px;">●</span> Emergência obstétrica<br>
      <span style="color:purple; font-size:18px;">●</span> Violência doméstica<br>
      <span style="color:orange; font-size:18px;">●</span> Medicamento hormonal<br>
      <span style="color:blue; font-size:18px;">●</span> Pós-parto<br>
      <span style="color:green; font-size:18px;">●</span> Insumo regular<br>
      <span style="color:black; font-size:16px;">★</span> Depósito
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    return m


def plot_convergence(
    result: GAResult,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Gera o gráfico de convergência do GA.

    Args:
        result: resultado do GA (com history).
        output_path: se fornecido, salva PNG em disco.
        show: se True, exibe inline (útil para Jupyter Notebook). Se False
              e output_path também for None, retorna None sem exibir nada.

    Returns:
        Path do arquivo salvo, ou None se apenas exibido inline.
    """
    gens = [h.generation for h in result.history]
    best = [h.best_fitness for h in result.history]
    mean_ = [h.mean_fitness for h in result.history]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(gens, best, label="Melhor fitness", color="#1f77b4", linewidth=2)
    ax.plot(gens, mean_, label="Fitness média", color="#ff7f0e", linewidth=1.2, alpha=0.8)
    ax.set_xlabel("Geração")
    ax.set_ylabel("Fitness (menor = melhor)")
    ax.set_title("Convergência do algoritmo genético")
    ax.set_yscale("log")  # fitness tem amplitude grande no início (penalidades)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=140)

    if show:
        plt.show()
        return output_path
    plt.close(fig)
    return output_path


def plot_comparison_bar(
    comparisons: List[Dict],
    output_path: Path,
) -> Path:
    """
    Gráfico de barras comparando GA × baselines em múltiplas métricas.

    `comparisons` é uma lista de dicts com chaves:
        name, total_distance_km, total_cost, fitness, priority_delay_score
    """
    import numpy as np

    metrics = ["total_distance_km", "total_cost", "priority_delay_score", "fitness"]
    labels = ["Distância (km)", "Custo (R$)", "Atraso prioridade", "Fitness"]
    names = [c["name"] for c in comparisons]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, key, label in zip(axes, metrics, labels):
        vals = [c.get(key, 0) for c in comparisons]
        ax.bar(names, vals, color=["#2ca02c", "#ff7f0e", "#d62728"][: len(names)])
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=20)
        if key == "fitness":
            ax.set_yscale("log")
    fig.suptitle("Comparativo de abordagens (menor é melhor)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def _plot_routes_static(
    solution: VRPSolution,
    points_by_id: Dict[int, DeliveryPoint],
    vehicles_by_id: Dict[int, Vehicle],
    depot: DeliveryPoint,
    output_path: Path,
) -> Path:
    """
    Fallback de visualização sem folium: scatter + linhas em matplotlib.

    Salva em PNG (se output_path termina em .png) ou em HTML embutindo o PNG.
    Não é interativo como o folium, mas mostra a mesma informação espacial.
    """
    fig, ax = plt.subplots(figsize=(11, 9))

    # Marcadores por tipo
    by_type: Dict[AttentionType, list] = {t: [] for t in AttentionType}
    for pt in points_by_id.values():
        by_type[pt.attention_type].append((pt.lon, pt.lat))
    for t, coords in by_type.items():
        if not coords:
            continue
        xs, ys = zip(*coords)
        ax.scatter(xs, ys, c=COLOR_BY_TYPE[t], s=80, edgecolors="black",
                   linewidths=0.5, label=t.value.replace("_", " "), zorder=3)

    # Depósito
    ax.scatter([depot.lon], [depot.lat], c="black", s=200, marker="s",
               label="Depósito", zorder=4)

    # Linhas das rotas
    for ri, route in enumerate(solution.routes):
        if not route.point_ids:
            continue
        vehicle = vehicles_by_id[route.vehicle_id]
        color = ROUTE_COLORS[ri % len(ROUTE_COLORS)]
        lons = [depot.lon] + [points_by_id[pid].lon for pid in route.point_ids] + [depot.lon]
        lats = [depot.lat] + [points_by_id[pid].lat for pid in route.point_ids] + [depot.lat]
        ax.plot(lons, lats, color=color, linewidth=1.5, alpha=0.7,
                label=f"V{vehicle.id} ({vehicle.kind})", zorder=2)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Rotas otimizadas — codificadas por tipo de atendimento (marcadores) e veículo (linhas)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Salva sempre como PNG (mesmo se path for .html — ajustamos extensão)
    png_path = output_path.with_suffix(".png")
    fig.savefig(png_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Se o caller queria .html, embute o PNG num HTML simples
    if output_path.suffix.lower() == ".html":
        html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Rotas otimizadas</title></head><body style="font-family:sans-serif">
<h2>Rotas otimizadas (visualização estática)</h2>
<p><em>Folium não está instalado neste ambiente — visualização gerada com matplotlib.
Para mapa interativo, instale folium e re-execute.</em></p>
<img src="{png_path.name}" style="max-width:100%">
</body></html>"""
        output_path.write_text(html, encoding="utf-8")
    return output_path
