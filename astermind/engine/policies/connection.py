"""Deterministic physical neighbor selection, independent of orbital geometry."""

from __future__ import annotations

from dataclasses import replace

from astermind.common.topology import pairs_for
from astermind.engine.setup.network_spec import NetworkSpec


def candidate_links(spec: NetworkSpec, *, ground_windows=None) -> tuple[dict, ...]:
    nodes = {n.node_id: n for n in spec.nodes}
    edges: dict[tuple[str, str], str] = {}
    patches: set[tuple[str, str]] = set()
    grid_ports = {}

    def add(a: str, b: str, kind: str) -> None:
        if a not in nodes or b not in nodes or a == b:
            raise ValueError("candidate edge requires two known distinct nodes")
        first, second = nodes[a], nodes[b]
        if first.role == second.role == 'ground':
            raise ValueError('ground-to-ground candidate links are unsupported')
        if first.cell_id != second.cell_id and any(
            not spec.external_member(n) for n in (first, second)
        ):
            raise ValueError('external link bypasses cell egress policy')
        if (
            first.role == second.role == "communication"
            and first.shell_id != second.shell_id
        ):
            raise ValueError(
                "communication shells are independent; cross-shell links are unsupported"
            )
        if kind not in spec.link_profiles:
            raise ValueError(f"missing network link profile: {kind}")
        edges[tuple(sorted((a, b)))] = kind

    comm = sorted(
        (n for n in spec.nodes if n.role == "communication" and
         (spec.relay_access_pairs is None or (n.platform or {}).get("kind") == "communication")), key=lambda n: n.node_id
    )
    if spec.communication_shells:
        for shell in spec.communication_shells:
            subset = tuple(n for n in comm if n.shell_id == shell["shell_id"])
            local = replace(
                spec,
                nodes=subset,
                communication_shells=(),
                communication_topology=shell["topology"],
                wrap_planes=shell.get("wrap_planes", True),
                wrap_slots=shell.get("wrap_slots", True),
                cross_plane_offset=shell.get("cross_plane_offset", 0),
                seam_slot_offset=shell.get("seam_slot_offset", 0),
                explicit_pairs=tuple(tuple(p) for p in shell.get('explicit_pairs', ())),
                direct_imaging_compute_pairs=(),
                ground_peer_ids=None,
                relay_access_pairs=() if spec.relay_access_pairs is not None else None,
                cell_topologies={},
                cell_link_overrides={},
                cell_egress_policies={},
                faults=(),
                communication_grid_shape=shell.get('grid_shape'),
                topology_repair=shell.get('topology_repair', spec.topology_repair),
            )
            for edge in candidate_links(local):
                add(edge["endpoint_a"], edge["endpoint_b"], edge["kind"])
                if 'grid_ports' in edge:
                    grid_ports[edge['endpoint_a'], edge['endpoint_b']] = edge['grid_ports']
                if edge.get('topology_patch'):
                    patches.add(tuple(sorted((edge['endpoint_a'], edge['endpoint_b']))))
    if (
        not spec.communication_shells
        and spec.communication_topology in {"grid", "honeycomb"}
        and comm
    ):
        placed = [n for n in comm if n.plane is not None and n.slot is not None]
        if any((n.plane is None) != (n.slot is None) for n in comm):
            raise ValueError('plane and slot must both be set or both be null')
        if spec.communication_grid_shape is None:
            if len(placed) != len(comm):
                raise ValueError('unplaced nodes require communication_grid_shape')
            p_count = max(n.plane for n in placed) + 1
            s_count = max(n.slot for n in placed) + 1
        else:
            p_count, s_count = spec.communication_grid_shape
        index = {(n.plane, n.slot): n.node_id for n in placed}
        if len(index) != len(placed):
            raise ValueError('duplicate communication grid position')
        if any(p >= p_count or s >= s_count for p, s in index):
            raise ValueError('communication grid position outside grid_shape')
        if spec.communication_topology == "honeycomb":
            if spec.cross_plane_offset:
                raise ValueError("honeycomb currently requires cross_plane_offset=0")
            if (spec.wrap_planes and p_count > 1 and p_count % 2) or (spec.wrap_slots and s_count > 1 and s_count % 2):
                raise ValueError("periodic honeycomb requires even wrapped dimensions")
        def grid_edge(a, b, ports, patch=False):
            if a in index and b in index and a != b:
                add(index[a], index[b], 'communication_isl')
                key = tuple(sorted((index[a], index[b])))
                if spec.communication_topology == 'grid':
                    grid_ports.setdefault(key, ports if key[0] == index[a] else ports[::-1])
                if patch:
                    patches.add(key)
        for p, s in sorted(index):
            if s + 1 < s_count or spec.wrap_slots:
                grid_edge((p, s), (p, (s + 1) % s_count), ('forward', 'aft'))
            if spec.communication_topology == "honeycomb" and (p + s) % 2:
                continue
            q, r = p + 1, s + spec.cross_plane_offset
            if q >= p_count:
                if not spec.wrap_planes:
                    continue
                q %= p_count
                if spec.communication_topology == 'grid':
                    r += spec.seam_slot_offset
            if not 0 <= r < s_count:
                if not spec.wrap_slots:
                    continue
                r %= s_count
            grid_edge((p, s), (q, r), ('right', 'left'))
        if spec.topology_repair == 'ronchetti_intra_orbit':
            # §4 patched hexGrid: bridge only consecutive intra-orbit holes.
            # Zero-laser satellites count as holes. Grid uses the same extension.
            for p in range(p_count):
                occupied = sorted(n.slot for n in placed if n.plane == p and n.isl_terminals > 0)
                pairs = list(zip(occupied, occupied[1:]))
                if spec.wrap_slots and len(occupied) > 1:
                    pairs.append((occupied[-1], occupied[0] + s_count))
                for a, b in pairs:
                    if b - a > 1:
                        grid_edge((p, a), (p, b % s_count), ('forward', 'aft'), patch=True)

    compute = sorted(
        (n for n in spec.nodes if n.role == "compute"), key=lambda n: n.node_id
    )
    cell_members: dict[str, list[str]] = {}
    for node in spec.nodes:
        if node.role == "compute" and node.cell_id:
            cell_members.setdefault(node.cell_id, []).append(node.node_id)
    cell_profiles = {}
    for cell, members in cell_members.items():
        if cell in spec.cell_link_overrides:
            for link in spec.cell_link_overrides[cell]:
                a, b = link['source'], link['target']
                add(a, b, 'cell_isl')
                cell_profiles[tuple(sorted((a, b)))] = link['profile_id']
            continue
        topology = spec.cell_topologies.get(cell, spec.cell_topology)
        # Chains follow the declared member order, including ordered TLE groups.
        # Existing rings retain their historical ID ordering.
        if topology == "ring":
            members.sort()
        for a, b in pairs_for(members, topology):
            add(a, b, "cell_isl")
    ingress = [n for n in compute if spec.external_member(n)]
    if spec.relay_access_pairs is None:
        for n in ingress:
            for relay in comm:
                add(n.node_id, relay.node_id, "cross_layer")
    else:
        for client, relay in spec.relay_access_pairs:
            add(client, relay, "cross_layer")
    for imager, compute_node in spec.direct_imaging_compute_pairs:
        add(imager, compute_node, "cross_layer")
    if spec.inter_cell_links:
        for i, a in enumerate(ingress):
            for b in ingress[i + 1 :]:
                if a.cell_id != b.cell_id:
                    add(a.node_id, b.node_id, "inter_cell")
    peers = {n.node_id for n in spec.nodes if n.role in spec.ground_roles and spec.external_member(n)}
    peers.update(spec.ground_peer_ids or ())
    if ground_windows is not None and spec.ground_peer_ids is not None:
        for row in ground_windows:
            if row["satellite_id"] in peers:
                add(row["ingress_id"], row["satellite_id"], "sgl")
    else:
        for ground in (n for n in spec.nodes if n.role == "ground"):
            for peer in peers:
                add(ground.node_id, peer, "sgl")
    for pair in spec.explicit_pairs:
        if len(pair) != 2:
            raise ValueError("explicit_pairs requires endpoint pairs")
        a, b = pair
        add(
            a,
            b,
            "sgl"
            if any(nodes[x].role == "ground" for x in pair)
            else "communication_isl",
        )
    shell_configs = {row["shell_id"]: row for row in spec.communication_shells}

    def profile_id(a, b, kind):
        if spec.optical_link_model is not None:
            return kind
        if kind == 'cell_isl' and (a, b) in cell_profiles:
            return cell_profiles[a, b]
        shell = nodes[a].shell_id
        profile = (
            shell_configs.get(shell, {}).get("isl_profile", kind)
            if kind == "communication_isl" and shell == nodes[b].shell_id
            else kind
        )
        if profile not in spec.link_profiles:
            raise ValueError(f"missing link profile: {profile}")
        return profile

    direct = {tuple(sorted(pair)) for pair in spec.direct_imaging_compute_pairs}
    if spec.relay_access_pairs is not None:
        direct.update(pair for pair, kind in edges.items() if kind == "sgl" and any(
            (nodes[n].platform or {}).get("kind") in {"remote_sensing", "compute"} for n in pair))

    return tuple(
        {
            "profile_id": profile_id(a, b, kind),
            "link_id": f"{kind}:{a}:{b}",
            "endpoint_a": a,
            "endpoint_b": b,
            "kind": kind,
            **({"mission_direct": True} if (a, b) in direct else {}),
            **({"preferred_access": any((nodes[n].platform or {}).get("kind") == "communication" for n in (a, b))}
               if spec.prefer_imaging_relay and kind == "cross_layer" and any(
                   (nodes[n].platform or {}).get("kind") == "remote_sensing" for n in (a, b)) else {}),
            **({'grid_ports': grid_ports[a, b]} if (a, b) in grid_ports else {}),
            **({'topology_patch': 'ronchetti_intra_orbit'} if (a, b) in patches else {}),
        }
        for (a, b), kind in sorted(edges.items())
    )

def preferred_access(edge):
    return edge.get("preferred_access", edge.get("mission_direct", False))


def connection_priority(self, edge, t):
    score = edge['distance_km']
    policy = (self.spec.cross_layer_access_policy if edge['kind']=='cross_layer'
              else self.spec.ground_access_policy if edge['kind']=='sgl' else 'nearest_distance')
    if policy == 'longest_available':
        score = -(edge['available_until_s']-t)
    elif edge['kind']=='cross_layer' and policy=='highest_capacity':
        a,b=edge['endpoint_a'],edge['endpoint_b']
        score = -min(self._nominal_directional_attributes(edge, a, b, t)['bandwidth_bps'],
                     self._nominal_directional_attributes(edge, b, a, t)['bandwidth_bps'])
    return (not preferred_access(edge), bool(edge.get('topology_patch')), score,edge['distance_km'],edge['link_id'])


candidate_links.__module__ = 'astermind.engine.topology'
