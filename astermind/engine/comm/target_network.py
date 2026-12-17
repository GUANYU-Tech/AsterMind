"""Project cached topology paths into Comm's physical resource descriptions.

Path selection never forecasts traffic. Comm owns capacity competition,
protocol budgets, progress, retries and completion events.
"""
from math import isfinite
from types import SimpleNamespace

from astermind.engine.clock import Time
from astermind.engine.state.network import NetworkUnavailable
from .frame_surrogate import FrameRoutes, NoRouteError


class TargetNetworkFrames:
    def __init__(self, network):
        self.network = network
        self.host = network.host
        self.horizon = self.host.end

        self._resources()

    def _resources(self):
        topology, net = self.network.topology, self.host.net
        nodes = {}
        pools = dict(net.pool_capacities)
        for identity, device in topology.devices.items():
            attrs = dict(device_kind=device.kind, capacity_gbps=device.capacity_gbps)
            hierarchy = getattr(topology, 'intra_hierarchies', {}).get(device.satellite)
            if hierarchy is not None:
                attrs['intra_hierarchy'] = hierarchy
            nodes[identity] = SimpleNamespace(satellite_id=device.satellite,
                role='ground' if device.satellite in net.ground_owners else 'compute',
                attributes=attrs)
            if device.kind == 'terminal' and device.capacity_gbps is not None and not net.indexed_fast_routes:
                pools[f'device:{identity}'] = device.capacity_gbps * 1e9
        self.nodes, self.pools = nodes, pools

    def state_version(self):
        """Identity of the observed graph; faults replace it even at one tick.

        Link/sample notifications read a complete precomputed state at host.now.
        They do not apply individual mutations, so equal time/version pairs
        describe the same supply even when many link notifications are queued.
        """
        net = self.host.net
        return net.revision, id(net.edges), id(net.link_frames)

    def frame_at(self, time_s):
        host = self.host
        if time_s != host.now:
            raise ValueError("Comm may only read the current physical state")
        net = host.net
        self._resources()
        snapshot = net.path_route_snapshot(time_s)
        links = self.project(net.edges, time_s, snapshot)
        return self._frame(time_s, snapshot.deadline, links)

    def _frame(self, at, until, links):
        deadline = Time(until) if isfinite(until) and until > at else None
        return SimpleNamespace(start_time_s=at, valid_until_s=deadline,
            can_wait_for_route=deadline is not None or self.horizon is not None
                               or getattr(self.host, "controller", None) is not None,
            revision=self.host.net.revision, node_states=self.nodes,
            established_topology_graph=links, shared_capacity_pools_bps=self.pools)

    def project(self, edges, at, snapshot=None):
        net, topology, pools, host = self.host.net, self.network.topology, self.pools, self.host
        policy = getattr(host, "comm_policy", None)
        factors = {kind: scale for kind, scale in getattr(policy, "link_bandwidth_factors", {}).items()
                   if scale != 1.0}
        established = []
        for edge in edges:
            state = snapshot.link_states[edge['link_id']] if snapshot is not None else net.link_at(edge['link_id'], at)
            if state['state'] != 'UP':
                continue
            a, b = edge['endpoint_a'], edge['endpoint_b']
            for source, target in ((a, b), (b, a)):
                metadata = net.metadata(edge, source, target)
                if metadata is None or metadata.get('gate'):
                    continue
                attrs = (snapshot.directional_attributes[edge['link_id'], source, target] if snapshot is not None
                         else net.directional_attributes(edge, source, target, at))
                if attrs['bandwidth_bps'] <= 0:
                    continue
                src, dst = topology.node_device[source], topology.node_device[target]
                factor = 1.
                if factors and (link := metadata.get('physical_link_id')):
                    kind = net.physical.edge_by_id[link]['kind']
                    factor = factors.get(kind, 1.)
                shared = list(net.pools_for_hop(source, target))
                if topology.devices[src].satellite != topology.devices[dst].satellite:
                    shared += [f'device:{n}' for n in (src, dst) if f'device:{n}' in pools]
                established.append(SimpleNamespace(link_id=edge['link_id'],
                    source_node_id=src, target_node_id=dst,
                    bandwidth_bps=attrs['bandwidth_bps'] * factor,
                    propagation_delay_s=state['propagation_delay_s'],
                    shared_capacity_pools=tuple(dict.fromkeys(shared)),
                    attributes={**attrs, 'bidirectional': False,
                        'target_native_direction': (source, target)}))
        return established

    def transfer_routes(self, at, used):
        # The offline timeline includes fractional PAT, fault and capacity boundaries.
        from bisect import bisect_right
        net = self.host.net
        pos = bisect_right(net.environment_times, at)
        until = net.environment_times[pos] if pos < len(net.environment_times) else net.end_s
        routes = TargetRoutes(self.network, self._frame(at, until, ()))
        routes.projector = self
        routes.load_links(used)
        return routes

    def routes(self, frame):
        return TargetRoutes(self.network, frame)

    def candidate_path(self, source, target):
        return self.network.candidate_path(source, target)


class TargetRoutes(FrameRoutes):
    def __init__(self, network, frame):
        super().__init__(frame)
        self.network = network
        self.routing_policy = network.host.spec.routing_policy
        self.projector = None
        self.loaded = set()
        self._annotate(self.edges)

    def _annotate(self, keys):
        for key in keys:
            edge = self.edges[key]
            edge['shared_pool_coefficients'] = {
                pool: 1.0 for pool in edge['shared_pools'] if pool.startswith('device:')
            }

    def load_links(self, link_ids):
        if self.projector is None:
            return
        missing = sorted(set(link_ids) - self.loaded)
        if missing:
            net = self.network.host.net
            links = self.projector.project((net.edge_by_id[k] for k in missing if k in net.edge_by_id),
                                           self.frame.start_time_s)
            self._annotate(self._add_links(links))
            self.loaded.update(missing)

    def _select_route(self, source, target):
        a, b = self.network.resolve_pair(source, target)
        try:
            return self.network.host.net.select_route(a, b, self.network.host.now, self.routing_policy)
        except NetworkUnavailable as error:
            raise NoRouteError(str(error)) from error

    def route(self, source, target, size, *, first_hop=None):
        if type(size) is not int or size < 0:
            raise ValueError('payload must be nonnegative integer bytes')
        selected = self._select_route(source, target)
        topology = self.network.topology
        path = tuple(topology.physical_path(selected.nodes))
        if first_hop is not None and (len(path) < 2 or path[1] != first_hop):
            raise ValueError('first_hop would change the retained routing policy')
        self.load_links(hop[0] for hop in selected.hops)
        keys = []
        for link_id, first, second in selected.hops:
            src = topology.node_device[first]
            dst = topology.node_device[second]
            if src == dst:
                continue
            key = (link_id, src, dst)
            if key not in self.edges:
                raise NoRouteError('selected path is not simultaneously available')
            keys.append(key)
        result = self._result(path, tuple(keys), size)
        result['target_route_legs'] = selected.hops
        result['routing_cost'] = selected.cost
        result['routing_distance_km'] = selected.distance_km
        return result

    def route_resources(self, route):
        # Native device routing crosses a terminal ingress/egress gate once.
        # The public projection puts that gate on both adjoining external
        # edges; charge it once, while retaining additive physical RF pools.
        seen = set()
        edges = super().route_resources(route)
        for edge in edges:
            pools = []
            for pool in edge['shared_pools']:
                if pool.startswith('device:'):
                    if pool in seen:
                        continue
                    seen.add(pool)
                pools.append(pool)
            edge['shared_pools'] = tuple(pools)
            edge['shared_pool_coefficients'] = {p: 1.0 for p in pools if p.startswith('device:')}
        return edges
