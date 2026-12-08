"""Reproducible global M1 workload. City coordinates are nominal simulated sites."""
from copy import deepcopy
from functools import lru_cache
from itertools import product

import numpy as np

from astermind.builder.orbit import walker_delta_elements, propagate_sgp4_teme, transform_sgp4_teme_to_itrs
from astermind.engine.optical_strip import ground_hits, lon_lat
from astermind.engine.state.network import ground_position_km
from viz.observation_lab import DEFAULT_SATELLITE, EPOCH, compute_platform

GLOBAL = "global-photo-v1"
SPAN = 240

# Approximate city centres in geodetic degrees. No real TT&C facilities implied.
SITES = """
Vancouver 49.3 -123.1
Anchorage 61.2 -149.9
Fairbanks 64.8 -147.7
Whitehorse 60.7 -135.1
Yellowknife 62.5 -114.4
Iqaluit 63.7 -68.5
Edmonton 53.5 -113.5
Winnipeg 49.9 -97.1
Toronto 43.7 -79.4
Halifax 44.6 -63.6
Seattle 47.6 -122.3
Los-Angeles 34.1 -118.2
Denver 39.7 -105.0
Dallas 32.8 -96.8
Chicago 41.9 -87.6
Miami 25.8 -80.2
Boston 42.4 -71.1
Honolulu 21.3 -157.9
Mexico-City 19.4 -99.1
Hermosillo 29.1 -111.0
Merida 21.0 -89.6
Havana 23.1 -82.4
San-Juan 18.5 -66.1
San-Jose 9.9 -84.1
Panama-City 9.0 -79.5
Bogota 4.7 -74.1
Quito -0.2 -78.5
Lima -12.0 -77.0
La-Paz -16.5 -68.2
Santiago -33.4 -70.7
Punta-Arenas -53.2 -70.9
Buenos-Aires -34.6 -58.4
Cordoba -31.4 -64.2
Montevideo -34.9 -56.2
Asuncion -25.3 -57.6
Sao-Paulo -23.6 -46.6
Brasilia -15.8 -47.9
Manaus -3.1 -60.0
Belem -1.5 -48.5
Recife -8.1 -34.9
Cayenne 4.9 -52.3
Caracas 10.5 -66.9
Reykjavik 64.1 -21.9
Nuuk 64.2 -51.7
Tromso 69.7 19.0
Oslo 59.9 10.8
Helsinki 60.2 24.9
London 51.5 -0.1
Lisbon 38.7 -9.1
Madrid 40.4 -3.7
Paris 48.9 2.3
Berlin 52.5 13.4
Warsaw 52.2 21.0
Rome 41.9 12.5
Athens 38.0 23.7
Bucharest 44.4 26.1
Kyiv 50.5 30.5
Moscow 55.8 37.6
Istanbul 41.0 29.0
Tbilisi 41.7 44.8
Casablanca 33.6 -7.6
Algiers 36.8 3.1
Tunis 36.8 10.2
Cairo 30.0 31.2
Praia 14.9 -23.5
Dakar 14.7 -17.5
Bamako 12.6 -8.0
Accra 5.6 -0.2
Lagos 6.5 3.4
Niamey 13.5 2.1
Ndjamena 12.1 15.1
Kinshasa -4.3 15.3
Luanda -8.8 13.2
Windhoek -22.6 17.1
Cape-Town -33.9 18.4
Johannesburg -26.2 28.0
Maputo -26.0 32.6
Lusaka -15.4 28.3
Nairobi -1.3 36.8
Dar-es-Salaam -6.8 39.3
Addis-Ababa 9.0 38.8
Antananarivo -18.9 47.5
Port-Louis -20.2 57.5
Riyadh 24.7 46.7
Muscat 23.6 58.4
Dubai 25.2 55.3
Tehran 35.7 51.4
Baghdad 33.3 44.4
Karachi 24.9 67.0
Delhi 28.6 77.2
Mumbai 19.1 72.9
Bengaluru 13.0 77.6
Kolkata 22.6 88.4
Colombo 6.9 79.9
Male 4.2 73.5
Dhaka 23.8 90.4
Kathmandu 27.7 85.3
Tashkent 41.3 69.2
Astana 51.2 71.4
Almaty 43.2 76.9
Novosibirsk 55.0 82.9
Irkutsk 52.3 104.3
Yakutsk 62.0 129.7
Magadan 59.6 150.8
Vladivostok 43.1 131.9
Ulaanbaatar 47.9 106.9
Urumqi 43.8 87.6
Lhasa 29.7 91.1
Chengdu 30.7 104.1
Beijing 39.9 116.4
Harbin 45.8 126.6
Shanghai 31.2 121.5
Guangzhou 23.1 113.3
Kunming 25.0 102.7
Tokyo 35.7 139.7
Sapporo 43.1 141.4
Seoul 37.6 127.0
Taipei 25.0 121.6
Manila 14.6 121.0
Hanoi 21.0 105.8
Bangkok 13.8 100.5
Yangon 16.8 96.2
Singapore 1.4 103.8
Jakarta -6.2 106.8
Makassar -5.1 119.4
Port-Moresby -9.5 147.2
Darwin -12.5 130.8
Perth -32.0 115.9
Alice-Springs -23.7 133.9
Adelaide -34.9 138.6
Brisbane -27.5 153.0
Sydney -33.9 151.2
Hobart -42.9 147.3
Auckland -36.9 174.8
Wellington -41.3 174.8
Suva -18.1 178.4
Apia -13.8 -171.8
Papeete -17.5 -149.6
Guam 13.5 144.8
Majuro 7.1 171.4
Hanga-Roa -27.2 -109.4
Longyearbyen 78.2 15.6
McMurdo -77.8 166.7
Rothera -67.6 -68.1
"""


def stations():
    return [dict(ingress_id="GS-"+name, lat_deg=float(lat), lon_deg=float(lon), altitude_km=0.,
                 min_elevation_deg=10.) for name, lat, lon in (s.split() for s in SITES.splitlines() if s)]


def scenario():
    elements = walker_delta_elements(name="EO", altitude_km=550, inclination_deg=75, planes=6,
        satellites_per_plane=4, walker_phase=1, epoch_utc=EPOCH, u0_deg=13).to_dict()
    nodes, relays, imaging_links = [], [], []
    seed = list(elements["satellites"])
    for i, row in enumerate(seed):
        sat = row["satellite_id"] = f"EO-{i//4+1:02d}-{i%4+1:02d}"
        platform = dict(deepcopy(DEFAULT_SATELLITE), id=sat)
        forward = dict(id="ISL-F", kind="laser", mount=dict(position_m=[.6,0,0],axis=[1,0,0]))
        aft = dict(id="ISL-A", kind="laser", mount=dict(position_m=[-.6,0,0],axis=[-1,0,0]))
        platform["devices"].extend([forward, aft])
        nodes.append(dict(node_id=sat, role="communication", platform=platform))
        relay = f"COM-{i//4+1:02d}-{i%4+1:02d}"
        elements["satellites"].append(dict(row, satellite_id=relay, satnum=200+i,
                                           mean_anomaly_deg=(row["mean_anomaly_deg"]-.6)%360))
        relay_platform = dict(id=relay, kind="communication", body_radius_m=.5,
                              devices=[platform["devices"][1], forward, aft])
        nodes.append(dict(node_id=relay, role="communication", platform=relay_platform))
        relays.append(relay)
        imaging_links.append((sat, relay))
        if i%4 == 0:
            cpu = f"CPU-{i//4+1:02d}"
            elements["satellites"].append(dict(row, satellite_id=cpu, satnum=100+i,
                                               mean_anomaly_deg=(row["mean_anomaly_deg"]+2)%360))
            nodes.append(dict(node_id=cpu, role="compute", platform=compute_platform(cpu)))
    sites=stations()
    nodes.extend(dict(node_id=s["ingress_id"],role="ground",sgl_terminals=4) for s in sites)
    return dict(schema_version="orbitserve.network_experiment.v1", elements=elements,
        time=dict(epoch_utc=EPOCH,duration_s=SPAN,step_s=10),ground_ingresses=sites,
        network=dict(nodes=nodes,ground_roles=[],communication_topology="explicit",
                     explicit_pairs=[*imaging_links, *product((s["ingress_id"] for s in sites), relays)],
                     link_profiles=dict(communication_isl=dict(bandwidth_bps=20e6,setup_time_s=2,max_distance_km=4000),
                                        sgl=dict(bandwidth_bps=2e6,setup_time_s=.1,max_distance_km=2500),
                                        cross_layer=dict(bandwidth_bps=20e6,setup_time_s=2,max_distance_km=4000))))


@lru_cache(maxsize=1)
def demo_requests():
    """Sample distinct test targets near nominal tracks. The ordinary scheduler assigns the spacecraft."""
    cfg=scenario()
    times=[0.,48.,84.,120.,156.,192.]
    trace=transform_sgp4_teme_to_itrs(propagate_sgp4_teme(cfg["elements"],simulation_epoch_utc=EPOCH,sample_times_s=times))
    sites=cfg["ground_ingresses"]
    coords=np.array([ground_position_km(s) for s in sites])
    pos={(s.satellite_id,s.time_s):np.array(s.position_itrs_km) for s in trace.samples}
    eo=sorted(n["node_id"] for n in cfg["network"]["nodes"]
              if n.get("platform", {}).get("kind")=="remote_sensing")
    requests=[]
    for i in range(100):
        node=eo[i%len(eo)]
        at=times[1+i//len(eo)]
        p=pos[node,at]
        ground=ground_hits(p,-p/np.linalg.norm(p))
        lon,lat=lon_lat(ground)
        origin=sites[np.argmin(np.linalg.norm(coords-pos[node,0.],axis=1))]
        receiver=sites[np.argmin(np.linalg.norm(coords-p,axis=1))]
        op="remote" if node.endswith("-01") else ("raw","crop","compress")[(i+i//len(eo))%3]
        requests.append(dict(id=f"OBS-{i+1:03d}",submitted_s=0,capture_s=at,delivery_deadline_s=SPAN,
            ground_station=receiver["ingress_id"],uplink_station=origin["ingress_id"],
            target=dict(name=f"AOI-{i+1:03d}",lat_deg=round(float(lat)+.15*np.sin(i+1),5),
                        lon_deg=round((float(lon)+.18*np.cos(i+1)+180)%360-180,5)),
            yaw_pitch_roll_deg=[0.,0.,0.], processing=op))
    return requests
