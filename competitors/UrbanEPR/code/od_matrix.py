from tqdm import tqdm
from collections import defaultdict
from math import sqrt, sin, cos, pi, asin, pow, ceil
from numpy import array
import numpy as np
import operator
import geopandas as gpd
import pickle

def earth_distance(lat_lng1, lat_lng2):
    lat1, lng1 = [l*pi/180 for l in lat_lng1]
    lat2, lng2 = [l*pi/180 for l in lat_lng2]
    dlat, dlng = lat1-lat2, lng1-lng2
    ds = 2 * asin(sqrt(sin(dlat/2.0) ** 2 + cos(lat1) * cos(lat2) * sin(dlng/2.0) ** 2))
    return 6371.01 * ds  # spherical earth...

# NYC parameters: alpha = 0.00  beta = 0.12
def UO_od_matrix(spatial_tessellation, M, alpha=0.00, beta=0.12):
    print('Computing origin-destination matrix via the UO model\n')
    n = len(spatial_tessellation)
    od_matrix = np.zeros((n, n))

    for id_i in tqdm(spatial_tessellation):
        lat_i, lng_i, m_i = spatial_tessellation[id_i]['lat'], spatial_tessellation[id_i]['lng'], \
                            spatial_tessellation[id_i]['relevance']

        edges = []
        probs = []

        normalization_factor = 1.0 / (1.0 - m_i / M)

        destinations_and_distances = []
        for id_j in spatial_tessellation:
            if id_j != id_i:
                lat_j, lng_j, d_j = spatial_tessellation[id_j]['lat'], spatial_tessellation[id_j]['lng'], \
                                    spatial_tessellation[id_j]['relevance']
                destinations_and_distances.append(
                    (id_j, earth_distance((lat_i, lng_i), (lat_j, lng_j)))
                )

        destinations_and_distances.sort(key=operator.itemgetter(1))

        sij = 0.0
        for id_j, _ in destinations_and_distances:
            m_j = spatial_tessellation[id_j]['relevance']

            if (m_i + sij) * (m_i + sij + m_j) != 0:
                prob_origin_destination = normalization_factor * \
                                          ((m_i + alpha * sij) * m_j) / \
                                          ((m_i + (alpha + beta) * sij) * (m_i + (alpha + beta) * sij + m_j))
            else:
                prob_origin_destination = 0

            sij += m_j
            edges.append([id_i, id_j])
            probs.append(prob_origin_destination)

        probs = np.array(probs)

        for i, p_ij in enumerate(probs):
            id_i = edges[i][0]
            id_j = edges[i][1]
            od_matrix[id_i][id_j] = p_ij

        sum_odm = np.sum(od_matrix[id_i])
        if sum_odm > 0.0:
            od_matrix[id_i] /= sum_odm

    return od_matrix

def Rank_od_matrix(spatial_tessellation, M, theta=0.84):
    print('Computing origin-destination matrix via rank model\n')
    n = len(spatial_tessellation)
    od_matrix = np.zeros((n, n))

    for id_i in spatial_tessellation:
        lat_i, lon_i = spatial_tessellation[id_i]['lat'], spatial_tessellation[id_i]['lng']

        location2dist = defaultdict(float)
        for id_j in spatial_tessellation:
            lat_j, lon_j = spatial_tessellation[id_j]['lat'], spatial_tessellation[id_j]['lng']
            location2dist[id_j] = earth_distance((lat_i, lon_i), (lat_j, lon_j))

        rank = sorted(location2dist.items(), key=lambda d: d[1])
        location2rank = defaultdict(float)
        for i in range(len(rank)):
            location2rank[rank[i][0]] = i + 1

        for id_j in spatial_tessellation:
            od_matrix[id_i][id_j] = 1 / location2rank[id_j] ** theta

        sum_odm = np.sum(od_matrix[id_i])
        if sum_odm > 0.0:
            od_matrix[id_i] /= sum_odm

    return od_matrix

def PDF_od_matrix(spatial_tessellation, M, theta=1):
    print('Computing origin-destination matrix via PDF model\n')
    n = len(spatial_tessellation)
    od_matrix = np.zeros((n, n))

    for id_i in spatial_tessellation:
        lat_i, lon_i = spatial_tessellation[id_i]['lat'], spatial_tessellation[id_i]['lng']

        location2dist = defaultdict(float)
        for id_j in spatial_tessellation:
            lat_j, lon_j = spatial_tessellation[id_j]['lat'], spatial_tessellation[id_j]['lng']
            location2dist[id_j] = earth_distance((lat_i, lon_i), (lat_j, lon_j))

        rank = sorted(location2dist.items(), key=lambda d: d[1])
        location2rank = defaultdict(float)
        for i in range(len(rank)):
            location2rank[rank[i][0]] = i + 1

        for id_j in spatial_tessellation:
            od_matrix[id_i][id_j] = spatial_tessellation[id_j]['relevance'] / location2rank[id_j] ** theta

        sum_odm = np.sum(od_matrix[id_i])
        if sum_odm > 0.0:
            od_matrix[id_i] /= sum_odm

    return od_matrix

def Radiation_od_matrix(spatial_tessellation, M, alpha=0, beta=1):
    print('Computing origin-destination matrix via radiation model\n')
    n = len(spatial_tessellation)
    od_matrix = np.zeros((n, n))

    for id_i in tqdm(spatial_tessellation):
        lat_i, lng_i, m_i = spatial_tessellation[id_i]['lat'], spatial_tessellation[id_i]['lng'], \
                            spatial_tessellation[id_i]['relevance']

        edges = []
        probs = []

        normalization_factor = 1.0 / (1.0 - m_i / M)

        destinations_and_distances = []
        for id_j in spatial_tessellation:
            if id_j != id_i:
                lat_j, lng_j, d_j = spatial_tessellation[id_j]['lat'], spatial_tessellation[id_j]['lng'], \
                                    spatial_tessellation[id_j]['relevance']
                destinations_and_distances.append(
                    (id_j, earth_distance((lat_i, lng_i), (lat_j, lng_j)))
                )

        destinations_and_distances.sort(key=operator.itemgetter(1))

        sij = 0.0
        for id_j, _ in destinations_and_distances:
            m_j = spatial_tessellation[id_j]['relevance']

            if (m_i + sij) * (m_i + sij + m_j) != 0:
                prob_origin_destination = normalization_factor * \
                                          ((m_i + alpha * sij) * m_j) / \
                                          ((m_i + (alpha + beta) * sij) * (m_i + (alpha + beta) * sij + m_j))
            else:
                prob_origin_destination = 0

            sij += m_j
            edges.append([id_i, id_j])
            probs.append(prob_origin_destination)

        probs = np.array(probs)

        for i, p_ij in enumerate(probs):
            id_i = edges[i][0]
            id_j = edges[i][1]
            od_matrix[id_i][id_j] = p_ij

        sum_odm = np.sum(od_matrix[id_i])
        if sum_odm > 0.0:
            od_matrix[id_i] /= sum_odm

    return od_matrix

def OPS_od_matrix(spatial_tessellation, M, alpha=1, beta=0):
    print('Computing origin-destination matrix via OPS model\n')
    n = len(spatial_tessellation)
    od_matrix = np.zeros((n, n))

    for id_i in tqdm(spatial_tessellation):
        lat_i, lng_i, m_i = spatial_tessellation[id_i]['lat'], spatial_tessellation[id_i]['lng'], \
                            spatial_tessellation[id_i]['relevance']

        edges = []
        probs = []

        normalization_factor = 1.0 / (1.0 - m_i / M)

        destinations_and_distances = []
        for id_j in spatial_tessellation:
            if id_j != id_i:
                lat_j, lng_j, d_j = spatial_tessellation[id_j]['lat'], spatial_tessellation[id_j]['lng'], \
                                    spatial_tessellation[id_j]['relevance']
                destinations_and_distances.append(
                    (id_j, earth_distance((lat_i, lng_i), (lat_j, lng_j)))
                )

        destinations_and_distances.sort(key=operator.itemgetter(1))

        sij = 0.0
        for id_j, _ in destinations_and_distances:
            m_j = spatial_tessellation[id_j]['relevance']

            if (m_i + sij) * (m_i + sij + m_j) != 0:
                prob_origin_destination = normalization_factor * \
                                          ((m_i + alpha * sij) * m_j) / \
                                          ((m_i + (alpha + beta) * sij) * (m_i + (alpha + beta) * sij + m_j))
            else:
                prob_origin_destination = 0

            sij += m_j
            edges.append([id_i, id_j])
            probs.append(prob_origin_destination)

        probs = np.array(probs)

        for i, p_ij in enumerate(probs):
            id_i = edges[i][0]
            id_j = edges[i][1]
            od_matrix[id_i][id_j] = p_ij

        sum_odm = np.sum(od_matrix[id_i])
        if sum_odm > 0.0:
            od_matrix[id_i] /= sum_odm

    return od_matrix

def Gravity_od_matrix(spatial_tessellation, M):
    print('Computing origin-destination matrix via gravity model\n')

    n = len(spatial_tessellation)
    od_matrix = np.zeros((n, n))

    for id_i in tqdm(spatial_tessellation):  # original
        lat_i, lon_i, d_i = spatial_tessellation[id_i]['lat'], spatial_tessellation[id_i]['lng'], \
                            spatial_tessellation[id_i]['relevance']

        for id_j in spatial_tessellation:  # destination
            if id_j != id_i:
                lat_j, lon_j, d_j = spatial_tessellation[id_j]['lat'], spatial_tessellation[id_j]['lng'], \
                                    spatial_tessellation[id_j]['relevance']

                p_ij = (d_i * d_j) / (earth_distance((lat_i, lon_i), (lat_j, lon_j)) ** 2)  # gravity model
                od_matrix[id_i][id_j] = p_ij

        # normalization by row
        sum_odm = np.sum(od_matrix[id_i])  # free constrained
        if sum_odm > 0.0:
            od_matrix[id_i] /= sum_odm  # balanced factor

    return od_matrix

def PWO_od_matrix(spatial_tessellation, M):
    print('Computing origin-destination matrix via pwo model\n')

    ## 参数使用 beta 构建OD-matrx
    n = len(spatial_tessellation)
    od_matrix = np.zeros((n, n))

    for id_j in tqdm(spatial_tessellation):  # destination
        lat_j, lng_j, m_j = spatial_tessellation[id_j]['lat'], spatial_tessellation[id_j]['lng'], \
                            spatial_tessellation[id_j]['relevance']

        edges = []
        probs = []

        origins_and_distances = []
        for id_i in spatial_tessellation:  # destination
            if id_i != id_j:
                lat_i, lng_i, d_i = spatial_tessellation[id_i]['lat'], spatial_tessellation[id_i]['lng'], \
                                    spatial_tessellation[id_i]['relevance']
                origins_and_distances += \
                    [(id_i, earth_distance((lat_i, lng_i), (lat_j, lng_j)))]

        # sort the destinations by distance (from the closest to the farthest)
        origins_and_distances.sort(key=operator.itemgetter(1))

        sji = m_j
        # compute the normalization factor
        for id_i, _ in origins_and_distances:  # T_{ij} = O_i \\frac{1}{1 - \\frac{m_i}{M}}\\frac{m_i m_j}{(m_i + s_{ij})(m_i + m_j + s_{ij})}.
            m_i = spatial_tessellation[id_i]['relevance']
            sji += m_i

            # Compute denominator
            denom = 0
            denom_pop_in_radius = m_i
            for id_k in spatial_tessellation:
                m_k = spatial_tessellation[id_k]['relevance']

                denom_pop_in_radius += m_k
                if denom_pop_in_radius != 0 and id_k != id_i:
                    denom += m_k * (1.0 / denom_pop_in_radius - 1 / M)

            if sji != 0 and M != 0 and denom != 0:
                prob_origin_destination = m_j * (1.0 / sji - 1 / M) / denom
            else:
                prob_origin_destination = 0

            edges += [[id_i, id_j]]
            probs.append(prob_origin_destination)

        probs = array(probs)

        for i, p_ij in enumerate(probs):
            id_i = edges[i][0]
            id_j = edges[i][1]
            od_matrix[id_i][id_j] = p_ij

        # normalization by row
        sum_odm = np.sum(od_matrix[id_i])  # free constrained
        if sum_odm > 0.0:
            od_matrix[id_i] /= sum_odm  # balanced factor

    return od_matrix

def load_spatial_tessellation(tessellation):
    # relevance: population
    M = 0
    spatial_tessellation = {}
    f = np.array(tessellation)

    for line in f:
        i = int(line[0])
        relevance = line[3]
        if relevance == 0:
            relevance= 10e-1
        spatial_tessellation[i] = {'lat': float(line[1]),
                                    'lng': float(line[2]),
                                    'relevance': relevance}

        M += relevance

    return spatial_tessellation, M

if __name__ == '__main__':
    locations = [ "NYC"]
    models = ['UO', 'Radiation', 'OPS', 'PWO', 'Gravity', 'PDF', 'Rank']

    for location in locations:
        tessellation = gpd.read_file("../data/grid_map/"+ location +"/" + location + ".shp")

        spatial_tessellation, M = load_spatial_tessellation(tessellation)
        for model in models:
            od_matrix = eval(model+'_od_matrix(spatial_tessellation, M=M)')
            with open("../data/OD_matrix(NYC)/" + model + ".pkl", 'wb') as f:
                pickle.dump(od_matrix, f)
            f.close()