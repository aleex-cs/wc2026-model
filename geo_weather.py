import json
import math
from pathlib import Path
import numpy as np

# Datos climáticos de junio/julio (verano boreal)
# T_med: Temperatura promedio (Celsius), Hum: Humedad relativa (%), Alt: Altitud (metros)
VENUES_2026 = {
    # MÉXICO
    'Mexico City':  {'T_med': 19, 'Hum': 60, 'Alt': 2240},
    'Guadalajara':  {'T_med': 22, 'Hum': 65, 'Alt': 1566},
    'Monterrey':    {'T_med': 28, 'Hum': 60, 'Alt': 540},
    # CANADÁ
    'Toronto':      {'T_med': 21, 'Hum': 68, 'Alt': 76},
    'Vancouver':    {'T_med': 18, 'Hum': 65, 'Alt': 0},
    # USA
    'New York':     {'T_med': 25, 'Hum': 65, 'Alt': 10},
    'Los Angeles':  {'T_med': 22, 'Hum': 65, 'Alt': 89},
    'Dallas':       {'T_med': 30, 'Hum': 60, 'Alt': 131},
    'Miami':        {'T_med': 29, 'Hum': 75, 'Alt': 2},
    'Atlanta':      {'T_med': 27, 'Hum': 68, 'Alt': 320},
    'Houston':      {'T_med': 29, 'Hum': 70, 'Alt': 15},
    'Seattle':      {'T_med': 18, 'Hum': 65, 'Alt': 50},
    'San Francisco':{'T_med': 15, 'Hum': 75, 'Alt': 16},
    'Boston':       {'T_med': 23, 'Hum': 65, 'Alt': 4},
    'Philadelphia': {'T_med': 25, 'Hum': 60, 'Alt': 12},
    'Kansas City':  {'T_med': 26, 'Hum': 65, 'Alt': 277},
}

# Proxy para estimar altitud y clima de los equipos según su origen (capital o ciudad principal)
# Si no está en la base de datos de json, usamos valores por defecto.
DEFAULT_COUNTRY_WEATHER = {'T_med': 20, 'Hum': 60, 'Alt': 100}

# Cargar coordenadas (descargadas previamente)
def load_country_coords():
    coords_path = Path("data/country_coords.json")
    if not coords_path.exists():
        return {}
    with open(coords_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    mapping = {}
    for item in data.get('ref_country_codes', []):
        mapping[item['country']] = {
            'lat': item['latitude'],
            'lon': item['longitude']
        }
    
    # Añadir alias comunes si es necesario
    alias = {
        'United States': 'United States of America',
        'England': 'United Kingdom',
        'Scotland': 'United Kingdom',
        'Wales': 'United Kingdom',
        'South Korea': 'Korea, Republic of',
        'North Korea': 'Korea, Democratic People\'s Republic of',
        'Iran': 'Iran, Islamic Republic of',
        'Russia': 'Russian Federation',
        'Ivory Coast': 'Côte d\'Ivoire',
        'Cape Verde': 'Cabo Verde'
    }
    final_mapping = {}
    for k, v in mapping.items():
        final_mapping[k] = v
    for k, v in alias.items():
        if v in mapping:
            final_mapping[k] = mapping[v]
            
    return final_mapping

COUNTRY_COORDS = load_country_coords()

def haversine(lat1, lon1, lat2, lon2):
    """
    Calcula la distancia de gran círculo entre dos puntos en la tierra (en km).
    """
    R = 6371.0 # Radio de la tierra en km
    
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    
    return R * c

def get_travel_distance(team, host_lat, host_lon):
    """
    Calcula la distancia desde la capital del equipo hasta la sede en km.
    """
    if team in COUNTRY_COORDS:
        t_lat = COUNTRY_COORDS[team]['lat']
        t_lon = COUNTRY_COORDS[team]['lon']
        return haversine(t_lat, t_lon, host_lat, host_lon)
    return 0.0 # Si no hay datos, asumimos 0 (o la media) para no castigar artificialmente

def get_acclimatization_penalty(team, match_alt, match_temp, match_hum):
    """
    Calcula una penalización de aclimatación base en la altitud, temp y humedad.
    Equipos de altura (Bolivia, Ecuador, México) no sufren en altura.
    """
    # Proxies de altitud media de la capital (simplificado)
    high_altitude_teams = ['Bolivia', 'Ecuador', 'Mexico', 'Colombia', 'Peru']
    
    penalty = 0.0
    
    # Penalización por altitud
    if match_alt > 1500:
        if team not in high_altitude_teams:
            # Penalización escalonada
            penalty += (match_alt - 1500) / 1000.0 * 0.5 # Ej: 2500m -> +0.5
            
    # Penalización por calor extremo / humedad
    if match_temp > 28 and match_hum > 65:
        # Equipos europeos/norteños sufren más en calor+humedad (aproximación)
        northern_teams = ['England', 'Germany', 'Sweden', 'Norway', 'Canada', 'Denmark', 'Iceland', 'Finland']
        if team in northern_teams:
            penalty += 0.3
            
    return penalty
