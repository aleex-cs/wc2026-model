"""
mundial2026.py
================
Módulo de predicción y simulación para el Mundial 2026.

Contiene:
  - Carga de modelos (ensemble XGBoost + LightGBM, + MLP experimental)
  - Cálculo de features de un partido (ELO, forma, H2H, etc.)
  - predict_match(): predicción de un partido concreto
  - TorneoSimulador: simulador Monte Carlo del torneo completo
  - Ajuste heurístico de altitud (efecto Ciudad de México, opcional)

Uso típico desde Jupyter:
    import mundial2026
    mundial2026.load_environment()
    mundial2026.predict_match('Spain', 'Argentina')
"""

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
from itertools import permutations
from collections import Counter

MODEL_DIR = Path("models")

# ── Variables globales (pobladas por load_environment) ──────────────────────
ensemble_models = {}
ensemble_meta   = {}
elo_final       = {}
df_model        = None


def load_environment():
    """Carga modelos, metadatos, ELO ratings y el dataframe histórico."""
    global ensemble_models, ensemble_meta, elo_final, df_model

    if not MODEL_DIR.exists():
        print("⚠️  No se encontró la carpeta 'models/'. Ejecuta primero el notebook de entrenamiento.")
        return False

    with open(MODEL_DIR / "ensemble_meta.json") as f:
        ensemble_meta = json.load(f)
    with open(MODEL_DIR / "elo_ratings.json") as f:
        elo_final = json.load(f)

    df_path = MODEL_DIR / "df_model_full.parquet"
    if df_path.exists():
        df_model = pd.read_parquet(df_path)

    ensemble_models.clear()
    for name in ['xgb_std', 'lgb_std', 'xgb_bal', 'lgb_bal', 'mlp_std']:
        p = MODEL_DIR / f"{name}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                ensemble_models[name] = pickle.load(f)

    print(f"✅  Entorno cargado: {len(ensemble_models)} modelos, "
          f"{len(elo_final)} equipos con ELO, df_model={'OK' if df_model is not None else 'NO'}")
    return True


# ── 1. CONSTANTES: ELO, confederaciones, importancia de torneos ─────────────
ELO_BASE     = 1500
ELO_HOME_ADV = 80

TOURNAMENT_IMPORTANCE = {
    'FIFA World Cup': 5,
    'UEFA Euro': 4, 'Copa América': 4,
    'AFC Asian Cup': 3, 'Africa Cup of Nations': 3, 'CONCACAF Gold Cup': 3,
    'FIFA World Cup qualification': 3,
    'UEFA Euro qualification': 2, 'Copa América qualification': 2,
    'AFC Asian Cup qualification': 2, 'Africa Cup of Nations qualification': 2,
    'UEFA Nations League': 2, 'Confederations Cup': 3,
}

CONFEDERATIONS = {
    'Spain':'UEFA','Germany':'UEFA','France':'UEFA','England':'UEFA',
    'Italy':'UEFA','Portugal':'UEFA','Netherlands':'UEFA','Belgium':'UEFA',
    'Croatia':'UEFA','Denmark':'UEFA','Sweden':'UEFA','Norway':'UEFA',
    'Switzerland':'UEFA','Austria':'UEFA','Poland':'UEFA','Czech Republic':'UEFA',
    'Hungary':'UEFA','Romania':'UEFA','Serbia':'UEFA','Ukraine':'UEFA',
    'Russia':'UEFA','Turkey':'UEFA','Greece':'UEFA','Scotland':'UEFA',
    'Wales':'UEFA','Northern Ireland':'UEFA','Republic of Ireland':'UEFA',
    'Slovakia':'UEFA','Slovenia':'UEFA','Bosnia and Herzegovina':'UEFA',
    'North Macedonia':'UEFA','Albania':'UEFA','Kosovo':'UEFA','Montenegro':'UEFA',
    'Iceland':'UEFA','Finland':'UEFA','Georgia':'UEFA','Armenia':'UEFA',
    'Azerbaijan':'UEFA','Belarus':'UEFA','Moldova':'UEFA','Cyprus':'UEFA',
    'Luxembourg':'UEFA','Malta':'UEFA','Faroe Islands':'UEFA','Estonia':'UEFA',
    'Latvia':'UEFA','Lithuania':'UEFA','Andorra':'UEFA','San Marino':'UEFA',
    'Liechtenstein':'UEFA','Kazakhstan':'UEFA','Gibraltar':'UEFA','Bulgaria':'UEFA',
    'Brazil':'CONMEBOL','Argentina':'CONMEBOL','Uruguay':'CONMEBOL',
    'Colombia':'CONMEBOL','Chile':'CONMEBOL','Ecuador':'CONMEBOL',
    'Peru':'CONMEBOL','Paraguay':'CONMEBOL','Bolivia':'CONMEBOL','Venezuela':'CONMEBOL',
    'Mexico':'CONCACAF','United States':'CONCACAF','Canada':'CONCACAF',
    'Costa Rica':'CONCACAF','Honduras':'CONCACAF','Jamaica':'CONCACAF',
    'El Salvador':'CONCACAF','Panama':'CONCACAF','Trinidad and Tobago':'CONCACAF',
    'Guatemala':'CONCACAF','Haiti':'CONCACAF','Cuba':'CONCACAF',
    'Curacao':'CONCACAF','Curaçao':'CONCACAF',
    'Senegal':'CAF','Morocco':'CAF','Nigeria':'CAF','Cameroon':'CAF',
    'Ghana':'CAF','Ivory Coast':'CAF',"Cote d'Ivoire":'CAF',"Côte d'Ivoire":'CAF',
    'Egypt':'CAF','Tunisia':'CAF','Algeria':'CAF','South Africa':'CAF','Mali':'CAF',
    'Burkina Faso':'CAF','Zambia':'CAF','Zimbabwe':'CAF','Kenya':'CAF','Ethiopia':'CAF',
    'DR Congo':'CAF','Congo':'CAF','Angola':'CAF','Mozambique':'CAF','Cape Verde':'CAF',
    'Japan':'AFC','South Korea':'AFC','Iran':'AFC','Saudi Arabia':'AFC',
    'Australia':'AFC','Iraq':'AFC','United Arab Emirates':'AFC','Uzbekistan':'AFC',
    'Qatar':'AFC','Bahrain':'AFC','Oman':'AFC','China PR':'AFC','China':'AFC',
    'Vietnam':'AFC','Thailand':'AFC','Indonesia':'AFC','Malaysia':'AFC','India':'AFC',
    'Jordan':'AFC','Syria':'AFC','Palestine':'AFC','Yemen':'AFC','Kuwait':'AFC',
    'New Zealand':'OFC','Fiji':'OFC','Papua New Guinea':'OFC',
}

GRUPOS_MUNDIAL_2026 = {
    'A': ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    'B': ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    'C': ["Brazil", "Morocco", "Haiti", "Scotland"],
    'D': ["United States", "Paraguay", "Australia", "Turkey"],
    'E': ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    'F': ["Netherlands", "Japan", "Sweden", "Tunisia"],
    'G': ["Belgium", "Egypt", "Iran", "New Zealand"],
    'H': ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    'I': ["France", "Senegal", "Iraq", "Norway"],
    'J': ["Argentina", "Algeria", "Austria", "Jordan"],
    'K': ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    'L': ["England", "Croatia", "Ghana", "Panama"],
}


def get_confed(team):
    return CONFEDERATIONS.get(team, 'OTHER')


def get_importance(t):
    for key, val in TOURNAMENT_IMPORTANCE.items():
        if key.lower() in str(t).lower():
            return val
    return 1


# ── 2. AJUSTE HEURÍSTICO DE ALTITUD (no aprendido por el modelo) ────────────
# Efecto bien documentado: equipos no aclimatados rinden peor a >1500m
# (p.ej. Ciudad de México, 2240m, sede de varios partidos del Grupo A en 2026).
# Esto NO forma parte del modelo entrenado (los datos de Qatar/Rusia no tienen
# variación de altitud); es un ajuste manual que puedes activar al simular
# partidos concretos.
HIGH_ALTITUDE_TEAMS = {'Bolivia', 'Ecuador', 'Mexico', 'Colombia', 'Peru'}


def apply_altitude_adjustment(proba, home_team, away_team, altitude_m=0):
    """Ajusta [P(H),P(D),P(A)] si el partido se juega a >1500m y uno de los
    equipos no está aclimatado a la altura. ~4% de probabilidad por cada
    1000m por encima de 1500m, a favor del equipo aclimatado."""
    if altitude_m <= 1500:
        return proba
    extra = (altitude_m - 1500) / 1000.0 * 0.04
    adj = np.array(proba, dtype=float)

    home_adapted = home_team in HIGH_ALTITUDE_TEAMS
    away_adapted = away_team in HIGH_ALTITUDE_TEAMS
    if home_adapted and not away_adapted:
        shift = min(extra, adj[2] + adj[1] * 0.5)
        adj[0] += shift; adj[2] -= shift * 0.7; adj[1] -= shift * 0.3
    elif away_adapted and not home_adapted:
        shift = min(extra, adj[0] + adj[1] * 0.5)
        adj[2] += shift; adj[0] -= shift * 0.7; adj[1] -= shift * 0.3

    adj = np.clip(adj, 1e-6, None)
    return adj / adj.sum()


# ── 3. EXTRACCIÓN DE FEATURES DE UN PARTIDO ─────────────────────────────────
def get_team_snapshot(team, before_date):
    """Forma reciente + ELO de un equipo justo antes de una fecha."""
    defaults = {
        'pts_form5': 0.4, 'gf_form5': 1.0, 'gc_form5': 1.0, 'unbeaten5': 0,
        'pts_form10': 0.4, 'gf_form10': 1.0, 'gc_form10': 1.0,
        'draw_rate5': 0.25, 'win_rate5': 0.35,
        'elo': elo_final.get(team, ELO_BASE),
    }
    if df_model is None:
        return defaults

    before_date = pd.Timestamp(before_date)
    mask = ((df_model['home_team'] == team) | (df_model['away_team'] == team)) & \
           (df_model['date'] < before_date)
    sub = df_model[mask].sort_values('date')
    if len(sub) == 0:
        return defaults

    last = sub.iloc[-1]
    prefix = 'home_' if last['home_team'] == team else 'away_'
    return {
        'pts_form5'  : last.get(f'{prefix}pts_form5',   defaults['pts_form5']),
        'gf_form5'   : last.get(f'{prefix}gf_form5',    defaults['gf_form5']),
        'gc_form5'   : last.get(f'{prefix}gc_form5',    defaults['gc_form5']),
        'unbeaten5'  : last.get(f'{prefix}unbeaten5',   defaults['unbeaten5']),
        'pts_form10' : last.get(f'{prefix}pts_form10',  defaults['pts_form10']),
        'gf_form10'  : last.get(f'{prefix}gf_form10',   defaults['gf_form10']),
        'gc_form10'  : last.get(f'{prefix}gc_form10',   defaults['gc_form10']),
        'draw_rate5' : last.get(f'{prefix}draw_rate5',  defaults['draw_rate5']),
        'win_rate5'  : last.get(f'{prefix}win_rate5',   defaults['win_rate5']),
        'elo'        : elo_final.get(team, ELO_BASE),
    }


def get_h2h(home_team, away_team, before_date, n_recent=10):
    """Histórico de enfrentamientos directos antes de una fecha."""
    default = {'h2h_home_wins': 0.33, 'h2h_draws': 0.34, 'h2h_away_wins': 0.33, 'h2h_n': 0}
    if df_model is None:
        return default

    before_date = pd.Timestamp(before_date)
    mask = (((df_model['home_team'] == home_team) & (df_model['away_team'] == away_team)) |
            ((df_model['home_team'] == away_team) & (df_model['away_team'] == home_team))) & \
           (df_model['date'] < before_date)
    sub = df_model[mask].sort_values('date').tail(n_recent)
    if len(sub) == 0:
        return default

    hw = dw = aw = 0
    for _, r in sub.iterrows():
        if r['result'] == 'D':
            dw += 1
        elif (r['home_team'] == home_team and r['result'] == 'H') or \
             (r['away_team'] == home_team and r['result'] == 'A'):
            hw += 1
        else:
            aw += 1
    n = len(sub)
    return {'h2h_home_wins': hw/n, 'h2h_draws': dw/n, 'h2h_away_wins': aw/n, 'h2h_n': n}


def build_match_features(home_team, away_team, tournament='FIFA World Cup',
                          neutral=True, date='2026-06-01'):
    """Construye la fila de features (38 cols) para un partido hipotético."""
    _date = pd.Timestamp(date)
    fh = get_team_snapshot(home_team, _date)
    fa = get_team_snapshot(away_team, _date)
    h2h = get_h2h(home_team, away_team, _date)

    elo_h, elo_a = fh['elo'], fa['elo']
    elo_diff = elo_h - elo_a
    elo_diff_adj = elo_diff if neutral else elo_diff + ELO_HOME_ADV

    row = {
        'elo_home_before': elo_h, 'elo_away_before': elo_a,
        'elo_diff': elo_diff, 'elo_diff_adj': elo_diff_adj,
        'home_pts_form5': fh['pts_form5'],  'home_gf_form5': fh['gf_form5'],
        'home_gc_form5':  fh['gc_form5'],   'home_unbeaten5': fh['unbeaten5'],
        'away_pts_form5': fa['pts_form5'],  'away_gf_form5': fa['gf_form5'],
        'away_gc_form5':  fa['gc_form5'],   'away_unbeaten5': fa['unbeaten5'],
        'home_pts_form10': fh['pts_form10'], 'home_gf_form10': fh['gf_form10'], 'home_gc_form10': fh['gc_form10'],
        'away_pts_form10': fa['pts_form10'], 'away_gf_form10': fa['gf_form10'], 'away_gc_form10': fa['gc_form10'],
        'home_draw_rate5': fh['draw_rate5'], 'away_draw_rate5': fa['draw_rate5'],
        'home_win_rate5':  fh['win_rate5'],  'away_win_rate5': fa['win_rate5'],
        'tournament_importance': get_importance(tournament),
        'month': _date.month, 'dow': _date.dayofweek,
        'is_summer': int(_date.month in [6,7,8]), 'is_weekend': int(_date.dayofweek >= 5),
        'neutral': int(neutral), 'home_days_rest': 5, 'away_days_rest': 5,
        'home_games_in_tournament': 0, 'away_games_in_tournament': 0,
        'h2h_home_wins': h2h['h2h_home_wins'], 'h2h_draws': h2h['h2h_draws'],
        'h2h_away_wins': h2h['h2h_away_wins'], 'h2h_n': h2h['h2h_n'],
        'same_confed': int(get_confed(home_team) == get_confed(away_team)),
        'defensive_match': int(fh['gc_form10'] < 1.0 and fa['gc_form10'] < 1.0),
        'balanced_match': int(abs(elo_diff) < 100),
    }

    df_row = pd.DataFrame([row])
    cols_needed = ensemble_meta.get('feature_cols', list(row.keys()))
    for c in cols_needed:
        if c not in df_row.columns:
            df_row[c] = 0.0
    return df_row[cols_needed]


# ── 4. PREDICCIÓN CON EL ENSEMBLE ────────────────────────────────────────────
def ensemble_proba(X, mlp_weight=None):
    """
    Combina los modelos cargados:
      - xgb_std + lgb_std  -> grupo "estándar"  (peso 1-blend_w)
      - xgb_bal + lgb_bal  -> grupo "balanceado" (peso blend_w, mejora recall de empates)
      - mlp_std (opcional) -> ponderado dentro del grupo estándar

    mlp_weight: fracción del grupo "estándar" que ocupa la red neuronal
                (0 = no se usa). Por defecto se lee de ensemble_meta
                (0.0 -> la MLP NO mejoró la accuracy en validación, ver notebook).
    """
    blend_w = ensemble_meta.get('blend_w', 0.55)
    if mlp_weight is None:
        mlp_weight = ensemble_meta.get('mlp_weight', 0.0)

    if not ensemble_models:
        n = len(X)
        return np.tile([0.33, 0.34, 0.33], (n, 1))

    raw_std = 0.5 * ensemble_models['xgb_std'].predict_proba(X) + \
              0.5 * ensemble_models['lgb_std'].predict_proba(X)

    if mlp_weight > 0 and 'mlp_std' in ensemble_models:
        mlp_p = ensemble_models['mlp_std'].predict_proba(X)
        raw_std = (1 - mlp_weight) * raw_std + mlp_weight * mlp_p

    raw_bal = 0.5 * ensemble_models['xgb_bal'].predict_proba(X) + \
              0.5 * ensemble_models['lgb_bal'].predict_proba(X)

    blend = (1 - blend_w) * raw_std + blend_w * raw_bal
    return blend / blend.sum(axis=1, keepdims=True)


def predict_match(home_team, away_team, tournament='FIFA World Cup',
                   neutral=True, date='2026-06-01', altitude_m=0,
                   mlp_weight=None, verbose=False):
    """Predice un partido. `altitude_m`: altitud de la sede en metros
    (activa el ajuste heurístico si >1500m, p.ej. Ciudad de México=2240)."""
    X = build_match_features(home_team, away_team, tournament, neutral, date)
    proba = ensemble_proba(X, mlp_weight=mlp_weight)[0]

    if altitude_m and altitude_m > 1500:
        proba = apply_altitude_adjustment(proba, home_team, away_team, altitude_m)

    pred = int(np.argmax(proba))
    result = {
        'home_team': home_team, 'away_team': away_team,
        'prob_H': float(proba[0]), 'prob_D': float(proba[1]), 'prob_A': float(proba[2]),
        'prediction': {0: 'H', 1: 'D', 2: 'A'}[pred],
        'confidence': float(proba[pred]),
    }
    if verbose:
        print(f"{home_team} vs {away_team}: H={proba[0]:.1%} D={proba[1]:.1%} A={proba[2]:.1%} "
              f"-> {result['prediction']} ({result['confidence']:.1%})")
    return result


# ── 5. SIMULADOR MONTE CARLO ─────────────────────────────────────────────────
RONDAS = ['Dieciseisavos', 'Octavos', 'Cuartos', 'Semifinal', 'Final']


class TorneoSimulador:
    """Simulador del Mundial 2026 con caché de probabilidades precalculadas.

    Parámetros
    ----------
    grupos : dict {letra: [equipo, equipo, equipo, equipo]}
    altitude_overrides : dict opcional {(eq_a, eq_b): altitud_m} para aplicar
        el ajuste heurístico de altitud a partidos concretos (p.ej. partidos
        de México en Ciudad de México).
    """

    def __init__(self, grupos, altitude_overrides=None):
        self.grupos = grupos
        self.resultados_reales_grupos = {}
        self.resultados_reales_eliminatorias = {}
        self.pair_proba_cache = {}
        self.altitude_overrides = altitude_overrides or {}
        self.all_teams = [t for g in grupos.values() for t in g]

    def precalcular_probabilidades(self, date='2026-06-15', mlp_weight=None):
        """Precalcula [P(H),P(D),P(A)] para los 48*47 emparejamientos posibles
        (una sola llamada batch a cada modelo -> simulación rápida)."""
        print(f"⏳ Precalculando probabilidades para {len(self.all_teams)} equipos...")
        rows, pairs = [], []
        for a, b in permutations(self.all_teams, 2):
            X = build_match_features(a, b, neutral=True, date=date)
            rows.append(X.iloc[0])
            pairs.append((a, b))

        X_all = pd.DataFrame(rows)
        proba_all = ensemble_proba(X_all, mlp_weight=mlp_weight)

        self.pair_proba_cache = {}
        for i, (a, b) in enumerate(pairs):
            proba = proba_all[i]
            alt = self.altitude_overrides.get((a, b)) or self.altitude_overrides.get((b, a))
            if alt:
                proba = apply_altitude_adjustment(proba, a, b, alt)
            self.pair_proba_cache[(a, b)] = proba

        print(f"✅  {len(self.pair_proba_cache)} combinaciones precalculadas.")

    # ── Inyección de resultados reales (live tracking) ──────────────────────
    def set_resultado_grupo(self, eq_a, eq_b, ganador):
        """ganador: 'A' (gana eq_a), 'B' (gana eq_b) o 'Empate'."""
        self.resultados_reales_grupos[(eq_a, eq_b)] = ganador

    def set_resultado_eliminatoria(self, eq_a, eq_b, ganador, tipo='90min'):
        """tipo: '90min' | 'prorroga' | 'penales'."""
        self.resultados_reales_eliminatorias[(eq_a, eq_b)] = {'ganador': ganador, 'tipo': tipo}

    # ── Resultados de partidos ───────────────────────────────────────────────
    def resultado_partido_grupo(self, eq_a, eq_b):
        if (eq_a, eq_b) in self.resultados_reales_grupos:
            return self.resultados_reales_grupos[(eq_a, eq_b)]
        if (eq_b, eq_a) in self.resultados_reales_grupos:
            inv = self.resultados_reales_grupos[(eq_b, eq_a)]
            return 'B' if inv == 'A' else ('A' if inv == 'B' else 'Empate')

        proba = self.pair_proba_cache.get((eq_a, eq_b), [0.33, 0.34, 0.33])
        return np.random.choice(['A', 'Empate', 'B'], p=proba)

    def resultado_eliminatoria(self, eq_a, eq_b):
        if (eq_a, eq_b) in self.resultados_reales_eliminatorias:
            return self.resultados_reales_eliminatorias[(eq_a, eq_b)]
        if (eq_b, eq_a) in self.resultados_reales_eliminatorias:
            return self.resultados_reales_eliminatorias[(eq_b, eq_a)]

        proba = self.pair_proba_cache.get((eq_a, eq_b), [0.33, 0.34, 0.33])
        res = np.random.choice(['A', 'Empate', 'B'], p=proba)

        if res == 'A':
            return {'ganador': eq_a, 'tipo': '90min'}
        if res == 'B':
            return {'ganador': eq_b, 'tipo': '90min'}

        # Empate a 90' -> prórroga (~25% se decide ahí) -> si no, penales
        if np.random.rand() < 0.25:
            suma = proba[0] + proba[2]
            p_a = proba[0] / suma if suma > 0 else 0.5
            ganador = eq_a if np.random.rand() < p_a else eq_b
            return {'ganador': ganador, 'tipo': 'prorroga'}

        suma = proba[0] + proba[2]
        p_a = np.clip(0.5 + 0.5 * ((proba[0] - proba[2]) / suma) * 0.3 if suma > 0 else 0.5, 0.4, 0.6)
        ganador = eq_a if np.random.rand() < p_a else eq_b
        return {'ganador': ganador, 'tipo': 'penales'}

    # ── Fase de grupos ────────────────────────────────────────────────────────
    def simular_fase_grupos(self):
        primeros, segundos, terceros_data = {}, {}, []
        for letra, equipos in self.grupos.items():
            puntos = {eq: 0 for eq in equipos}
            for i in range(len(equipos)):
                for j in range(i+1, len(equipos)):
                    eq_a, eq_b = equipos[i], equipos[j]
                    res = self.resultado_partido_grupo(eq_a, eq_b)
                    if res == 'A':
                        puntos[eq_a] += 3
                    elif res == 'B':
                        puntos[eq_b] += 3
                    else:
                        puntos[eq_a] += 1
                        puntos[eq_b] += 1

            ranking = sorted(equipos, key=lambda x: (puntos[x], elo_final.get(x, 1500)), reverse=True)
            primeros[letra] = ranking[0]
            segundos[letra] = ranking[1]
            terceros_data.append({'grupo': letra, 'equipo': ranking[2],
                                   'puntos': puntos[ranking[2]], 'elo': elo_final.get(ranking[2], 1500)})
        return primeros, segundos, terceros_data

    @staticmethod
    def construir_dieciseisavos(primeros, segundos, mejores_terceros):
        t = mejores_terceros
        return [
            (primeros['A'], segundos['C']), (primeros['B'], segundos['F']),
            (primeros['D'], segundos['B']), (primeros['I'], segundos['D']),
            (segundos['A'], segundos['E']), (segundos['G'], segundos['I']),
            (segundos['H'], segundos['J']), (segundos['K'], segundos['L']),
            (primeros['C'], t[0]), (primeros['E'], t[1]),
            (primeros['F'], t[2]), (primeros['G'], t[3]),
            (primeros['H'], t[4]), (primeros['J'], t[5]),
            (primeros['K'], t[6]), (primeros['L'], t[7]),
        ]

    def simular_torneo_completo(self):
        primeros, segundos, terceros_data = self.simular_fase_grupos()

        df_t = pd.DataFrame(terceros_data).sort_values(['puntos','elo'], ascending=False)
        mejores_terceros = df_t['equipo'].head(8).tolist()
        np.random.shuffle(mejores_terceros)

        ronda_actual = self.construir_dieciseisavos(primeros, segundos, mejores_terceros)
        historial, bracket = [], {n: [] for n in RONDAS}
        ronda_idx = 0

        while True:
            ganadores = []
            for eq_a, eq_b in ronda_actual:
                r = self.resultado_eliminatoria(eq_a, eq_b)
                ganadores.append(r['ganador'])
                match_data = {'ronda': RONDAS[ronda_idx], 'equipo_a': eq_a, 'equipo_b': eq_b,
                               'ganador': r['ganador'], 'tipo': r['tipo']}
                historial.append(match_data)
                bracket[RONDAS[ronda_idx]].append(match_data)

            if len(ganadores) == 1:
                break
            ronda_actual = [(ganadores[i], ganadores[i+1]) for i in range(0, len(ganadores), 2)]
            ronda_idx += 1

        final_match = bracket['Final'][0]
        finalista_perdedor = (final_match['equipo_a'] if final_match['ganador'] != final_match['equipo_a']
                               else final_match['equipo_b'])

        return {
            'campeon': ganadores[0],
            'finalista': finalista_perdedor,
            'clasificados_grupos': list(primeros.values()) + list(segundos.values()),
            'historial': historial,
            'bracket': bracket,
        }

    def run_monte_carlo(self, n_sims=1000, seed=None):
        """Ejecuta n_sims simulaciones completas y devuelve un resumen agregado."""
        if seed is not None:
            np.random.seed(seed)
        campeones, finalistas, clasificados_h = [], [], []
        et_count = Counter()

        for _ in range(n_sims):
            r = self.simular_torneo_completo()
            campeones.append(r['campeon'])
            finalistas.append(r['finalista'])
            clasificados_h.append(r['clasificados_grupos'])
            for h in r['historial']:
                et_count[h['tipo']] += 1

        return {
            'campeones': campeones, 'finalistas': finalistas,
            'clasificados_h': clasificados_h, 'et_count': et_count, 'n_sims': n_sims,
        }


if __name__ == '__main__':
    load_environment()
    print("Mundial 2026 module loaded.")
