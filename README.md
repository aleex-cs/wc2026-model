# Modelo predictivo del Mundial 2026

Modelo de partidos internacionales y simulador Monte Carlo del Mundial 2026: probabilidad de victoria, empate o derrota en cada partido, y de que cada selección pase de ronda o gane el torneo.

*A match-outcome model for international football and a Monte Carlo simulator of the 2026 World Cup. Notebook and comments are in Spanish.*

![Análisis de errores en Qatar 2022](data/error_analysis_qatar2022.png)

## Qué hace

- **Datos:** unos 21.000 partidos internacionales no amistosos desde 1990, del conjunto público [international football results](https://github.com/martj42/international_results) (CC0).
- **38 variables:** Elo dinámico con factor K según la importancia del torneo, forma en los últimos 5 y 10 partidos, rachas, historial directo, localía y variables temporales, geográficas y de torneo. Todas se calculan solo con información anterior a cada partido.
- **Modelo:** ensemble de XGBoost y LightGBM (versiones estándar y con pesos de clase), con probabilidades calibradas y evaluadas con log-loss y Brier score.
- **Validación en dos Mundiales:** el modelo se entrena solo con datos previos a cada torneo.

| Torneo | Partidos | Accuracy | Recall de empates | Brier |
|---|---|---|---|---|
| Qatar 2022 | 63 | 49,2 % | 40,0 % | 0,216 |
| Rusia 2018 | 64 | 50,0 % | 23,1 % | |

  La referencia "gana siempre el local" acierta en torno al 44 %.
- **Ablación:** se probaron la distancia de viaje y el clima de cada sede, una ventana de datos desde 2006 y una red neuronal (MLP). Ninguna variante mejora al modelo base en los dos Mundiales, y el cuaderno lo documenta.
- **Simulador:** `mundial2026.py` encapsula las variables, el ensemble y un simulador Monte Carlo del torneo completo con los grupos oficiales, cuadro de 32, prórroga y penaltis, y un ajuste de altitud para Ciudad de México.

## Estructura

| Archivo | Contenido |
|---|---|
| `modelo_mundial2026.ipynb` | Cuaderno completo: datos, variables, entrenamiento, evaluación, ablación y simulación |
| `mundial2026.py` | Módulo de predicción (`predict_match`) y simulador del torneo (`TorneoSimulador`) |
| `geo_weather.py` | Distancias entre países y clima y altitud de las sedes de 2026 |
| `data/` | Resultados históricos, coordenadas de las selecciones y figuras |

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
jupyter notebook modelo_mundial2026.ipynb
```

El cuaderno entrena los modelos y los guarda en `models/`, que es lo que carga `mundial2026.py`:

```python
import mundial2026
mundial2026.load_environment()
mundial2026.predict_match("Spain", "Argentina")
```
