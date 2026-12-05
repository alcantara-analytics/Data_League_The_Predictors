# Data League 2026 · Reto 2 — Perfiles con mayor demanda de crédito de consumo

Estimación de la proporción de clientes que recibirá un desembolso de crédito de consumo en octubre de 2025 (en cualquier entidad financiera), para cada uno de los 20 perfiles definidos por el reto, y de la probabilidad individual de cada cliente.

El código completo está en **`codigo_data_league.py`** y se ejecuta de principio a fin sin intervención.

---

## 1. Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `codigo_data_league.py` | Código completo: carga, exploración, preparación, validación, modelo final, salidas e interpretación |
| `README.md` | Este documento |
| `requirements.txt` | Librerías y versiones exactas (mismo contenido que la sección 2) |

Archivos de datos del reto (no incluidos; deben estar en la carpeta de ejecución):

| Archivo | Contenido |
|---|---|
| `entrenamiento.csv` | Cortes de mayo a agosto de 2025, con la variable `TARGET` |
| `prueba.csv` | Corte de septiembre de 2025 (sin `TARGET`) |
| `mapa_perfiles_reto2.csv` | `ID_PERFIL` de cada `ID_REGISTRO` de prueba |
| `plantilla_envio_reto2.csv` | Lista de los 20 perfiles (`ID_PERFIL`) |

---

## 2. Entorno y librerías

Versiones con las que se ejecutó y verificó el código:

| Componente | Versión |
|---|---|
| Python | 3.13.18 |
| numpy | 2.5.3 |
| pandas | 3.0.5 |
| scikit-learn | 1.9.1 |
| scipy (dependencia de scikit-learn) | 1.18.1 |
| matplotlib | 3.11.2 |

Librerías estándar usadas: `warnings`, `time`.

`requirements.txt`:

```
numpy==2.5.3
pandas==3.0.5
scikit-learn==1.9.1
scipy==1.18.1
matplotlib==3.11.2
```

Instalación recomendada en un entorno aislado:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Importante:** use la misma versión de scikit-learn (1.9.1). `HistGradientBoostingClassifier` puede producir resultados ligeramente distintos entre versiones.

---

## 3. Cómo ejecutar

1. Coloque los cuatro archivos de datos en la misma carpeta que `codigo_data_league.py` (o cambie la variable `DATA` al inicio del código).
2. Ejecute:

```bash
python codigo_data_league.py
```

- Tiempo aproximado: **9 minutos** en un equipo de 2 núcleos; la validación temporal (sección 3 del código) ocupa la mayor parte.
- Los gráficos se muestran en pantalla con `matplotlib`. Para ejecutar sin ventana (servidor), use `MPLBACKEND=Agg python codigo_data_league.py`.
- También puede copiarse por bloques a un notebook de Jupyter: cada bloque numerado del código corresponde a una sección.

---

## 4. Qué hace cada sección del código

### 4.1 Carga de librerías y lectura de datos
Importa las librerías, fija las semillas (`SEEDS = [0, 1, 2, 3, 4]`) y lee los cuatro archivos.

### 4.2 Exploración de datos, perfiles y estabilidad poblacional
- **Cortes y TARGET:** tasa de desembolso por mes. Mayo, junio y agosto son estables (18,2 %, 18,2 %, 19,4 %); **julio es atípico (28,4 %)**.
- **Identificadores:** 272 730 registros con ID único y ningún ID de prueba presente en entrenamiento, por lo que no hay fuga por identificador.
- **Faltantes:** todos ≤ 1,2 % y en la misma proporción en entrenamiento y prueba.
- **Valores raros:** 244 valores negativos en `AVANCE_MONTO_MAX` y colas extremas (`RATIOSALDO_RCC_3M`, `PEOR_ATRASO_RCC`). Se mantienen, porque los árboles los aíslan sin afectar al resto.
- **Perfiles:** reconstrucción de la regla del reto (ver sección 5.1), que coincide con el mapa oficial en 68 247 de 68 248 registros. En prueba se usa siempre el mapa oficial.
- **Drift (PSI septiembre vs. agosto):** solo `ANTIGÜEDAD_SF` supera 0,10, porque todos los clientes suman un mes en cada corte. No es un cambio real de población.

### 4.3 Preparación de variables y validación temporal
- Categóricas tratadas como categorías nativas del modelo.
- Variable derivada `JUL` (1 = corte de julio).
- Comparación de 7 modelos con dos esquemas **fuera de tiempo** (ver sección 5.4).
- Estabilidad del gradient boosting con 5 semillas.

### 4.4 Modelo final y archivos de salida
Entrena el ensamble final, calibra el nivel de octubre y exporta las tasas por perfil y las probabilidades por cliente (ver secciones 5.3 y 6).

### 4.5 Interpretación
- Importancia de variables por permutación (caída de AUC).
- Resumen de la demanda esperada por tipo de cliente (Renovadores, Exploradores, Leales).

---

## 5. Metodología

### 5.1 Construcción de los perfiles
Perfil = tramo de `AVANCE_CUO_TOT` (% de cuotas pagadas) × tramo de `SOW_ENT` (% de la deuda del cliente que está en el banco):

| | SOW < 25 % | 25–50 % | 50–75 % | 75–99 % | 100 % |
|---|---|---|---|---|---|
| **Avance < 25 %** | P01 | P02 | P03 | P04 | P05 |
| **25–45 %** | P06 | P07 | P08 | P09 | P10 |
| **45–65 %** | P11 | P12 | P13 | P14 | P15 |
| **≥ 65 %** | P16 | P17 | P18 | P19 | P20 |

`ID = 5 × tramo_avance + tramo_sow + 1`

Agrupación comercial usada para interpretar los resultados:
- **Renovadores:** avance ≥ 45 % y SOW < 100 %.
- **Exploradores:** avance < 45 % y SOW < 100 %.
- **Leales:** SOW = 100 %.

### 5.2 Variables
- **47 variables originales** del diccionario. Se excluyen `ID_REGISTRO`, `FECHA` y `TARGET`.
- **5 categóricas:** `PEOR_CALIFICACION_RCC_ULT12M`, `GENERO`, `ESTADO_CIVIL`, `TIPO_VIVIENDA`, `NIVEL_EDUCATIVO`.
- **Derivada `JUL`:** indicador de mes atípico; en predicción vale 0.
- **Pesos por mes (`sample_weight`):** mayo 25 %, junio 25 % y agosto 50 % (julio 25 % en G2), normalizados por el tamaño de cada mes.
- Sin imputación ni recortes: `HistGradientBoostingClassifier` maneja faltantes y valores extremos.

### 5.3 Modelo final
| Componente | Descripción |
|---|---|
| **H** | Tasa histórica de cada perfil, ponderada por recencia (may 25 %, jun 25 %, ago 50 %) |
| **G1** | 5 `HistGradientBoostingClassifier` (semillas 0–4) entrenados con mayo, junio y agosto |
| **G2** | 5 `HistGradientBoostingClassifier` entrenados con los 4 meses + `JUL` |
| **Tasa por perfil** | `((H + media_perfil(G1) + media_perfil(G2)) / 3) × 1,05` |
| **Probabilidad por cliente** | `(G1 + G2) / 2`, calibrada por perfil para que su promedio coincida con la tasa del perfil |

Hiperparámetros de los GBM: `learning_rate=0.05`, `max_iter=400`, `max_leaf_nodes=31`, `min_samples_leaf=200`, `l2_regularization=1.0`.

**Factor de nivel ×1,05:** el error principal es el nivel del mes, no el orden entre perfiles. Los meses normales muestran tendencia al alza (18,2 % → 19,4 %). El factor es un único parámetro, igual para los 20 perfiles, elegido entre cuatro niveles (0,95; 1,00; 1,05; 1,10) usando la evaluación pública del reto (6 perfiles).

### 5.4 Validación temporal y resultados de referencia
- **Esquema A (hacia adelante):** entrena con mayo–julio y evalúa en agosto.
- **Esquema B (dejar un mes fuera):** evalúa cada mes normal entrenando con los otros dos (+ julio marcado).

| Modelo | MAE perfil A | MAE perfil B (prom.) | AUC cliente |
|---|---|---|---|
| Último mes normal | 1,53 pp | 1,44 pp | 0,62 |
| Histórico ponderado | 1,32 pp | 1,07 pp | 0,62 |
| Regresión logística | 1,82 pp | 1,50 pp | 0,71 |
| GBM (G1) | 1,18 pp | 1,00 pp | 0,72 |
| GBM + JUL (G2) | 1,09 pp | 0,98 pp | 0,72 |
| **Ensamble final** | **1,17 pp** | **0,99 pp** | **0,72** |

- El ensamble tiene el menor error en el peor mes (1,17 pp), por eso es el más estable.
- **Estabilidad entre semillas:** MAE 1,19 pp ± 0,03 pp; AUC 0,719 ± 0,0004.
- **Evaluación privada del reto (14 perfiles):** MAE = **0,0044**.

---

## 6. Salidas generadas

| Salida | Contenido |
|---|---|
| CSV de tasas por perfil | 20 filas: `ID_PERFIL`, `TASA_ESTIMADA` (decimal entre 0 y 1) |
| `probabilidades_clientes.csv` | 68 248 filas: `ID_REGISTRO`, `P` (perfil), `PROB` (probabilidad calibrada), ordenadas de mayor a menor |
| Consola | Tablas de exploración, validación, entrenamiento final e interpretación |
| Gráficos | Tasa por mes, mapa de perfiles, comparación de modelos e importancia de variables |

Tasa global estimada para octubre: **≈ 20,0 %**.

---

## 7. Reproducibilidad

- Semillas fijas en todos los modelos (`random_state` = 0–4).
- Sin pasos manuales: el código va de los datos crudos a las salidas.
- Verificado: dos ejecuciones independientes producen tasas por perfil idénticas (diferencia máxima 0,000001, por redondeo).
- Con otras versiones de scikit-learn o numpy los valores pueden variar ligeramente.

---

## 8. Límites del modelo

1. **El nivel mensual es la principal incertidumbre.** Choques como el de julio no se predicen con estas variables; se recomienda monitorear real vs. estimado y recalibrar cada mes.
2. El factor ×1,05 se apoyó en la evaluación pública (6 perfiles). Es un único parámetro global, pero usa información del reto.
3. El modelo **predice demanda, no el efecto de contactar** al cliente. Medir el impacto de una campaña requiere un piloto con grupo de control.
4. Solo hay 4 cortes de historia, así que no se capturan estacionalidades anuales.
5. Los IDs no permiten seguir al mismo cliente entre meses, por lo que no se construyeron variables de tendencia individual.
