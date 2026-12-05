# 1. Carga de librerías y lectura de datos
# Configura el entorno de ejecución e importa los conjuntos de datos de entrenamiento, prueba, perfiles y plantilla.

import warnings, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
warnings.filterwarnings('ignore')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})

DATA  = '.'
SEEDS = [0, 1, 2, 3, 4]
T0 = time.time()
tr = pd.read_csv(f'{DATA}/entrenamiento.csv')
te = pd.read_csv(f'{DATA}/prueba.csv')
mp = pd.read_csv(f'{DATA}/mapa_perfiles_reto2.csv')
plantilla = pd.read_csv(f'{DATA}/plantilla_envio_reto2.csv')
print('entrenamiento:', tr.shape, '| prueba:', te.shape, '| mapa:', mp.shape)


# 2. Exploración de datos, perfiles y estabilidad poblacional
# Analiza la tasa objetivo mensual, valores nulos o extremos, reconstruye los 20 perfiles de clientes y evalúa el drift mediante PSI.

cortes = tr.groupby('FECHA').agg(clientes=('TARGET','size'), desembolsos=('TARGET','sum'), tasa=('TARGET','mean'))
cortes.loc['2025-09-30 (prueba)'] = [len(te), np.nan, np.nan]
print(cortes.round(4))

fig, ax = plt.subplots(figsize=(7,3))
t = tr.groupby('FECHA').TARGET.mean()
ax.bar(['May','Jun','Jul','Ago'], t.values, color=['#12a38a','#12a38a','#f2553a','#12a38a'])
for i,v in enumerate(t.values): ax.text(i, v+.004, f'{v:.1%}', ha='center', fontweight='bold')
ax.set_ylabel('Tasa de desembolso'); ax.set_title('Julio es atípico: la demanda salta ~55 % (desembolsos de agosto)')
ax.set_ylim(0,.33); plt.show()

print('Registros de entrenamiento:', len(tr), '| IDs únicos:', tr.ID_REGISTRO.nunique())
print('IDs de prueba que aparecen en entrenamiento:', te.ID_REGISTRO.isin(tr.ID_REGISTRO).sum())
print('Filas duplicadas (sin ID):', tr.drop(columns='ID_REGISTRO').duplicated().sum())

na = pd.DataFrame({'entrenamiento': tr.isna().mean(), 'prueba': te.isna().mean()})
na = na[(na > 0).any(axis=1)].sort_values('entrenamiento', ascending=False)
print((na * 100).round(2).rename(columns=lambda c: c + ' (%)'))

cols = ['AVANCE_MONTO_MAX','AVANCE_CUO_TOT','SOW_ENT','EDAD','INGRESO','RATIOSALDO_RCC_3M','PEOR_ATRASO_RCC','MESES_PENDIENTES_MAX','SALCAP_TOT_RCC']
raros = tr[cols].describe(percentiles=[.01,.5,.99]).T[['min','1%','50%','99%','max']]
raros['n_negativos'] = [(tr[c] < 0).sum() for c in cols]
print(raros.round(1))

print('AVANCE_MONTO_MAX negativo:', (tr.AVANCE_MONTO_MAX < 0).sum(), 'registros',
      f"| tasa TARGET en ellos: {tr.loc[tr.AVANCE_MONTO_MAX < 0,'TARGET'].mean():.1%} vs {tr.TARGET.mean():.1%} global")
print('RATIOSALDO_RCC_3M > 1000:', (tr.RATIOSALDO_RCC_3M > 1000).sum(), '| PEOR_ATRASO_RCC > 365 días:', (tr.PEOR_ATRASO_RCC > 365).sum())
print('Calificación SBS (12m):'); print(tr.groupby('PEOR_CALIFICACION_RCC_ULT12M').TARGET.agg(['size','mean']).round(3))

def perfil(df):
    a = np.select([df.AVANCE_CUO_TOT<25, df.AVANCE_CUO_TOT<45, df.AVANCE_CUO_TOT<65], [0,1,2], 3)
    s = np.select([df.SOW_ENT<25, df.SOW_ENT<50, df.SOW_ENT<75, df.SOW_ENT<100], [0,1,2,3], 4)
    return pd.Series([f'P{5*x+y+1:02d}' for x, y in zip(a, s)], index=df.index)

te = te.merge(mp, on='ID_REGISTRO', how='left')
print('Coincidencia de la regla con el mapa oficial:', f"{(perfil(te) == te.ID_PERFIL).mean():.5%}")
print(te.loc[perfil(te) != te.ID_PERFIL, ['ID_REGISTRO','AVANCE_CUO_TOT','SOW_ENT','ID_PERFIL']])
tr['P'] = perfil(tr); te['P'] = te.ID_PERFIL

R = tr.pivot_table(index='P', columns='FECHA', values='TARGET', aggfunc='mean')
mix = pd.concat([tr.groupby('FECHA').P.value_counts(normalize=True).unstack(0), te.P.value_counts(normalize=True).rename('2025-09-30')], axis=1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].imshow(R[['2025-05-31','2025-06-30','2025-08-31']].mean(1).values.reshape(4,5), cmap='Reds')
ax[0].set_xticks(range(5), ['<25','25-50','50-75','75-99','100']); ax[0].set_yticks(range(4), ['0-25','25-45','45-65','65+'])
ax[0].set_xlabel('SOW_ENT (% de deuda en el banco)'); ax[0].set_ylabel('AVANCE_CUO_TOT (%)'); ax[0].set_title('Tasa histórica por perfil (meses normales)')
for i in range(4):
    for j in range(5): ax[0].text(j, i, f"P{5*i+j+1:02d}\n{R[['2025-05-31','2025-06-30','2025-08-31']].mean(1).values[5*i+j]:.0%}", ha='center', va='center', fontsize=8)
for c in R.columns: ax[1].plot(R.index, R[c], marker='o', ms=3, label=c[:7])
ax[1].legend(fontsize=8); ax[1].set_title('Tasa por perfil y mes'); ax[1].tick_params(axis='x', rotation=90, labelsize=7)
plt.tight_layout(); plt.show()
print('Máx. diferencia de participación de un perfil entre septiembre y agosto:', f"{(mix['2025-09-30'] - mix['2025-08-31']).abs().max():.2%}")

def psi(a, b, bins=10):
    q = np.unique(np.nanquantile(a, np.linspace(0, 1, bins + 1)))
    if len(q) < 3: return 0.0
    pa = np.histogram(a[~np.isnan(a)], q)[0] / max((~np.isnan(a)).sum(), 1)
    pb = np.histogram(b[~np.isnan(b)], q)[0] / max((~np.isnan(b)).sum(), 1)
    pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))
ago = tr[tr.FECHA == '2025-08-31']
num = [c for c in tr.select_dtypes('number').columns if c not in ['TARGET']]
d = pd.Series({c: psi(ago[c].to_numpy(float), te[c].to_numpy(float)) for c in num}).sort_values(ascending=False)
print('Variables con PSI > 0,10:', list(d[d > .10].index) or 'ninguna')
print(d.head(8).round(4).to_frame('PSI sep vs ago'))


# 3. Preparación de variables y validación temporal de modelos
# Define las variables categóricas, crea el indicador de julio y evalúa distintos algoritmos fuera de tiempo para seleccionar el ensamble óptimo.

CAT = ['PEOR_CALIFICACION_RCC_ULT12M','GENERO','ESTADO_CIVIL','TIPO_VIVIENDA','NIVEL_EDUCATIVO']
for c in CAT:
    cats = pd.Categorical(pd.concat([tr[c], te[c]]).dropna().unique()).categories
    tr[c] = pd.Categorical(tr[c], categories=cats); te[c] = pd.Categorical(te[c], categories=cats)
FEATS  = [c for c in tr.columns if c not in ['ID_REGISTRO','FECHA','TARGET','P','ID_PERFIL']]
tr['JUL'] = (tr.FECHA == '2025-07-31').astype(int); te['JUL'] = 0
FEATS2 = FEATS + ['JUL']
NORMALES = ['2025-05-31','2025-06-30','2025-08-31']
print(len(FEATS), 'variables originales |', len(CAT), 'categóricas | +1 derivada (JUL)')

def gbm(trn, fs, seed=0, w=None):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=200,
        l2_regularization=1.0, categorical_features=[f in CAT for f in fs], random_state=seed).fit(trn[fs], trn.TARGET, sample_weight=w)
def pesos(df, wmes):
    return df.FECHA.map(wmes) / df.FECHA.map(df.FECHA.value_counts()) * len(df)
def logit(trn):
    numf = [f for f in FEATS if f not in CAT]
    pre = make_column_transformer((make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numf),
                                  (make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore')), CAT))
    X = trn[FEATS].copy(); X[CAT] = X[CAT].astype(str)
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5)).fit(X, trn.TARGET)
def logit_pred(m, df):
    X = df[FEATS].copy(); X[CAT] = X[CAT].astype(str); return m.predict_proba(X)[:, 1]

def evaluar(train_m, test_m, seeds=(0, 1, 2)):
    trn = tr[tr.FECHA.isin(train_m)]; tst = tr[tr.FECHA == test_m]; y = R[test_m]
    nrm = [m for m in train_m if m != '2025-07-31']; ult = max(nrm)
    tn = trn[trn.FECHA.isin(nrm)]
    wm = {m: (0.5 if m == ult else 0.5 / (len(nrm) - 1)) for m in nrm} if len(nrm) > 1 else {ult: 1.0}
    w_n, w_j = pesos(tn, wm), pesos(trn, {**wm, '2025-07-31': 0.25})
    out, prob = {}, {}
    out['Último mes normal']     = R[ult]
    out['Histórico promedio']    = R[nrm].mean(1)
    hist_w                       = sum(R[m] * wm[m] for m in nrm)
    out['Histórico ponderado']   = hist_w
    lr = logit(tn); prob['Regresión logística'] = logit_pred(lr, tst)
    prob['GBM (G1)']             = np.mean([gbm(tn, FEATS, s, w_n).predict_proba(tst[FEATS])[:, 1] for s in seeds], 0)
    tj = tst.copy(); tj['JUL'] = 0
    prob['GBM + JUL (G2)']       = np.mean([gbm(trn, FEATS2, s, w_j).predict_proba(tj[FEATS2])[:, 1] for s in seeds], 0)
    for k, p in prob.items(): out[k] = pd.Series(p, index=tst.index).groupby(tst.P).mean()
    out['Ensamble final (H+G1+G2)/3'] = (hist_w + out['GBM (G1)'] + out['GBM + JUL (G2)']) / 3
    prob['Ensamble final (H+G1+G2)/3'] = (prob['GBM (G1)'] + prob['GBM + JUL (G2)']) / 2
    filas = []
    for k, v in out.items():
        e = v - y
        pr = prob.get(k, tst.P.map(v).to_numpy())
        filas.append({'modelo': k, 'MAE perfil': e.abs().mean(), 'sesgo': e.mean(), 'MAE sin sesgo': (e - e.mean()).abs().mean(), 'AUC cliente': roc_auc_score(tst.TARGET, pr)})
    return pd.DataFrame(filas).set_index('modelo')

t0 = time.time()
A = evaluar(['2025-05-31','2025-06-30','2025-07-31'], '2025-08-31')
print(f'Esquema A listo en {time.time()-t0:.0f} s')
print(A.round(4))

t0 = time.time(); B = []
for hold in NORMALES:
    otros = [m for m in NORMALES if m != hold] + ['2025-07-31']
    B.append(evaluar(otros, hold).assign(mes=hold[:7]))
B = pd.concat(B)
resB = B.groupby(level=0)[['MAE perfil','sesgo','MAE sin sesgo','AUC cliente']].mean()
resB['MAE máx. entre meses'] = B.groupby(level=0)['MAE perfil'].max()
print(f'Esquema B listo en {time.time()-t0:.0f} s')
print(resB.loc[A.index].round(4))

fig, ax = plt.subplots(figsize=(9, 3.8))
orden = A.index
x = np.arange(len(orden))
ax.bar(x - .2, A['MAE perfil'] * 100, .4, label='A: hacia adelante (agosto)', color='#0b4a47')
ax.bar(x + .2, resB.loc[orden, 'MAE perfil'] * 100, .4, label='B: promedio dejando un mes fuera', color='#5fd0c2')
ax.set_xticks(x, orden, rotation=25, ha='right', fontsize=8); ax.set_ylabel('MAE por perfil (puntos %)')
ax.set_title('Comparación de modelos con validación temporal'); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

trn = tr[tr.FECHA.isin(['2025-05-31','2025-06-30'])]; tst = tr[tr.FECHA == '2025-08-31']
maes, aucs = [], []
for s in SEEDS:
    p = gbm(trn, FEATS, s).predict_proba(tst[FEATS])[:, 1]
    maes.append((pd.Series(p, index=tst.index).groupby(tst.P).mean() - R['2025-08-31']).abs().mean()); aucs.append(roc_auc_score(tst.TARGET, p))
print(f'MAE por perfil: {np.mean(maes):.4f} ± {np.std(maes):.4f} | AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}  (5 semillas)')


# 4. Entrenamiento del modelo final y generación de archivos de envío
# Combina el histórico ponderado con los modelos GBM promediados en 5 semillas, calibra el nivel y exporta las predicciones por perfil y cliente.

W_MES = {'2025-05-31': 0.25, '2025-06-30': 0.25, '2025-08-31': 0.50}
W_JUL, NIVEL = 0.25, 1.05
t0 = time.time()
H  = sum(R[m] * w for m, w in W_MES.items())
n  = tr[tr.FECHA.isin(W_MES)]
G1 = [gbm(n, FEATS, s, pesos(n, W_MES)) for s in SEEDS]
G2 = [gbm(tr, FEATS2, s, pesos(tr, {**W_MES, '2025-07-31': W_JUL})) for s in SEEDS]
p1 = np.mean([m.predict_proba(te[FEATS])[:, 1]  for m in G1], 0)
p2 = np.mean([m.predict_proba(te[FEATS2])[:, 1] for m in G2], 0)
g1 = pd.Series(p1, index=te.index).groupby(te.P).mean()
g2 = pd.Series(p2, index=te.index).groupby(te.P).mean()
base  = ((H + g1 + g2) / 3).clip(0, 1)
final = (base.round(6) * NIVEL).clip(0, 1)
print(f'Entrenamiento final en {time.time()-t0:.0f} s')
print(pd.DataFrame({'Histórico H': H, 'G1': g1, 'G2': g2, 'Base': base, 'Final ×1,05': final, 'clientes': te.P.value_counts()}).round(4))

sub = plantilla[['ID_PERFIL']].copy()
sub['TASA_ESTIMADA'] = sub.ID_PERFIL.map(final).round(6)
assert len(sub) == 20 and sub.TASA_ESTIMADA.between(0, 1).all() and sub.TASA_ESTIMADA.notna().all()
sub.to_csv('submission_v2_nivel_105.csv', index=False)
cnt = te.P.value_counts()
print('Archivo guardado: submission_v2_nivel_105.csv')
print('Tasa global estimada octubre:', f"{(sub.set_index('ID_PERFIL').TASA_ESTIMADA * cnt).sum() / cnt.sum():.2%}")
print(sub.T)

pind = pd.Series((p1 + p2) / 2, index=te.index)
te['PROB'] = (pind * te.P.map(final / pind.groupby(te.P).mean())).clip(0.005, 0.95)
te[['ID_REGISTRO','P','PROB']].sort_values('PROB', ascending=False).to_csv('probabilidades_clientes.csv', index=False)
print('Chequeo de calibración (máx. diferencia por perfil):', float((te.groupby('P').PROB.mean() - final).abs().max().round(6)))


# 5. Interpretación de importancia de variables y segmentos de negocio
# Calcula el peso de las variables mediante permutación y resume la demanda esperada agrupando los perfiles en segmentos comerciales.

tst = tr[tr.FECHA == '2025-08-31'].sample(15000, random_state=0); tst = tst.assign(JUL=0)
mv = gbm(tr[tr.FECHA.isin(['2025-05-31','2025-06-30'])], FEATS, 0)
pi = permutation_importance(mv, tst[FEATS], tst.TARGET, scoring='roc_auc', n_repeats=3, random_state=0)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values().tail(15)
fig, ax = plt.subplots(figsize=(8, 5)); ax.barh(imp.index, imp.values, color='#0b4a47')
ax.set_title('Variables más importantes (caída de AUC al permutarlas, agosto)'); ax.tick_params(labelsize=8); plt.tight_layout(); plt.show()

fam = te.P.map(lambda p: 'Leales (SOW=100)' if int(p[1:]) % 5 == 0 else ('Renovadores (avance ≥45 %)' if int(p[1:]) > 10 else 'Exploradores (avance <45 %)'))
res = te.groupby(fam).agg(clientes=('PROB','size'), tasa=('PROB','mean'), pedidos=('PROB','sum'))
res['% de la demanda'] = res.pedidos / res.pedidos.sum()
print(res.round(3))

print(f'Notebook completo en {(time.time() - T0) / 60:.1f} minutos.')
