# Radar de Crédito — Data League 2026, Reto 2

Aplicación web estática que estima la demanda de crédito de consumo por cliente y perfil, y la convierte en acciones: resumen ejecutivo, segmentos, optimizador de campaña, bandeja de leads, consulta de cliente y carga de datos con monitoreo.

## Archivos
| Archivo | Contenido |
|---|---|
| index.html | La aplicación completa (HTML, CSS y JavaScript) |
| meta.json | Perfiles, tasas históricas, bins de explicación y validación |
| clientes.csv | Predicciones del corte de septiembre 2025 (68 248 clientes) |
| model.json | Modelo gradient boosting (300 árboles) exportado para correr en el navegador |
| corte_demo_julio.csv | Corte de ejemplo con TARGET real para probar carga y monitoreo |
| _headers | Cabeceras de seguridad y caché para Cloudflare Pages |

## Publicar en Cloudflare Pages (sin programar)
1. Entra a dash.cloudflare.com → Workers & Pages.
2. Create application → Pages → arrastra esta carpeta (o el .zip).
3. Ponle un nombre (ej. radar-credito) y despliega.
4. Queda en https://radar-credito.pages.dev

Para actualizar: en el proyecto, "Create deployment" y vuelve a subir la carpeta.

## Probar en local
Desde esta carpeta: `python -m http.server 8000` y abre http://localhost:8000
(no funciona abriendo index.html con doble clic porque carga archivos con fetch).

## Notas
- Los archivos subidos en "Datos y modelo" se procesan en el navegador; no se envían a ningún servidor.
- Los estados de la bandeja se guardan en el navegador de cada usuario (localStorage).
- Costos y captación del optimizador son supuestos editables.

## Asistente de IA (Cloudflare Workers AI)
El archivo `_worker.js` sirve la app y responde en `/api/chat` usando Workers AI (no necesita clave de API).
1. Sube este zip al proyecto de Pages (Create deployment / nuevo proyecto).
2. En el proyecto: Settings → Bindings → Add → Workers AI. Nombre de variable: `AI`. Guarda.
3. Vuelve a desplegar (sube el zip otra vez) para que el binding se aplique.
4. Abre la app y usa el botón "Asistente IA".
Modelo: Llama 3.3 70B (con respaldo Llama 3.1 8B). Se cobra por uso de Workers AI; el plan gratuito incluye una cuota diaria.
