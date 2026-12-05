// Radar de Crédito: sirve la app y el asistente de IA (Cloudflare Pages, modo avanzado).
// Requiere en el proyecto: Settings > Bindings > Workers AI con el nombre de variable AI.
const MODELS = ['@cf/meta/llama-3.3-70b-instruct-fp8-fast', '@cf/meta/llama-3.1-8b-instruct'];

const SISTEMA = `Eres el asistente del Radar de Crédito, una herramienta de un banco ficticio (Data League 2026, Reto 2) que estima qué clientes recibirán un crédito de consumo el próximo mes en cualquier entidad.
Responde SIEMPRE en español, claro y breve (máximo 8 líneas o una lista corta), para gerentes, marketing, call center y asesores.
Usa SOLO los datos de este mensaje y del CONTEXTO que envía la página. Si un dato no está, dilo y sugiere en qué pantalla verlo. Nunca inventes cifras.

Hechos del modelo:
- Datos: 4 cortes (may–ago 2025), 272 730 registros, 47 variables. Julio fue atípico (28 % vs 18–19 %); se usó solo como estructura con un indicador JUL.
- Modelo: ensamble = (tasa histórica del perfil ponderada [may 25 %, jun 25 %, ago 50 %] + 5 HistGradientBoosting en meses normales + 5 HistGradientBoosting con indicador de julio) / 3, multiplicado por 1,05 para el nivel de octubre (tendencia al alza; elegido entre 4 niveles).
- Validación fuera de tiempo: MAE por perfil ~1,0 pp; AUC por cliente 0,72 (solo con el perfil 0,62). MAE privado en Kaggle 0,0044. En agosto, el 10 % más probable pidió crédito 47 % de las veces y el menos probable 4 %. Contactando al 30 % priorizado se alcanza ~55 % de la demanda.
- Perfiles (20) = tramo de avance de cuotas pagadas (Recién empezó <25 %, A mitad 25–45 %, Más de la mitad 45–65 %, Por terminar 65 %+) × proporción de la deuda del cliente en el banco, SOW (De paso <25 %, Compartido 25–50 %, Principal 50–75 %, Casi exclusivo 75–99 %, Exclusivo 100 %).
- Tipos: Renovadores (avance ≥45 % y SOW<100, ~3 de cada 10 piden crédito), Exploradores (avance <45 % y SOW<100, ~2 de cada 10), Leales (SOW=100, ~1 de cada 10). ~84 % de la demanda está en clientes con deuda en otros bancos: riesgo de fuga a la competencia.
- Optimizador: para cada cliente compara probabilidad × captación × monto × margen contra el costo del canal; llama si la llamada deja más que el mensaje, envía mensaje si cubre su costo, si no, no contacta. Respeta capacidad de llamadas y presupuesto.
- Ofertas: compra de deuda/consolidación (alta probabilidad y SOW<75), renovación o ampliación (alta y SOW≥75), mensaje digital (media), no contactar (baja), revisar riesgo (calificación distinta de Normal).
- Límites: predice demanda, no el efecto de la llamada (se mide con un piloto con grupo de control); el nivel mensual es la mayor incertidumbre y se recalibra con el monitoreo.`;

const json = (o, s = 200) => new Response(JSON.stringify(o), { status: s, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' } });

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname !== '/api/chat') return env.ASSETS.fetch(request);
    if (request.method !== 'POST') return json({ error: 'Usa POST' }, 405);
    if (!env.AI) return json({ error: 'Falta activar Workers AI (Settings > Bindings > Workers AI, nombre AI).' }, 503);
    let body;
    try {
      const raw = await request.text();
      if (raw.length > 40000) return json({ error: 'Mensaje demasiado largo' }, 413);
      body = JSON.parse(raw);
    } catch { return json({ error: 'Solicitud inválida' }, 400); }
    const hist = (Array.isArray(body.messages) ? body.messages : []).slice(-8)
      .filter(m => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
      .map(m => ({ role: m.role, content: m.content.slice(0, 1500) }));
    if (!hist.length || hist[hist.length - 1].role !== 'user') return json({ error: 'Falta la pregunta' }, 400);
    const contexto = typeof body.context === 'string' ? body.context.slice(0, 12000) : '';
    const messages = [{ role: 'system', content: SISTEMA + '\n\nCONTEXTO ACTUAL DE LA PÁGINA (datos en uso):\n' + contexto }, ...hist];
    for (const model of MODELS) {
      try {
        const r = await env.AI.run(model, { messages, max_tokens: 700, temperature: 0.2 });
        const reply = (r && (r.response ?? r.result?.response)) || '';
        if (reply) return json({ reply, model });
      } catch (e) { /* prueba el siguiente modelo */ }
    }
    return json({ error: 'El modelo no respondió. Intenta de nuevo en unos segundos.' }, 502);
  }
};
