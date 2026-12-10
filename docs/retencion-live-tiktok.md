# Retención en el LIVE de TikTok (sin pedir regalos ni likes)

Investigación del 10/12/2026. Ojo con la calidad de las fuentes: lo oficial de TikTok sobre LIVE es escueto y no usa literalmente "gift baiting" ni "engagement baiting" en lo que pude leer. Marco cada dato como **oficial** o **secundario** (blogs/agencias, sin verificar).

## 1. Qué está prohibido

| Qué | Fuente |
|---|---|
| Contenido que intenta manipular a la gente para dar regalos o inflar likes/seguidores no es elegible para el FYF (es la regla más cercana a "gift/engagement baiting"). | **Oficial**: [Integrity & Authenticity](https://www.tiktok.com/community-guidelines/en/integrity-authenticity/) |
| Comprar/intercambiar servicios que inflan engagement o engañan al recomendador; likes/seguidores falsos se quitan. | **Oficial**: misma página |
| Contenido no original o reutilizado sin aportar nada nuevo no es elegible para el FYF (base para la penalización de loops/contenido sin atender). | **Oficial**: misma página |
| El creador responde por todo lo que pasa en su LIVE, incluido lo que producen herramientas de terceros (traducción en vivo, lectores de comentarios por voz). Vigente desde 13/9/2025. | **Oficial** (vía [TechCrunch](https://techcrunch.com/2025/08/15/tiktoks-new-guidelines-add-subtle-changes-for-live-creators-ai-content-and-more/)) |
| Contenido comercial sin divulgar; dirigir a comprar fuera de la plataforma reduce visibilidad. | Oficial (TechCrunch, mismo artículo) |
| Like-for-like, bots de vistas, "ghost streams", bots de terceros en el chat, apuestas/rifas/juegos de azar (incluido "regalá para girar la ruleta" si cruza a apuesta). | **Secundario**: [streamer.guide](https://streamer.guide/guides/tiktok-live-rules) |

Lectura práctica: está bien *mostrar* que existen metas o regalos como parte natural del show; está mal *condicionar* algo a regalar/likear ("regalá y te saludo", "dale tap tap y hago X"), y está mal darle premios por regalar (riesgo de azar). Esto es la interpretación, no cita textual.

No encontré (no pude confirmar) texto oficial sobre "unattended/looping" específico de LIVE; se apoya en la regla de contenido no original/repetitivo. Conviene tratarlo como riesgo real.

## 2. Qué funciona para retener

- **Tema claro por sesión** (demo, tutorial, Q&A, serie): estructura que mantiene a la gente hasta el final. Oficial: [TikTok for Business, LIVE best practices](https://ads.tiktok.com/business/en/blog/tiktok-live-best-practice).
- **Leer comentarios, responder preguntas, involucrar al público** para que la sesión se sienta dinámica. Oficial (misma fuente).
- **Horario consistente** y promocionar antes con un video. Oficial (misma fuente); versión "mismo día y hora cada semana, anunciar el próximo directo al final": secundario ([Buffer](https://buffer.com/library/tiktok-live/), [Ignite](https://www.ignitesocialmedia.com/tiktok/best-practices-for-creators-going-live-on-tiktok)).
- **Encuestas y Q&A** para elegir qué sigue y para que las preguntas no se pierdan en el chat. Secundario ([Fourthwall](https://fourthwall.com/blog/tiktok-live-ideas), Patreon, Ignite).
- **Segmentos recurrentes** (intro firma, series semanales) que generan hábito. Secundario.
- **Nombrar a los viewers** y reconocer a la comunidad (habituales, "primer comentario", rankings de juego). Secundario.
- **Gancho en los primeros ~30 segundos**: es consenso de creadores, pero no encontré cifra oficial; tomarlo como heurística.
- Cifras tipo "25x vistas por publicar horario" vienen de agencias: no confiables.

## 3. Lo que NYRA ya hace y encaja

Relevado en `server.js` (marcadores de prompt) y `docs/`:

- **Trivia** (`[TRIVIA]`, `_startTrivia`, mazo sin repetir): pregunta, "el primero que acierta gana", felicita al ganador. Encaja: participación sin premio.
- **Arena de bichitos** (`[ARENA]`, `lib/arena.js`): una criatura por viewer, `!pelea`, `!royale`, predicciones `!a/!b`, `!gana @nombre`. Explícitamente sin puntos ni apuestas. Es identidad persistente por viewer, lo mejor que hay para volver.
- **Tribunal** (`lib/tribunal.js`, votos por lado, argumentos del chat): debate/votación. Ojo: `giftToTribunal` suma regalos al lado votado; mientras NYRA no lo pida ni lo premie, es el punto a vigilar.
- **Versus** (`lib/versus.js`) y juegos (`lib/games.js`: dados, ruleta).
- **Metas de regalos** (`[INVITACIÓN]`, `[META CUMPLIDA]`, `_promoPrompt`): el prompt ya dice "No pidas regalos ni ofrezcas nada a cambio". Es el área de mayor sensibilidad; revisar que "generá curiosidad sobre lo que va a pasar" no derive en condicionar.
- **Live tranquilo** (`[LIVE TRANQUILO]`): temas propios, datos curiosos, trivias/royale ocasionales cuando el chat está callado (evita silencio).
- **Memoria y personalidad** (`nyra_memory.json`, `nyra_chat_learning.json`): puede reconocer habituales.
- **Opiniones polémicas** (`docs/opiniones-polemicas-nyra.md`): ganchos de debate.
- `[ALERTA TIKTOK]`: ya hay una capa que reacciona a avisos de la plataforma.

## 4. Top 5 ideas nuevas

### 1. Gancho de apertura + "agenda del live" (apertura estructurada)
- **Qué hace**: al detectar inicio de live (o al primer viewer tras silencio largo), NYRA dice en <30 s qué va a pasar hoy ("hoy hay trivia a los X min, un tribunal y royale") y lo cumple con un timer.
- **Por qué retiene**: da razones concretas para quedarse (curiosidad + agenda); coincide con "tema claro por sesión".
- **Riesgo política**: bajo.
- **Implementación**: evento `live_start` -> `_enqueue("NYRA", "[APERTURA] ...", {rawPrompt:true}, PRI.event)` con la lista real de segmentos del día; un `Timeline` simple de timers que dispara `_startTrivia`, `_proposeTribunal`, `_startRoyale` en horas fijas relativas al inicio (no al azar).

### 2. Segmentos con nombre y ritmo fijo (programación tipo TV)
- **Qué hace**: reemplazar el azar (`Math.random() < 0.06`) por bloques rotativos nombrados: "Trivia de las :15", "Tribunal de las :30", "Royale de las :45".
- **Por qué retiene**: la gente espera el próximo bloque; hábito dentro de la sesión y entre sesiones. Además es la señal contraria a "loop sin atender": hay estructura variada y reacción al chat.
- **Riesgo**: bajo (siempre que el contenido varíe y reaccione al chat; no repetir texto idéntico).
- **Implementación**: scheduler en `server.js` con un array de segmentos y `minuto % 60`; mantener los cooldowns actuales; el prompt `[SEGMENTO: nombre]` pide una intro corta distinta cada vez; anunciar "en 5 min viene X" (ancla de retención).

### 3. Reconocimiento a la comunidad (habituales, rachas, "récord del chat")
- **Qué hace**: NYRA saluda por nombre a quienes ya vinieron antes ("@fulano, volviste, la otra vez ganaste la trivia"), y cada tanto destaca al "campeón de la arena de la semana" y su racha de aciertos.
- **Por qué retiene**: pertenencia y estatus no monetario; motivo para volver con el mismo usuario. Ya existe memoria por usuario y `arena.top(3)`.
- **Riesgo**: bajo. No ligar el reconocimiento a regalos ni likes (ese filtro va en el prompt: "no menciones regalos ni likes").
- **Implementación**: guardar `visitas`, `triviasGanadas`, `ultimaVisita` en `nyra_memory.json`; en el handler de chat/entrada, si `ultimaVisita` < N días y hay hueco, `_enqueue("[HABITUAL] ...")`; usar `arena.top()` en un segmento semanal.

### 4. Encuesta de "qué hacemos ahora" por chat
- **Qué hace**: NYRA ofrece 2-3 opciones (ej. "tribunal de pizza con ananá vs royale vs trivia"); gana lo más escrito en el chat (`!1 !2 !3` o palabra clave) y ejecuta el ganador. Alternativa: usar la encuesta nativa de TikTok si la API la expone (no verificado).
- **Por qué retiene**: el viewer influye en el show (agencia), da un motivo para escribir de verdad y reduce silencios. Es la versión "poll" que recomiendan las guías secundarias.
- **Riesgo**: bajo; es participación genuina. Evitar "comentá X para..." con premio; es una votación de contenido, no un truco de engagement.
- **Implementación**: reutilizar `parseVote` de `lib/tribunal.js` con una ventana de 30-45 s; `live.openPoll(options)`; al cerrar, llamar a la función del segmento ganador. Prompt `[ENCUESTA]` con las opciones fijas y "no digas qué opción preferís".

### 5. Cierre con "lo que viene" y recap de highlights
- **Qué hace**: cada tanto (y al cerrar) un `[RECAP]`: quién ganó trivia/royale, el momento más votado, y "la próxima vez: horario/segmento". Resumen alimentado por un log de eventos real de la sesión.
- **Por qué retiene**: anunciar el próximo live y dejar un gancho es de las recomendaciones más repetidas; el recap también reengancha a quien recién entra.
- **Riesgo**: bajo-medio: no inventar premios futuros ni prometer regalos; mantenerlo factual (solo eventos registrados). No usar "si regalan..." en el cierre.
- **Implementación**: `sessionLog[]` que acumula victorias de `_winTrivia`, resultados de arena y tribunal; timer cada ~20 min y en `live_end` genera `[RECAP]` con esos datos como único contexto ("usá solo estos hechos"); el horario real sale de una variable de `.env` (`NEXT_LIVE_TEXT`).

## Guardarraíles transversales (a aplicar en todos los prompts nuevos)
- Nunca vincular una acción de NYRA a regalos/likes/seguidores/compartir; ni "tap tap" ni "comenten para que haga X con premio".
- Sin premios con valor, puntos canjeables ni apuestas (riesgo de azar).
- Variar texto y reaccionar al chat; si no hay nadie, que el modo tranquilo no repita ni parezca un loop.
- Revisar `giftToTribunal`/metas: que los regalos nunca cambien el resultado de forma anunciada como incentivo.
- Si NYRA usa traducción/voz de comentarios, vigilar que no lea contenido infractor (el creador responde por eso).
