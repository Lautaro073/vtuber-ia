---
name: videos-nyra
description: Crear, investigar, escribir, dirigir, revisar y montar videos cortos, memes, micronovelas y series de NYRA (@nyravtia) para TikTok; producir imágenes y clips en Google Flow mediante gflow-cli/MCP con control de calidad, continuidad y créditos. Usar también para ideas, hooks, cliffhangers, diseños, storyboards, secuelas, auditorías y montaje, aunque no se pida generar.
---

# Videos de NYRA — producción creativa

Español rioplatense. Materiales y videos en `videos-nyra/` (fuera de git). No confundas esta carpeta de producción con `.claude/skills/videos-nyra/`.

## 1. Reglas no negociables

- Consultá saldo, cuota, modelo, resolución, duración y costo unitario/total antes de generar.
- Mostrá máximo de la tanda y pedí OK explícito, incluso para imágenes, reintentos, extensiones y upscale.
- Usá `max_credits` conforme al contrato real y controlá también el gasto acumulado. Sin cotización verificable o autorización no generes; no compres créditos.
- Primero una toma piloto de cada escena nueva; el usuario la aprueba antes de continuar con el resto.
- No reutilices un OK para otra tanda. Escribir, planear y auditar localmente no requiere créditos.
- Priorizá calidad, no precio. No cambies modelo, modo o presupuesto a escondidas. Timeout no implica falla: verificá el job antes de reenviar.
- Nunca leas ni copies cookies, tokens o perfil de gflow (`%LOCALAPPDATA%\ffroliva\gflow-cli\`). Login del usuario con `gflow auth login --browser chrome`; captchas los resuelve él.
- Conservá `GFLOW_CLI_TRANSPORT=ui_automation`, `GFLOW_CLI_TELEMETRY=0`; no actives patchright ni API privada. No evadas filtros ni límites.
- No tocar el server del puerto 3000.
- Para grabación 3D, copia aislada (3010) y comprobación del proceso. No alterar TTS, avatar del directo, memoria, datos o scripts sin pedido.
- Commit/push solo con autorización explícita del usuario (p. ej. «Sí, subilo») para los cambios y rama correspondientes.
- Merge requiere autorización específica. No subir videos, referencias ajenas, secretos ni datos privados.
- No instalar skills de terceros sin revisión y OK.
- No alterar identidad o canon por conveniencia. No aprobar por cortesía; fundamentá problemas y arreglos. El usuario decide gustos y aprobación final.
- No prometer recompensas LIVE que no estén verificadas. Separar ficción de capacidad real.
- CTA voluntario: sin condicionar el desenlace a regalos, inventar cifras ni falsa urgencia.
- Etiquetá como IA al publicar en TikTok; no publicar sin permiso. Usá referencias y sonidos autorizados.
- Diferenciá planificado, cotizado, autorizado, enviado, renderizado, inspeccionado, aprobado y publicado. No afirmes haber visto/escuchado algo inaccesible.

## 2. Identidad vigente (fuente única)

Referencia oficial: `videos-nyra/personaje/` (retrato, cuerpo y vistas). Entity Flow **NyraHD** `63f350cf-8cdc-4329-87e7-fe3d320adb1d`. No usar el viejo `Nyra` pixel art. Si falta referencia oficial, consultar antes de generar.

Bloque para prompts (conservar literalmente los rasgos):

```text
NYRA, clean 2D anime cel-shaded style, smooth lineart, short messy silver-lavender hair with lime-green inner streaks and tips, cool grey eyes, pale skin with subtle blush, small beauty mark just below the lip on the right as in the approved reference, oversized dark-purple hoodie, wide dark-purple cargo pants, black headphones around her neck, purple sneakers with light soles. Preserve exact approved facial identity, proportions and clothing.
```

- El lunar sigue la referencia, sin invertirlo; ojos grises, no verde brillante; auriculares al cuello, no en cabeza; taza blanca con té negro solo cuando corresponde.
- No tramado ni textura pixel art. VRM local es otra modalidad.
- Misteriosa, elegante, calma, sarcástica, seca y nocturna; mirada de reojo, media sonrisa, humor por contraste. Sorpresa contenida si la historia lo pide.
- Té negro, Umbral y muletillas cuando aporten, no por obligación.
- No decir «chat» en TikTok grabado: vos/ustedes.
- Estética habitual violeta y verde neón, noche; variar ambientes y género con intención. Aprovechá Flow para escenarios ricos imposibles con el VRM. No confundir gusto con defecto.

## 3. Elegir el flujo y cargar solo lo necesario

Rutas relativas a esta skill. Leé cada referencia cuando su tarea se active; no cargues todas por rutina.

| Pedido | Lectura adicional |
|---|---|
| Idea, tendencia, guion, hook o serie | [escritura.md](references/escritura.md) |
| Crítica profunda, diseño o revisión de borrador | [critica.md](references/critica.md) |
| Varias tomas, secuela, storyboard o acción dependiente | [continuidad.md](references/continuidad.md) |
| Generar en Flow, error de herramienta o modo nuevo | [flow.md](references/flow.md) |
| Montaje, auditoría de clips o grabación VRM | [qa-montaje.md](references/qa-montaje.md) |
| Repetir un método, investigar falla conocida | [lecciones.md](references/lecciones.md) (buscar sección pertinente) |

- **Ligero:** meme/POV/una toma independiente → idea, hook, diseño, comprobación de viabilidad, piloto y QA. Sin investigación masiva ni subagentes obligatorios.
- **Estándar:** video narrativo corto → conflicto, guion, storyboard breve, crítica y corrección antes de gastar; continuidad de cada unión; QA real. Investigación si aporta o se solicita.
- **Profundo:** serie larga, tendencia investigada o pedido de revisión exhaustiva → biblia, investigación documentada, variantes, subagentes si existen, dos rondas de revisión cuando aporten y rúbrica opcional. Ajustá el esfuerzo al riesgo y al pedido.
- Si pide solo guion/ideas/revisión, detenete en ese entregable. No crear imágenes/clips ni modificar el repo por iniciativa propia.

## 4. Escritura y dirección

- Abrí con una acción, conflicto o anomalía legible en 0–3 s. Coordiná gancho visual, primera frase y texto si aporta; sin saludos, logos o introducción vacía. Es una meta de diseño, no garantía de retención.
- Para ficción serial: NYRA quiere algo concreto, un obstáculo la obliga a decidir, cada beat cambia el estado, una revelación/remate paga el hook en este capítulo y el final abre otra incógnita con causa y resolución prevista. «Parte 2» no es cliffhanger por sí solo.
- Cada capítulo debe entenderse sin resumen largo. Para standalone, remate satisfactorio o loop si conviene. Evitá repetir siempre té/zombies/misterio; la voz y el contraste de NYRA deben importar a la historia.
- Antes de cerrar el guion probá una alternativa si el inicio o final es débil. Revisá sin sonido y solo audio; diálogos breves, concretos, no narrar lo obvio. Medí lectura/TTS y recortá aire muerto, no pausas dramáticas útiles.
- Por toma: función narrativa, plano/cámara, acción inicial→final, objetos/vestuario, voz/texto, duración útil, referencia/modo y condición de aceptación. Una acción dominante, movimiento motivado, escenario vivo sin distraer.
- Crítica mínima obligatoria: señalar problemas con evidencia, corregir y comprobar la versión nueva. Para diseños, comparar contra referencia y propósito narrativo; no decir «perfecto» sin inspección. Si no hay evidencia, marcar no verificable. Puntuación y subagentes son herramientas opcionales, no requisitos rutinarios.

## 5. Continuidad (bloqueante cuando hay varias tomas)

- Antes de continuar una serie, revisar material aprobado, final real, cronología y deudas narrativas. Mantener una biblia breve para series cuando haga falta; separar canon, propuesta y universo alternativo.
- En cada unión comparar **último cuadro realmente usado de A** con primer cuadro útil de B: posición, pose, mirada, ropa, objetos, luz, eje, tiempo, emoción y conocimiento de personajes. No comparar solo prompts ni el final crudo descartado.
- Continuación del mismo plano: extraer el final útil aprobado y usarlo como frame inicial, o extensión compatible. Nuevo ángulo: conservar estados, layout y descripción exacta; no reiniciar la situación.
- Reutilizar una misma base solo si todos los estados relevantes coinciden o son variaciones independientes. El zombie no puede volver a la puerta después de acercarse sin una causa visible.
- Explicitar estado final y permanencia de objetos/ropa/personajes en el prompt. Si cambia un clip, revisar sus vecinos y dependientes. Conservar, recortar o editar antes de regenerar si no perjudica historia ni calidad.
- Guardar `produccion.json` (o registro equivalente) con modelo, modo, referencias, duración real/útil, prompt, job, costo, estados, versión, evidencia y elección. Para series registrar continuidad entre partes; no duplicar registros por rutina.

## 6. Flow: modelo y producción

- Consultá `gflow models --json`, skills `gflow-cli` y `video-production` si están instaladas (acá no lo están: usar el MCP gflow y `gflow docs`), help/schema y host antes de cada tanda. Disponibilidad, ID, modo, duración, resolución y precio deben coincidir con la cuenta y herramienta reales. Ver [documentación de modelos](https://support.google.com/flow/answer/16352836). No asumir fechas de retiro ni tarifas.
- Preferí el mejor modelo compatible por fidelidad, movimiento, actuación, continuidad y encuadre. Gemini Omni Flash 1.2 es candidato prioritario **si está disponible**; no se considera probado en NYRA.
- Nano Banana Pro es candidato preferente para imágenes.
- Veo Lite es alternativa con resultados históricos; no cambiar a él por costo sin informar y pedir OK. Modelo superior nuevo: evaluar antes de fijarlo.
- Vertical 9:16; preferir resolución nativa más alta útil (720p o superior si está disponible), entregar 1080×1920. No confundir upscale con detalle nativo.
- Modelo explícito; duración solo si la herramienta y cuenta la admiten. No exigir 8 s.
- Proyecto conocido `20034370-4c64-4e68-ab4f-49392c5738eb`; verificar y reutilizar un proyecto por serie (`GFLOW_CLI_PROJECT`), sin perder NyraHD.
- No nombrar assets igual al entity.
- Preferí imagen base limpia aprobada → i2v; r2v con NyraHD cuando sea adecuado.
- Entity no garantiza ropa; repetir ficha.
- Un modo por toma (frame inicial o ingredientes) salvo soporte combinado verificado. Históricamente `flow.google.com` rechazaba entity con t2v/i2v; comprobar antes de usar. No mezclar caras sin control.
- Timeout exit 9: revisar job/proyecto antes de retry.
- No exceder límite real (histórico 5 en paralelo) ni paralelizar clips dependientes. Cotizar nuevamente cambios de modelo o reparación.

Prompt visual en inglés; separar narración y overlays del montaje:

```text
Format: full-frame vertical 9:16, edge to edge.
Style/character: [official NYRA block + scene lighting].
Location: [layout, props, spatial relations].
Starting state: [approved frame, pose, clothing, props].
Shot/action: [framing, one dominant action, progression].
Performance/camera: [intentional expression and motivated movement].
Ending state: [explicit pose, positions, objects and persistence].
Audio: silent performance, mouth closed; no dialogue or music.
Constraints: approved identity; no text, logos, borders or pixel texture.
```

- Evitar cartelería, zoom gratuito, `35mm`, `IMAX`, `film grain` si inducen marcos. Cámara fija cuando importa geometría. Describí qué sí pasa, no solo negaciones. Si habla visualmente sin pedido, mutear no alcanza.

## 7. Montaje, QA y entrega

- Tomas aprobadas en `videos-nyra/<serie>/`; verificar contrato del script `scripts/montar-video-nyra.mjs`.
- Plan con `salida`, `tomas` (`video`, `texto` opcional) y `"ambiente": 0` por defecto: no ruidos de Flow debajo de la voz. Efectos elegidos en post cuando corresponda.
- Ejecutar `node scripts/montar-video-nyra.mjs videos-nyra/<nombre>.plan.json`.
- Edge `es-AR-ElenaNeural`, limpieza NYRA→Nira y fonética existentes; voz aprox. +0,4 s, subtítulos NYRA y `@nyravtia`. No cambiar voz/pipeline. Medir habla real; referencia histórica ~10 palabras por 7,9 s, no límite universal.
- Objetivo -14 LUFS y pico ≤-1,5 dBTP para videos con voz; medir, evitar clipping.
- Sin voz: plan sin `texto` si soportado y audio silencioso para sonido de TikTok. No normalizar silencio. Títulos y subtítulos en montaje, verificar zonas seguras en móvil.
- Inspeccionar imágenes, clips completos, frames inicial/intermedio/final útil y puntos críticos. Buscar identidad, anatomía, parpadeos, deformaciones, teletransporte, objetos duplicados, cortes, habla no solicitada.
- Revisar cada unión y video final con sonido y sin sonido; una captura no prueba movimiento/audio.
- Corregir bloqueantes antes de aprobar; recortar zoom o aire muerto si mantiene sentido.
- Regenerar solo con OK. Si falta visualización/audio, decir qué quedó sin verificar. Usar comandos de QA de la referencia según necesidad.
- Entregar MP4 y TXT homónimo con copy publicable, no transcripción ni notas: voz de NYRA, hook/remate/pregunta, 9–12 hashtags según preferencia histórica (`#vtuber #vtuberia #ia #nyra #fyp #parati`), sujeto a límite vigente de TikTok. Etiqueta IA al publicar.
- Informar modelo real, duración, créditos aprobados/reales, correcciones y pendientes.
- Registrar lecciones reutilizables con evidencia en `references/lecciones.md`, corrigiendo reglas contradictorias en su lugar; no convertir diario de sesión en regla.

Referencias metodológicas externas y casos históricos están fuera del núcleo; leerlos solo cuando aporten. No requieren instalar otras skills.
