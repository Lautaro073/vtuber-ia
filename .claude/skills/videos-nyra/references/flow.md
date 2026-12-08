# Flow: selección dinámica de modelos y producción

Referencia selectiva de `videos-nyra`. Las reglas de `../SKILL.md` prevalecen; leer solo cuando corresponda.

## Comprobar antes de elegir

Usar `gflow models --json`, las skills `gflow-cli` y `video-production` si están instaladas (si no, el MCP gflow y `gflow docs`), ayuda/schema del comando y la cuenta real. Consultar [modelos de Flow](https://support.google.com/flow/answer/16352836) y [créditos](https://support.google.com/flow/answer/16526234) cuando sea necesario. No fijar fechas, precios ni duraciones sin evidencia vigente. Priorizar el mejor resultado visual compatible; Omni Flash 1.2 es candidato, no ganador medido en NYRA. Nano Banana Pro para imagen base cuando disponible. Veo Lite tiene resultados históricos, no prioridad automática. Comparar en piloto autorizado: identidad, movimiento, estabilidad temporal, actuación, control de cámara, referencias, resolución y duración útiles. Si cambiar de modelo implica otro costo, cotizar y solicitar OK. No pagar un benchmark adicional sin permiso.

Reutilizar proyecto y verificar host (histórico `flow.google.com`); crear proyecto solo si corresponde (`gflow project create --name <serie> --json > proyecto.json`, `GFLOW_CLI_PROJECT=<id>`). Usar ID exacto devuelto por herramienta. Con Veo Lite, históricamente `duration` fallaba exit 11 sin cobro, y sin ese campo generaba ~7,9 s a 720×1280 por 10 créditos; no extrapolar. Si la herramienta no admite el mejor modelo, informar y plantear actualización autorizada, operación manual o alternativa cotizada. No cambiar transporte.

## Producción visual, modos y prompts

Preferir **imagen base limpia aprobada (Nano Banana Pro si disponible) → image-to-video con el mejor modelo de video compatible** para control del encuadre y consistencia. La ruta histórica Nano Pro + Veo Lite funcionó; Nano Pro + Omni debe validarse con piloto, no declararse ya probada. Para r2v usar NyraHD como entidad y descripción exacta de la ropa; el entity no garantiza vestuario. No nombrar archivos de biblioteca igual al personaje. Históricamente en `flow.google.com`, t2v/i2v + entity daban exit 36 y r2v funcionaba (`reference_entities` + `reference_entity_names` o flags equivalentes). Usar un único modo por toma (ingredientes/personaje o frame inicial) salvo soporte combinado comprobado en modelo y herramienta. Ante varias caras, preparar un cuadro compuesto consistente o separar planos; no añadir referencias ambiguas. Guardar entity_id y assets.

Usar la plantilla del núcleo, adaptada al schema y duración real.

- Cuando el frame define la pose inicial, no pedir el estado contrario por error (capucha, manos, objeto). Especificar que permanece en el estado final durante el resto de la toma. Describir lo que sí debe verse; las negaciones solas no garantizan obediencia.
- Evitar `35mm`, `IMAX` y `film grain` si inducen borde de película. Evitar carteles (mejor fachadas lisas) antes que pedir letras en blanco. Cámara fija para taza/objetos; evitar zoom no motivado. Si una toma simple termina con acercamiento espontáneo, recortar o usarlo como remate solo si aporta y el estado final sigue correcto.
- El audio se trata según la política del núcleo (silenciado por defecto). Agregar efectos elegidos en post solo si encajan y están autorizados. Si se ve a NYRA hablar involuntariamente, mutear no alcanza: corregir/recortar si preserva acción; si no, regenerar con OK.
- No texto generado dentro de imágenes/videos. Títulos y subtítulos se agregan en montaje. Mantener la acción legible con voz apagada. Si filtro de contenido bloquea, revisar la escena de forma legítima o elegir alternativa permitida; no evadirlo.

Registro de producción mínimo (adaptar al existente, no sustituirlo a ciegas): `serie, episodio, project_id, entity_id, versión de guion, aprobación de tanda, saldo/fecha, presupuesto máximo y total real; por toma: ID, modelo/ID exacto, modo, resolución, duración solicitada/real, referencias, prompt, estado inicial/final, dependencias, job_id, archivos, versión, costo cotizado/real, estado, tiempo útil, QA y elección`. Nunca incluir secretos.

Método de referencia: Veo Flow Prompting; no instalar ni ejecutar código externo.
