# Dirección cinematográfica y continuidad

Referencia selectiva de `videos-nyra`. Las reglas de `../SKILL.md` prevalecen; leer solo cuando corresponda.

## Biblia y estado de serie

Para una serie, localizar la biblia y completar solo lo necesario en `videos-nyra/<serie>/biblia.md`: premisa, tono, reglas del mundo, personajes, lugares, cronología, secretos y arcos. Marcar canon aprobado/propuesta/universo alternativo. Antes de una secuela leer guion, montaje aprobado y registro de producción; distinguir lo que sabe cada personaje y lo que sabe el espectador. No crear documentos separados si un registro existente alcanza.

## 7. Dirección cinematográfica y storyboard

- Diseñar cada plano por intención: qué debe sentir/entender el espectador, quién domina el encuadre, dónde mira, qué cambia y por qué se corta. Alternar planos de contexto, medios, detalle, reacción y revelación cuando sirvan al relato. No hacer zoom por costumbre. Para suspenso usar espacio fuera de campo, contraste y anticipación; para comedia, preparación, pausa precisa y remate. Aprovechar Flow para escenarios/acciones imposibles con el VRM local.
- Priorizar un sujeto principal, una acción dominante y una progresión simple por clip; usar ambiente secundario para dar vida sin competir. Para varias acciones complejas, dividir en planos o usar continuidad/extensión confirmada. El movimiento tiene anticipación, ejecución y estado final legible. No inventar restricciones universales: adaptar complejidad a modelo y duración reales.
- Definir bloqueo espacial (izquierda/derecha de cuadro, profundidad, posición de personajes, objetos y puertas), eje de 180°, miradas y dirección del movimiento. Cruzar eje solo con transición clara. Una cámara se mueve por motivación narrativa; fijarla cuando la continuidad de un objeto o geometría importa.
- 9:16 a cuadro completo, sujeto y elementos clave legibles en teléfono. Reservar espacio para subtítulos/handle/UI de TikTok; verificar sobre preview real, no asumir un margen universal. Evitar texto del generador, logos, carteles y elementos ilegibles. Añadir títulos/captions en montaje. Colores y luz sirven al género sin romper la referencia de NYRA.
- Crear storyboard textual antes de producir imágenes. Cada fila debe tener: ID, tiempos de montaje y duración de generación, función narrativa, descripción visual, encuadre/cámara, posición y acción inicial→final, estado de objetos/ropa, voz/texto/sonido, referencia/modo/modelo, dependencia del clip previo y criterio de aceptación. Para imágenes base, describir qué debe aparecer y qué se descarta. Mostrar al usuario las tomas candidatas cuando estén disponibles y justificar selección, sin ocultar defectos.

## 8. Continuidad: estado, no solo apariencia

Para series, mantener `continuidad.md` y `produccion.json` por episodio/tanda, o un registro equivalente existente. Para un video breve, basta un storyboard anotado con estados y evidencia de uniones. Auditar **cada unión** y la historia entera antes del storyboard final, tras revisar imágenes y después de cada render/revisión. La continuidad se compara contra el **último cuadro realmente usado en el montaje**, no contra el prompt, la imagen base antigua o el final crudo que se descartó.

| Estado a rastrear | Ejemplos |
|---|---|
| Identidad/vestuario | lunar, auriculares, capucha arriba/abajo, manchas, ropa y calzado |
| Espacio/bloqueo | coordenadas relativas, puerta abierta/cerrada, lado del cuadro, distancia entre personajes |
| Utilería | mano que sostiene taza, contenido, rotura, ubicación, estado y cantidad |
| Cámara/luz | eje, escala, dirección, eyeline, color, hora, sombras |
| Tiempo/acción | trayectoria, pose y velocidad final, tiempo transcurrido, consecuencias |
| Narrativa | qué sabe/quiere cada personaje, emoción, secretos, pistas, payoff pendiente |
| Sonido | voz, volumen, silencio, ambiente aprobado, continuidad de efectos |

- Para cada par A→B, registrar `fin visible A | inicio requerido B | evidencia/frame | coincide sí/no/no verificable | acción correctiva`. Un salto de espacio/tiempo solo es válido si el montaje lo hace comprensible. No devolver un zombie a la puerta después de acercarlo, ni resucitar objetos desaparecidos sin explicación.
- Continuación del mismo plano: extraer frame final **aprobado y utilizado** (`ffmpeg -ss <tiempo_final_usable> -i toma.mp4 -frames:v 1 ultimo.png`; `-sseof -0.1` solo si se usa el final real), o usar extensión compatible y aprobada. El frame fija identidad y posición; no volver al estado inicial.
- Nuevo ángulo: generar base consistente con NyraHD, repetir el bloque de lugar/vestuario/objetos y respetar su posición actual. Reutilizar una sola imagen base para variaciones independientes de una misma situación o cuando **todos** los estados coinciden. No reutilizarla en una secuencia causal si cambió alguien/algún objeto.
- Diseñar secundarios recurrentes con ficha visual estable (rasgos, ropa, escala, estado) y referencia autorizada si es compatible. Si el generador mezcla caras, usar imagen compuesta aprobada o separar planos; no sacrificar la lógica narrativa ni añadir otra cara sin control.
- Tras regenerar, recalcular las uniones de clips vecinos y sus dependientes, incluida parte siguiente. Registro de reparación: `conservar / recortar / editar / regenerar / bloquear`, motivo, dependencias, costo, versión y nueva evidencia. Preferir arreglos locales que no comprometan historia ni calidad; no usar un corte para esconder un error que cambia el sentido.

Métodos de referencia: Visual Skills, Multiclip Continuity y video-production de gflow.
