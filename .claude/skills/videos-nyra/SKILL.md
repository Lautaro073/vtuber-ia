---
name: videos-nyra
description: Producir videos cortos de NYRA para TikTok (@nyravtia) con Google Flow (Veo 3.1 / Nano Banana) vía el MCP gflow-cli, y montarlos con su voz, subtítulos y loudnorm. Usar cuando el usuario pida un video, short, TikTok, toma, escena o capítulo de una serie de NYRA (ej. "NYRA en el apocalipsis zombie"), quiera generar clips en Flow, o montar/narrar tomas ya generadas.
---

# Videos cortos de NYRA (Flow → montaje)

Respondé siempre en español rioplatense. Los videos terminados van a `videos-nyra/` (fuera de git).

## Reglas que no se negocian

- **Créditos:** antes de generar, consultá el saldo (tool de créditos del MCP gflow, o `gflow credits`). Decile al usuario cuántas tomas vas a generar, con qué modelo y cuánto cuesta cada una (el MCP cotiza antes de enviar). Generá **solo con su OK explícito para esa tanda**; un OK no vale para la siguiente. Usá siempre `max_credits` con el número aprobado.
- Primero **una** toma de prueba de cada escena nueva; recién si le gusta, el resto.
- **Sesión de Google:** nunca leas, imprimas ni copies cookies, tokens ni el perfil de gflow (`%LOCALAPPDATA%\ffroliva\gflow-cli\`). Si hay que loguearse, lo hace el usuario con `gflow auth login --browser chrome`. Si aparece un captcha o verificación, lo resuelve el usuario.
- gflow corre con `GFLOW_CLI_TRANSPORT=ui_automation` (maneja la web de Flow como una persona, sin la API privada) y `GFLOW_CLI_TELEMETRY=0`. No los cambies ni actives `patchright`.
- No tocar el server del puerto 3000 (es el del directo).
- Al subir a TikTok: activar la **etiqueta de contenido generado con IA**.
- Cada video terminado lleva al lado un `.txt` con el mismo nombre (`videos-nyra/zombie-p1.mp4` → `videos-nyra/zombie-p1.txt`) con la descripción para TikTok y los hashtags, listo para copiar y pegar. Va solo el texto a publicar, sin notas. Voz de NYRA, rioplatense, entre 9 y 12 hashtags, siempre con #vtuber #vtuberia #ia #nyra #fyp #parati. **No transcribir el video**: la descripción tiene que sumar algo que el video no dice, con un gancho, un remate y una pregunta para que comenten (modelo: `nyra-pov.txt`, `nyra-tribunal.txt`, `nyra-softlaunch.txt`).

## Ficha del personaje (pegar en cada prompt)

NYRA: chica anime en 3D cel-shading. Pelo plateado lavanda desordenado con mechas verde lima por dentro y en las puntas. Ojos gris verdoso, piel pálida con rubor, sonrisa de lado. Buzo negro oversize. Suele tener una taza de porcelana blanca con té negro. Su mundo es siempre de noche, en tonos violeta y neón verde.

Actitud: misteriosa, elegante, calma, de humor seco. No se asusta: cara de póker y mirada de reojo. A veces señala a cámara como jueza.

En Flow ya existe NYRA como **personaje**: usalo como referencia en cada toma para que la cara y el pelo no cambien. Si el personaje no aparece en el MCP, preguntá antes de generar sin referencia.

## Skills de gflow: usalas para la parte de Flow

gflow-cli trae dos skills (`gflow-cli`: comandos y flags; `video-production`: continuidad y fallas). Esta skill manda en estilo, personaje, créditos y montaje. Para la sintaxis de Flow, consultá esas. Lo que importa de ellas para NYRA:

- **Personaje = entity (escalón 1).** Anclá cada toma con el personaje de Flow: `video r2v` / `video generate` con `--reference-entity <id> --reference-entity-name <Nombre>`. Si la cuenta está en `flow.google.com`, t2v/i2v con personaje dan exit 36: usá r2v. Guardá el `entity_id`. Si bajás a una imagen de referencia, anotá por qué.
- **El entity fija la cara, no la ropa** (4 de 11 prendas bien en sus pruebas): repetí "oversized black hoodie" igual, palabra por palabra, en cada prompt.
- **Una sola referencia con cara por toma.** El zombie va en prosa ("a blurred figure far behind her"), nunca como otra referencia.
- **Ningún archivo de la biblioteca de Flow puede llamarse como el personaje** (el `@` de Flow mezcla personajes y archivos y puede agarrar el archivo).
- **Modelos:** siempre pasá `--model` junto con `--duration` (sin modelo cae en veo-lite y falla). omni-flash, veo-fast y veo-quality se retiran el 2026-12-07: usá veo-lite u omni-1.2. Mirá `gflow models --json`.
- **Un solo proyecto por serie:** `gflow project create --name <serie> --json > proyecto.json` y `GFLOW_CLI_PROJECT=<id>`; si no, cada toma crea un proyecto nuevo.
- **Timeout ≠ falla:** exit 9 (`TransportTimeoutError`) puede ser que la toma se siga renderizando. Revisá el proyecto antes de reenviar, o pagás dos veces. Máximo 5 generaciones a la vez.
- **Continuidad entre tomas** (idea de la skill `google-flow-production` de Mitanshp5; usamos solo la idea, no su MCP): cada toma usa **un solo modo**, o personaje/ingredientes, o frame inicial; mezclarlos falla.
  - Si la toma sigue el mismo plano de la anterior (ej. 3→4, sale por la puerta y aparece en la calle), sacá el último frame de la anterior (`ffmpeg -sseof -0.1 -i toma3.mp4 -frames:v 1 ultimo.png`) y usalo como frame inicial (`video i2v --initial-frame`, o `video chain` de gflow). Ese frame ya trae a NYRA, así que no hace falta el personaje.
  - Si la toma es un plano nuevo (ej. 1→2, de la ventana al primer plano de la taza), usá el personaje y repetí palabra por palabra la descripción del lugar ("dark apartment, tall window, violet city glow, neon-green sign reflections").
  - Anotá en `videos-nyra/<serie>/produccion.json` qué modo usó cada toma, el `entity_id`, el modelo, los créditos y la toma elegida. Sirve para repetir lo que salió bien en la parte 2.
  - Reportá por separado lo que está planeado, enviado, renderizado y aprobado: no son lo mismo.
- Antes de planear, chequeá en qué host está la cuenta (`labs.google/fx` = todo; `flow.google.com` = parcial).

## Formato fijo

- Vertical **9:16**, tomas de **8 s** (Veo 3.1).
- **Sin diálogo ni música**: solo sonido ambiente. La voz la pone nuestro pipeline después.
- Nada de texto en pantalla generado por Veo (los subtítulos los quemamos nosotros).

## Plantilla de prompt por toma (en inglés, que Veo lo sigue mejor)

```
Style: anime 3D cel-shading, night, violet and neon-green palette, soft rim light.
Character: NYRA — messy silver-lavender hair with lime-green streaks inside and at the tips, grey-green eyes, pale skin with blush, half smile, oversized black hoodie[, white porcelain cup of black tea].
Shot: <plano: close-up / medium / wide / over-the-shoulder>.
Action: <qué hace en 8 s, una sola acción clara>.
Camera: <static / slow push-in / slow pan left / subtle handheld>.
Mood: <calm, mysterious, deadpan...>.
Audio: ambient only — <ej. distant wind, empty city hum, cup clink>. She stays silent with her mouth closed the whole shot.
No dialogue, no music, no text, no subtitles, no logos. Full-frame vertical 9:16 image edge to edge.
```

- Una acción por toma, pero que **llene los 8 s** (con un segundo de acción, Veo inventa el resto).
- Cara de póker = "deadpan expression, side glance", nunca miedo.
- **Las negaciones no alcanzan:** Veo siempre genera audio y "no dialogue" solo no frena el habla. Decí lo que sí pasa ("silent, mouth closed"). Si igual habla, se descarta la toma.
- No escribas "35mm", "IMAX" ni "film grain": aparece un borde de película con perforaciones.
- Carteles, pósters o remeras con texto → Veo inventa letras. Pedilos en blanco ("blank storefront signs").
- Cámara quieta si hay objetos que tienen que mantener su tamaño (la taza).

## Ejemplo: "NYRA en el apocalipsis zombie" — parte 1

| # | Toma | Narración |
|---|------|-----------|
| 1 | Medium, junto a la ventana, ciudad vacía de noche afuera, toma té. Slow push-in. Ambiente: viento, ciudad muerta. | Día uno del apocalipsis zombie. Plan: quedarme en el umbral, los zombies no tienen wifi. |
| 2 | Close-up de la taza vacía; ella la mira de reojo. Static. Ambiente: clink de porcelana. | Problema: se me acabó el té. |
| 3 | Medium, se pone la capucha y sale por la puerta. Slow pan. Ambiente: puerta, pasos. | No me dejaron opción. Tengo que salir. |
| 4 | Medium en la calle, zombie desenfocado al fondo, ella con cara de póker mira de reojo a cámara. Static. Ambiente: gruñido lejano. El corte a negro va en el montaje. | ...Ah, no. Vos no. Parte dos si llegamos a cincuenta seguidores. |

## Montaje

Bajá las tomas aprobadas a `videos-nyra/<serie>/` y armá un `plan.json` (rutas relativas al plan):

```json
{ "salida": "videos-nyra/zombie-p1.mp4",
  "tomas": [ { "video": "zombie/toma1.mp4", "texto": "Día uno del apocalipsis zombie. ..." },
             { "video": "zombie/toma2.mp4", "texto": "Problema: se me acabó el té." } ] }
```

```
node scripts/montar-video-nyra.mjs videos-nyra/zombie-p1.plan.json
```

El script `scripts/montar-video-nyra.mjs`:
- genera la voz con Edge TTS `es-AR-ElenaNeural` (msedge-tts del proyecto), pasando el texto por el mismo `TTSEngine.clean()` de `server.js` ("NYRA"→"Nira") y `applyPhonetics()` de `piper-phonetics.js`;
- escala/recorta cada toma a 1080x1920, las une, baja el ambiente al 35% y pone cada narración 0,4 s después del inicio de su toma (avisa si la voz dura más que la toma);
- quema subtítulos (el texto original, con "NYRA") y el handle **@nyravtia** arriba a la derecha;
- normaliza a **-14 LUFS** (loudnorm, pico -1,5 dBTP).

Corte a negro final: agregá como última toma un clip negro sin texto:
`ffmpeg -f lavfi -i color=black:s=1080x1920:d=1 -f lavfi -i anullsrc=r=48000:cl=stereo -shortest -c:v libx264 -c:a aac negro.mp4`

Revisá el resultado antes de mostrarlo: un frame por toma (`ffmpeg -ss <t> -i out.mp4 -frames:v 1 f.png`) y la sonoridad (`ffmpeg -i out.mp4 -af ebur128 -f null -`).

## Lecciones

(Sumá acá lo que aprendas en cada video: prompts que funcionaron, fallas de Veo con el personaje, costos reales.)

- **Datos fijos:** proyecto de Flow `20034370-4c64-4e68-ab4f-49392c5738eb`. Personaje **`NyraHD` = `63f350cf-8cdc-4329-87e7-fe3d320adb1d`** (diseño oficial, anime limpio; creado 2026-12-05 con `videos-nyra/personaje/ref_retrato.png` + `cuerpo.png`). El viejo `Nyra` (`5b2bb9f6…`, vistas pixel art) **no se usa**. Las vistas de referencia están en `videos-nyra/personaje/` (frente, perfiles, espalda, picado); usalas también como `reference_images` o frame inicial. Rasgos para el prompt: pelo corto lavanda desordenado con puntas verde lima, **ojos grises**, rubor, **lunar chiquito abajo del labio a la derecha**, buzo violeta oversize con capucha, cargo ancho violeta, auriculares negros al cuello, zapatillas violeta con suela clara. La cuenta está en `flow.google.com`, así que se usa r2v con `reference_entities` + `reference_entity_names`.
- **El personaje real manda sobre la ficha:** buzo violeta oscuro (no negro), cargo ancho violeta oscuro, auriculares negros al cuello, zapatillas, pelo corto lavanda con puntas lima. Estilo anime 2D con sombreado plano. Escribí eso en cada prompt.
- **veo-lite en esta cuenta:** Flow no muestra selector de duración. Con `duration` falla (exit 11, sin cobro); sin `duration` sale de 7,9 s. Cuesta **10 créditos** por toma y sale en 720x1280 (el montaje lo escala a 1080x1920). El archivo queda en `Downloads\gflow-cli\`: copialo a `videos-nyra/<serie>/`.
- **Toma 1 zombie (2026-12-05):** la cara, el pelo y la ropa salieron fieles. Pero "very slow push-in" igual hizo un zoom grande (de cuerpo entero a primer plano), apareció un cartel vertical con letras inventadas pese a "blank signs" y al final se dio vuelta de perfil en vez de mirar de reojo. Para la próxima: "locked-off static camera, no zoom"; sacar los carteles del prompt ("plain dark buildings, no signage") y describir la mirada final como "turns only her eyes toward the camera".
- **Toma 1 v2:** la ciudad arrasada (humo, fuego, patrulleros con luces, papeles volando) le dio el clima que buscaba el usuario: **para eso es Flow, no el 3D**. Siempre ambientar a lo grande. Problemas que siguen: aun con "locked-off static camera, no zoom", los últimos 2 s se acercan a primer plano; y en primer plano el pelo muestra textura rayada o tramada, heredada de las vistas pixel art del personaje, aunque se pida "NOT pixel art". Con r2v sobre este personaje el encuadre final no se controla. Solución: imagen limpia con Nano Banana (i2i desde el personaje) + `i2v` desde ese frame.
- **Toma 1 v3 (el método que funciona):** primero imagen con `nano-pro`, 9:16, `count: 2`, personaje como referencia y "smooth clean lineart… NOT pixel art, no dithering, no halftone" → sale limpia y elegís la mejor (descartá la que tenga texto legible, como "POLICE"). Después `i2v` con veo-lite desde esa imagen: el pelo queda limpio y el movimiento es natural (respira, el pelo se mueve, cambia el peso, toma el sorbo). Costo: imágenes por cuota diaria + 10 créditos el video. Defecto persistente de veo-lite: en los últimos ~2 s hace un acercamiento a primer plano aunque pidas cámara fija. Se resuelve en el montaje recortando la toma (en la v3, hasta 5,4 s), o se usa ese acercamiento como remate si la narración lo pide. Los ojos tienden a verde brillante: pedir "grey-green eyes".
- **Toma 1 con NyraHD (`videos-nyra/zombie/toma1-hd.mp4`, arranca de `hd-frame1a.jpg`):** el diseño sale fiel (ojos grises, cara limpia, ropa). El movimiento es natural: sorbo, mano al bolsillo, parpadeo. El acercamiento final de veo-lite vuelve a aparecer desde ~6,3 s y termina en primer plano mirando a cámara: usarlo como remate o recortar en el montaje.
- **Parte 1 terminada (`videos-nyra/zombie-p1.mp4`, plan en `videos-nyra/zombie-p1.plan.json`):** 4 tomas i2v + 1,2 s de negro. Las 4 narraciones entran en sus tomas. Costo total de la parte: 80 créditos, contando pruebas y una toma rehecha.
- **Trampa de i2v con acciones de ropa:** "finishes pulling the hood over her head", partiendo de un frame con la capucha a medio poner, hizo que **se la sacara**. Arrancá del estado *anterior* (capucha baja, manos agarrándola) y escribí el estado final explícito: "pulls her hood UP… leaves it ON for the rest of the shot". Revisá siempre la continuidad de vestuario entre tomas.
- **Elegir entre las 2 imágenes:** descartá la que tenga texto legible, fuego dentro de interiores o cosas sin sentido. Preferí el zombie lejos en vez de cerca.
- **El script de montaje** ahora corrige la ganancia después del loudnorm (que se quedaba en -15,4) y reporta los LUFS finales.
- **Canasta de invierno (`videos-nyra/nyra-canasta.mp4`, plan `videos-nyra/canasta.plan.json`, 2026-12-06):** 3 tomas i2v (t1a, t2a, t3b), cada una salida en el primer intento: **30 créditos en total**. En planos de detalle (manos y objetos) la referencia de NyraHD igual sirve para mantener las mangas y el color. Cámara fija con objetos: el tamaño se mantuvo, y en la toma 3 no hubo acercamiento final. Veo agregó lucecitas sobre la manta, y quedó lindo. Los carteles de la ciudad en la ventana salen como bloques verdes sin letras: aceptable.
- **Árbol violeta y lima (`videos-nyra/nyra-arbol.mp4`, plan `videos-nyra/arbol.plan.json`, 2026-12-06):** 3 tomas i2v (t1b, t2a, t3b), todas salidas en el primer intento: **30 créditos**. "the teacup STAYS on top… for the rest of the shot" funcionó: el estado final explícito sirve también para objetos, no solo para ropa. Si en la imagen aparecen los auriculares en la cabeza, descartala (en el diseño van al cuello). El aviso de "la voz se pasa" salta con unas 12 palabras en una toma de 7,9 s: escribí frases de 10 palabras o menos por toma.
- **En los guiones de TikTok no digas "chat"** (corrección del usuario, 2026-12-07): el que mira no está en el live. Hablale al espectador ("vos", "ustedes") o arrancá directo.
- **Videos con el 3D (`videos-nyra/nyra-padoru.mp4`, plan `videos-nyra/padoru.plan.json`, 2026-12-07):** grabación del visor sin OBS.
  - Copia de prueba (`animar-nyra/herramientas/copia_prueba.sh crear` + `arrancar`, puerto 3010). En el `obs.html` de la copia se agregan `__say`, `__n3d` y `__setFace`, y el modelo se elige con `?vrm=` (el viejo sale de `git show d70de06:public/avatar3d/NYRA.vrm`).
  - Se graba con `.claude/skills/videos-nyra/herramientas/grabar.py`, con el Python de gflow (`%APPDATA%\uv\tools\gflow-cli\Scripts\python.exe`, que ya trae Playwright) y `channel="chrome"` headless con GPU (166 fps).
  - Viewport 1080x1920 con `device_scale_factor=1`: con 540x960 y escala 2, el video sale en un cuarto del cuadro.
  - La boca sigue la envolvente RMS del mp3 de Edge TTS, cada 50 ms, y la forma la elige el texto.
  - En el video, la voz arranca **0,15 s antes** del `t_say` que mide el script: el recorte empieza en `t_say - 0,55` para que la voz caiga en el 0,4 del montaje.
  - Fondo: `public/backgrounds/lofi-bedroom.png`, puesto por JS.
  - El "¡puf!" se hace sin créditos: `.claude/skills/videos-nyra/herramientas/puf.py` (nube con PIL) + ruido rosa filtrado, a +9 dB, porque el montaje baja el audio de la toma al 35% (con `"ambiente": 0` no hace falta subirlo: se oye solo lo que mezcles aparte).
  - Los avisos de "la voz se pasa" aparecen por el silencio final del mp3: no importan si el habla termina antes.
- **Videos sin voz, con sonido de TikTok (`videos-nyra/nyra-nonchalant.mp4`, 2026-12-07):** el plan puede ir sin `texto`: el script ya no quema subtítulos vacíos, y el audio queda en silencio (-70 LUFS) para que el usuario ponga el sonido desde la app. El texto en pantalla se quema por toma con `drawtext textfile=` (arialbd 70, borde 0x2A0F40), sobre el buzo (y≈1380) y no sobre el pelo. Para el modelo viejo, `scuba_dance` y `six_seven` casi no se leen: `saludar` encadenado (`grabar.py … saludar,six_seven,saludar`) más un zoom pulsado (`scale=…:eval=frame`) da más energía. En la copia, el modelo nuevo es `?vrm=NYRA`.
- **"El primero que reacciona pierde" (`videos-nyra/nyra-reacciona.mp4`, 2026-12-07): 30 créditos, 1 imagen + 3 i2v, todas al primer intento.**
  - **Las 3 tomas salen de la misma imagen base** (`reacciona/base_a.jpg`): el escenario queda idéntico entre tomas, sin pelear la continuidad. Sirve para cualquier formato de "misma toma, pasa algo distinto".
  - Veo hizo bien acciones de caos en segundo plano (gato subiéndose a la cabeza, rayo, zombie contra el vidrio, libros cayendo) mientras ella seguía quieta.
  - En la toma 3 la taza desaparecía cuando se manchaba y el usuario pidió corregirlo. Se rehízo (10 créditos) con "she keeps holding the same white teacup in both hands for the ENTIRE shot; the cup never leaves her hands and never disappears" y repitiendo "the teacup still in her hands" en la acción final. Así salió bien: **los objetos que tiene en la mano también necesitan estado final explícito.** Si el MCP de gflow no conecta, el CLI anda: `gflow.exe video i2v --initial-frame … --model veo-lite --max-credits 10 --project … --out-file … --json "<prompt>"`, con las 3 variables de entorno.
  - Para el remate con voz al final de una toma, cortá la toma en dos (`t3a` sin texto y `t3b` con texto) y congelá el último cuadro con `tpad=stop_mode=clone`, así la frase entra completa.
  - Título fijo arriba con `drawtext box=1` (0x2A0F40@0.8) para que se lea sobre el pelo.
- **Instalación (Claude desktop en Windows):** la app virtualiza lo que los comandos de Claude escriben en `AppData\Roaming`, así que `uv tool install` corrido por Claude queda invisible para la terminal del usuario. Instalar desde la terminal del usuario, con `--python C:\Python311\python.exe` (el Python de Microsoft Store rompe el ejecutable de uv).
- **Zombie parte 2 (`videos-nyra/zombie-p2.mp4`, 2026-12-07): 40 créditos, 1 imagen + 4 i2v, todas al primer intento, el MCP volvió a andar.**
  - La toma 1 arranca del **cuadro base de la última toma de la parte anterior** (`zombie/t4a.jpg`): la continuidad entre partes sale gratis.
  - Las tomas 2–4 salen de una sola imagen base del kiosco (`zombie2/base_a.jpg`), como en "reacciona".
  - Cartel de agradecimiento: drawtext sobre la última toma desde 4,5 s, más `tpad` de 2 s con el último cuadro congelado (`zombie2/t4.mp4`).
  - Veo acerca al zombie de golpe (aparece al lado de ella en ~2 s en vez de caminar), pero se lee bien.
- **Zombie parte 2, versión 2 (corrección del usuario):** la v1 tenía 3 problemas. (1) El zombie se acercaba en una toma y volvía a la puerta en la siguiente. (2) Se oían los quejidos de Veo debajo de la voz. (3) Era simple y no tenía gancho. Cómo se arregló:
  - **Continuidad:** si un personaje se mueve en una toma, la base de las siguientes tiene que tenerlo ya en su lugar nuevo. Más fácil: una base con los dos juntos desde el principio y "stays right next to her the whole shot" en cada prompt.
  - **Sin sonido de los clips:** `"ambiente": 0` en el plan (el script lo soporta) y "Silent" en el prompt. Al usuario no le gustan los ruidos de Veo debajo de la voz.
  - **Gancho:** arrancar en plena acción (forcejeo por el té), con un cartel grande "PARTE 2 / EL ÚLTIMO TÉ" los primeros 3 s y la frase de conflicto en el primer segundo.
  - **Ritmo:** recortar cada toma a ~5,5 s para que no haya más de 2 s sin voz (medilo con `silencedetect=n=-45dB:d=1.5`). Veo dura 7,9 s y deja aire muerto.
  - **Zombie con diseño:** cicatrices cosidas, un ojo lima brillante y uno nublado, camisa de oficina rota, corbata roja, antebrazo vendado. Repetir la descripción corta en cada prompt.
  - **Cartel de cierre:** el texto completo ("GRACIAS POR LOS 50 SEGUIDORES"), en 2 líneas con `textfile=` y `text_align=C`.
  - Una toma tuvo una pava duplicada después de 4 s: se recortó en vez de rehacerla.
