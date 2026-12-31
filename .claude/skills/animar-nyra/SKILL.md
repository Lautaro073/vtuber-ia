---
name: animar-nyra
description: Cómo animar a NYRA (avatar 3D VRoid del visor en public/avatar3d) en Blender y llevarlo al visor como .vrma, y cómo revisarlo hasta que se vea natural. Usar siempre que el usuario pida una animación, gesto o pose nueva para NYRA 3D, quiera corregir una existente (saludo, té, festejo, caminar...), pase un GIF o video de referencia, o diga que algo "se ve raro / tieso / no natural". Incluye el circuito Blender → .vrma → visor, las medidas del modelo, los errores que ya cometimos y el método de revisión en grilla.
---

# Animar a NYRA

Skill viva: **al terminar cada animación, agregá lo que aprendiste en "Lecciones"** (y corregí lo que resultó estar mal).
El usuario no sabe Blender: todo se hace por script, en segundo plano, y se le muestra el resultado en el visor.
Sirve para cualquier agente (Claude Code, Antigravity/agy, Codex…): lo que depende de la herramienta está marcado.

## Antes de empezar: comprobá que tenés lo necesario

Esta skill necesita **tres capacidades**. Comprobalas al principio, no a mitad de la animación:

| capacidad | para qué | cómo comprobarla |
|---|---|---|
| Correr comandos en la PC | Blender en segundo plano, Python, el server de prueba | correr `"D:\blender-5.3.0-windows-x64\blender.exe" --version` y el chequeo del complemento VRM (abajo) |
| Ver imágenes | revisar los renders de Blender, la grilla y las capturas del visor | abrir un PNG cualquiera y describir lo que muestra |
| Navegador controlable | abrir el visor de prueba, ejecutar JavaScript en la página, sacar capturas | abrir `http://localhost:3010/obs?3d` y leer un valor con JavaScript |

**Si te falta alguna, avisale al usuario antes de empezar**, diciendo cuál falta y qué parte no vas a poder hacer:
- sin comandos: no podés animar (todo pasa por Blender en segundo plano). Decilo y no sigas;
- sin ver imágenes: solo podés revisar con números, y eso no alcanza para decir que se ve natural. Avisá que el usuario
  va a tener que mirar cada versión y describirte lo que ve;
- sin navegador: podés armar el `.vrma` y revisarlo en los renders de Blender, pero no comprobarlo en el visor.
  Avisá que el usuario tiene que abrir `/obs?3d` y probarlo.
No digas "listo" sobre algo que no pudiste ver ni medir: decí qué quedó sin comprobar.

**Blender y el complemento VRM.** Hay un solo Blender: `D:\blender-5.3.0-windows-x64\blender.exe` (5.3), en **modo
portable**. Sus ajustes y el complemento VRM están en `D:\blender-5.3.0-windows-x64\portable\` (no en `%APPDATA%`): así
todos los agentes ven lo mismo, aunque corran aislados y vean otra carpeta de usuario (pasó con agy: veía vacío el
perfil de `%APPDATA%`). El 5.2 de `C:\Program Files` se desinstaló (nov 2026). Comprobalo con este comando; tiene que
mostrar `VRM: ['bl_ext.blender_org.vrm'] op: True` y la carpeta `portable`:
```
"D:\blender-5.3.0-windows-x64\blender.exe" --background --python-expr "import addon_utils,bpy
mods=[m.__name__ for m in addon_utils.modules() if 'vrm' in m.__name__.lower()]
ok=True
try: bpy.ops.import_scene.vrm.get_rna_type(); bpy.ops.export_scene.vrma.get_rna_type()
except Exception as e: ok=repr(e)[:80]
print('VRM:', mods, 'op:', ok); print('config:', bpy.utils.resource_path('USER'))"
```
Ojo: `hasattr(bpy.ops.import_scene, 'vrm')` siempre da `True` (es un proxy dinámico); la prueba real es `get_rna_type()`.
Si falla, no instales otro Blender ni cambies de versión ni de carpeta: avisale al usuario.

**Shell en Windows.** Los scripts `.sh` se corren con Git Bash, llamándolo explícito:
`"C:\Program Files\Git\bin\bash.exe" .claude/skills/animar-nyra/herramientas/copia_prueba.sh …`.
Desde PowerShell, `bash` a secas abre el WSL de Windows (que acá no tiene distros) y falla.

## Herramientas según el agente

- **Claude Code**: `preview_start "nyra-copia"` levanta la copia y la muestra en el navegador del panel;
  `preview_stop` la apaga. Las herramientas `mcp__Claude_Browser__*` ejecutan JavaScript y sacan capturas.
- **Antigravity (agy) u otros con navegador propio**: levantar la copia con el script y abrirla en su navegador:
  ```
  bash .claude/skills/animar-nyra/herramientas/copia_prueba.sh crear     <carpeta_temporal>
  bash .claude/skills/animar-nyra/herramientas/copia_prueba.sh restaurar-launch <carpeta_temporal>
  bash .claude/skills/animar-nyra/herramientas/copia_prueba.sh arrancar  <carpeta_temporal>   # http://localhost:3010/obs?3d
  bash .claude/skills/animar-nyra/herramientas/copia_prueba.sh parar     <carpeta_temporal>
  bash .claude/skills/animar-nyra/herramientas/copia_prueba.sh limpiar   <carpeta_temporal>
  ```
  En Windows, `bash` = `"C:\Program Files\Git\bin\bash.exe"` (ver "Shell en Windows"). `parar` apaga solo el `node` que
  escucha en el 3010, después de verificarlo. `copia_prueba.sh` copia `server.js` junto con sus dependencias locales en la
  raíz del workspace (como `piper-phonetics.js` cuando existe) y enlaza `node_modules`.
  Si tu herramienta cierra los procesos cuando termina el comando, el server de prueba muere con la terminal: levantalo
  como proceso independiente (o en una terminal que quede abierta) y apagalo igual con `parar`.
- **Para todos**: Blender, `grilla.py`, `cloth_collision.py` y los scripts de Blender son comandos comunes y andan igual en cualquier agente. En helpers de rotación sobre este rig (`rotate_about`/`reset_pose` y resolvers iterativos), guardar cuaterniones iniciales (`capture_arm_quats`/`init_quats`) antes de iterar y fijar `pb.scale = (1, 1, 1)` y `pb.location = (0, 0, 0)` tras escribir `pb.matrix` evita acumulación de escala o doble rotación entre pasadas.
  - **Opciones clave de `cloth_collision.py`**: usar `evaluate_contact_regions` para verificar por zona (`TORSO`, `R_SLV`, `L_SLV`, `FACE`) si palma, base, falanges y yemas logran contacto real o quedan flotando; `zone_margins` cuando una zona de apoyo requiere holgura fina manteniendo mayor margen en `TORSO`; `allow_uncurl=False` si la mano debe conservar cierre de puño o agarre (`True` para relajar dedos ante colisión); y `hand_rot_sides` solo en brazos donde `fix_interpolated_frames` pueda rotar `Hand` sin alterar un apoyo fijo como el mentón.
- **Nunca apagues ni reinicies el server del puerto 3000**: es el del directo. Antes de cerrar cualquier proceso,
  verificá cuál es (puerto, nombre, quién lo arrancó). Si el 3000 no responde, avisale al usuario; no lo levantes vos.

## El circuito

1. **Referencia (obligatoria: nunca animar sin una).** Animar de memoria es lo que dio el primer saludo "raro"; con un
   GIF de referencia salió natural en una vuelta.
   - **Si el usuario adjunta una** (GIF, video, imagen, link), usá esa.
   - **Si no adjunta nada, investigá vos antes de animar**: buscá en internet GIFs o videos de una persona real haciendo
     ese gesto, de frente a cámara, de cuerpo entero o medio cuerpo (búsquedas tipo "<gesto> gif", "<gesto> reference
     animation", "<gesto> mocap"; Tenor, Giphy, referencias de animación). Elegí la que se vea más natural y que encaje
     con NYRA (personaje tranquilo, un poco sarcástico), y contale al usuario cuál elegiste y por qué, con el link.
     Si hay varias buenas, compará 2 o 3 y quedate con lo mejor de cada una.
   - **Si no encontrás nada que sirva** (o no tenés navegador/búsqueda), **frená y pedile una referencia al usuario**:
     decile qué buscaste y qué tipo de GIF o video necesitás. No inventes el movimiento.
   - Con la referencia, sacá sus cuadros y estudialos antes de animar (ver `herramientas/gif_cuadros.js`).
     Anotá: altura de mano/codo respecto a la cabeza, de dónde sale el giro (codo, muñeca), cuánto va a cada lado,
     ritmo (cuadros por vaivén), qué hacen los dedos, la cabeza y el torso.
   - Usá solo referencias públicas para estudiar el movimiento: no copies ni subas al repo el GIF ajeno.
2. **Script de Blender** en `scripts/blender/<gesto>.py`, copiando la estructura de `scripts/blender/despedida.py` (o `saludo_agy.py`)
   (importa `public/avatar3d/NYRA.vrm`, pone cuadros clave, exporta `public/avatar3d/<gesto>.vrma`, renderiza controles).
   Blender: `D:\blender-5.3.0-windows-x64\blender.exe` con el complemento VRM (extensión oficial `vrm`).
   ```
   & "D:\blender-5.3.0-windows-x64\blender.exe" --background --python scripts/blender/<gesto>.py -- public/avatar3d/NYRA.vrm public/avatar3d/<gesto>.vrma <carpeta_renders>
   ```
3. **Revisar los renders en grilla** (`herramientas/grilla.py`) desde frente, perfil y arriba. Corregir y repetir.
4. **Visor e integración**: agregar el gesto a `CLIPS` en `public/avatar3d/vrm.js` con la lista de huesos que toma del archivo
   (solo los que anima; el resto sigue en código). Si el `.vrma` no carga, queda el gesto en código de `GESTURES`:
   probar también bloqueando la descarga del `.vrma` y verificar los ejes normalizados VRM directo en Three.js de forma independiente a Blender.
   El nombre tiene que existir también en `GESTURES` de `memoria.js` (los que la IA puede pedir con `[GESTO: …]`),
   agregando pruebas en `scripts/test-memoria.mjs` para nombre canónico exacto, sinónimos y conflictos o negaciones entre gestos.
5. **Revisar en el visor** con una copia aislada (`herramientas/copia_prueba.sh`, ver "Herramientas según el agente"):
   números + capturas desde 3 vistas.
6. **Mostrárselo al usuario** en bucle en el navegador, y recién con su OK, commit.

## Medidas del modelo (coordenadas del visor: y arriba, el modelo mira a +Z, su mano derecha está en x < 0)

En Blender: `three(x, y, z) → Vector((x, -z, y))` (z arriba, el modelo mira a -Y). Cabeza en Blender ≈ (0, 0.025, 1.386).

| punto | posición |
|---|---|
| hueso cabeza (base) | (0, 1.386, -0.025) — los ojos ≈ 1.45 |
| cuello | (0, 1.313, -0.034) |
| hombro derecho (UpperArm) | (-0.106, 1.275, -0.03) |
| brazo colgando: codo / nudillo medio | (-0.18, 1.07, -0.03) / (-0.24, 0.79, -0.01) |
| antebrazo codo→nudillos | 0.28 |
| frente del buzo en reposo (`Body`/`Tops`, `x ∈ [-0.10, 0.10]`, `z ∈ [1.05, 1.15]` Blender) | `y = -0.1075..-0.133` m |
| manga en antebrazo en reposo (`J_Bip_L_LowerArm` dominante, `Tops` Blender) | radio mediano `~5,9 cm`, p90 `~7,3 cm`, máx `~8,0 cm` |
| asa de la taza (`taza.glb`, sin escalar) | y 0.030–0.067, z -0.056 a -0.080 |

Huesos (Blender, VRoid): `J_Bip_C_{Hips,Spine,Chest,UpperChest,Neck,Head}`, `J_Bip_{L,R}_{Shoulder,UpperArm,LowerArm,Hand}`,
dedos `J_Bip_R_{Thumb,Index,Middle,Ring,Little}{1,2,3}`. En el visor: nombres humanoides de VRM
(`rightUpperArm`, `rightIndexProximal`, `rightThumbMetacarpal`…); los nodos normalizados se llaman `Normalized_J_Bip_…`.

## Cómo posar sin adivinar (lo que funcionó)

- **Apuntar huesos a posiciones objetivo** (`aim`), no girar ángulos a ojo: codo hacia un punto, antebrazo hacia los nudillos.
  Las posiciones se piensan en el espacio (¿dónde está la mano respecto a la cara?), que es lo que el usuario ve.
- **Giros con signo comprobado** (`rotate_toward`): girar, medir hacia dónde se movió la punta y, si fue al revés, invertir.
  Nunca asumir que "x positivo es adelante": en este esqueleto depende de la pose (ver Lecciones).
- **Buscar la orientación por medición**: p. ej. la palma a cámara se encontró probando giros de muñeca y midiendo la
  normal de la palma (`palm_forward`). Con números, no con capturas.
- **Mover los objetivos con el torso**: si el torso se inclina, transformar los objetivos de la mano con el movimiento del
  pecho para que la mano acompañe al cuerpo; el brazo libre apunta a posiciones fijas del mundo (cuelga por gravedad).
- **Trayectorias**: entre dos poses lejanas poné una intermedia (la mano pasa frente al pecho con el codo doblado).
  Interpolar directo abre el brazo hacia el costado o lo pasa por detrás del cuerpo.
- **Objetos en la mano (taza, etc.): fijos a la mano**, con la misma cuenta en Blender y en el visor. El objeto no se
  orienta solo: lo inclinan el brazo y la muñeca. Para llevarlo a un punto (el borde de la taza al labio) usar un
  buscador que mueva el brazo y mida el objeto, como `solve()` en `scripts/blender/tomar_te.py`.
- **Límites del cuerpo**: la muñeca admite ~20° de desviación lateral (radial/cubital), mientras la flexión palmar
  tolera un rango mayor y el giro (pronación/supinación) va en el **antebrazo**, nunca solo en la mano (sin huesos
  de giro, la muñeca se retuerce como un caramelo). Al auditar ángulos articulares, distinguir el ángulo 3D total
  antebrazo–mano de la desviación lateral y la torsión axial reales. La mano sigue al antebrazo: para cambiar hacia
  dónde apunta, mover el codo.
- **Artefactos de deformación y silueta en ropa**: ante pinzamientos, caras invertidas o marcas de contorno (*outline*
  MToon en hombros o pliegues), diagnosticar aislando malla de piel frente a prenda, comparando con el estado en
  reposo y revisando clavícula, hombro y codo antes de asumir un error de peso o tocar el modelo base. Aducir el brazo
  superior sin suficiente avance frontal tiende a comprimir pliegues e invertir caras internas hacia cámara.
- **Superficie real y colisiones (`cloth_collision.py`)**: Para gestos con contacto corporal, utilizar la superficie deformada del avatar como referencia, no solo las posiciones de los huesos. El volumen del buzo y las mangas modifica significativamente los puntos de contacto. Usar `cloth_collision.py` cuando corresponda, respetando sus límites de detección (regiones cubiertas, mallas abiertas si no se cierran explícitamente, y aproximaciones entre telas).
- **Dedos con una bisagra por dedo** (eje sacado del primer tramo): comprobar `.dot(n_world) < 0` falange por falange invierte `b2`/`b3` en cuanto `b1` supera ~90° (doblando la punta hacia afuera). Verificar el signo de `hinge` una sola vez en `b1` y aplicar el mismo signo para `b2` y `b3`.
- **Para manos y agarres, pedile fotos al usuario** si no las pasó: un GIF de cuerpo entero no muestra los dedos.

## Principios que hacen que se vea natural (aprendidos con el saludo)

- **Todo el cuerpo acompaña**: el torso compensa el peso del brazo (se inclina al lado contrario), el pecho gira apenas,
  el cuello endereza la mitad, la cabeza se inclina hacia la mano, el otro brazo no queda tieso. Sin esto "se ve tieso".
- **Superposición**: hombro y codo arrancan primero, después antebrazo, muñeca y dedos; el pecho llega 1 cuadro tarde y
  la cabeza 2 (`key(frame, finger_lag, body_lag)`).
- **Amago y rebote**: cargarse apenas al lado contrario antes del gesto y pasarse un poco del centro al terminar.
- **El giro sale de la articulación correcta**: un saludo es un limpiaparabrisas desde el codo con la muñeca exagerando,
  no la mano desplazándose de lado.
- **Asimetría de la referencia**: el saludo va más hacia la cabeza que hacia afuera. Copiar la referencia, no simetrizar.
- **Dedos vivos**: cascada (índice más recto, meñique más curvo), se juntan o abren en abanico según la fase, las puntas
  llegan un cuadro tarde; el pulgar nunca en pose T (acercarlo al índice y curvarlo).
- **Intensidad**: la primera versión suele quedar tímida (2 cm no se notan). Medir y subir hasta que se vea en el encuadre.
- **Ritmo**: 30 cuadros/s; un vaivén de saludo ≈ 0,4 s (12 cuadros ida y vuelta).

## El ojo: disciplina de revisión (lo que más mejora el resultado)

La calidad no sale de la primera versión: sale de **renderizar, mirar, medir y corregir varias veces**. El saludo
necesitó tres versiones y varias rondas cada una. No es opcional ni depende de "ser meticuloso": seguí estos pasos.

1. **Mínimo dos rondas** de render → revisión → corrección antes de mostrarle algo al usuario. Si en la segunda ronda
   encontrás otro error, hacé una tercera.
2. **Describí por escrito cada imagen de la grilla** antes de decidir: dónde está la mano respecto a la cara (arriba,
   abajo, adelante, atrás), qué hacen el codo, los dedos, la cabeza, el torso y el otro brazo. Escribirlo obliga a
   mirar de verdad; "se ve bien" sin describir no cuenta.
3. **Repasá la lista de errores conocidos** (sección Revisión) imagen por imagen.
4. **Compará contra la referencia** lado a lado si el usuario pasó una: altura, de dónde sale el giro, asimetrías, ritmo.
5. **Medí con números** los puntos clave (mano, codo, cabeza) y compará con los objetivos. Si la imagen y los números no
   coinciden, creele a los números y averiguá por qué la imagen engaña.
6. **Después del último cambio, otra grilla nueva**: nunca digas que está bien con capturas de una versión anterior.
7. **Reportá lo que viste, incluidos los errores** que encontraste y corregiste, y lo que quedó sin comprobar
   (p. ej. "no lo vi de corrido, solo cuadros sueltos").

## Revisión (obligatoria antes de decir "está bien")

- **Auditoría completa de colisiones**: Auditar la animación final exportada cuadro por cuadro y sin reducir el muestreo de vértices relevantes. Un resultado sin colisiones en las poses clave no garantiza que los cuadros interpolados estén libres de penetraciones. Revisar también ambos brazos después de modificar cualquiera de ellos.
- **Contacto real frente a cero colisiones**: evaluar por separado si existe penetración geométrica real, contacto superficial aceptado (por ejemplo apoyo parcial con dedos y yemas sin exigir palma completa) o separación flotante vista desde perfil y tres cuartos. Cuando la malla deformada se vea limpia en cámara y los contactos funcionen, no alejar manos o brazos artificialmente solo para perseguir un cero absoluto frente a roces sub-milimétricos.
- **Auditorías independientes en Blender**: ejecutar la validación final de cada VRMA en una instancia limpia de Blender. Se detectaron lecturas de geometría sin deformar al importar modelos consecutivamente dentro de una misma sesión. Comprobar que la malla evaluada responde realmente a los cambios de pose antes de aceptar las mediciones.
- **Rostro y boca**: En gestos con contacto facial, comprobar la malla Face, los dedos, la muñeca y la visibilidad de la boca desde la cámara del directo. El corrector de colisiones piel-buzo no cubre automáticamente el rostro.
- **Grilla**: 5–8 cuadros × frente / perfil / arriba. Mirar cada imagen buscando lo obvio: mano detrás del cuerpo,
  brazo de zombi, ropa que se rompe (axilas del buzo), palma de canto, dedos tiesos, objetos flotando o mal agarrados,
  parpadeo sobre ojos cerrados, cuerpo quieto mientras el brazo se mueve.
- **La vista de arriba decide adelante/atrás**; la de perfil engaña (una mano estirada al costado queda cerca de la
  cámara y parece estar adelante de la cara). Arriba: los pies quedan abajo = adelante.
- **Números > capturas**: medir posiciones de mano, codo, cabeza (`getWorldPosition`) en cada cuadro clave y compararlas
  con los objetivos. Las capturas del navegador de prueba llegan atrasadas: la pestaña queda "oculta" y corre a ~1,5 fps
  (usa la GPU, no es problema de OBS). Esperar ≥1,5 s tras cambiar la pose antes de capturar.
- **Congelar un cuadro** en el visor: `__G.t1 = { ...G, dur: 999, clip: () => G.clip(t, 1) }; nyra3d.gesture('t1')`
  (para gestos en código: `pose: (p, rest) => G.pose(t, rest)`, y `walkP: () => t` si camina).
- Primeros planos para manos y dedos; plano entero para el cuerpo; una línea vertical de referencia muestra la inclinación.

## Lecciones (agregar al final de cada animación)

- **Saludo (nov 2026)**: tres versiones. 1) Mano en la mejilla y desplazamiento lateral: "se ve raro". 2) Siguiendo un GIF:
  mano a la altura de la frente, limpiaparabrisas desde el codo, dedos en abanico: aprobado. 3) Con el cuerpo acompañando:
  "esta es la buena". El usuario nota enseguida lo tieso: siempre animar el cuerpo, no solo el miembro.
- En el visor, con ángulos Euler en huesos normalizados, `x` del brazo **no** es "adelante" fijo: con el brazo colgando,
  x negativo lleva el codo adelante, pero doblar el antebrazo en `z` lo sube **hacia atrás**. Se resolvió midiendo.
- Mano de taza: el asa se engancha en la 2.ª falange del índice, pulgar acostado encima, resto doblado debajo; la taza
  se orienta sola cada cuadro (derecha al sostener, hacia los labios al tomar) en vez de depender del giro de la mano.
- Festejo: brazos arriba rompen las axilas del buzo; puños frente al pecho con codos al costado funciona.
- Caminar: sin piernas alternadas se desliza; brazos opuestos a las piernas.
- Herramientas: `sed` de reemplazo puede pisar también la definición de la función (pasó con `walkOff`/`walkPose`):
  usar reemplazos exactos con Python y verificar con `node --check`.
- Los cambios de otra IA (GPT) en este visor se dejaron en la rama `gpt/animaciones-vrma`: no mezclarlos con main sin
  que el usuario lo pida.
- Cada agente puede ver una carpeta de usuario distinta (agy corre aislado y veía vacío `%APPDATA%`). Lo que tienen
  que compartir todos va a una ruta fija: por eso Blender quedó en modo portable en `D:\`. Y un chequeo tiene que probar
  lo real (`get_rna_type()`), no algo que siempre da `True`.
- Procesos en Windows: el PID que da Git Bash (`$!`) no es el del `node` real, así que `kill` puede apuntar a otro
  proceso. Por eso `parar` busca quién escucha en el 3010 y verifica antes de apagar. Pasó que el server del directo
  (3000) apareció apagado justo después de un `kill` sin verificar: nunca matar procesos a ciegas.
- **Saludo de agy (nov 2026)**, con el mismo GIF: mano más baja (frente) y ~19 cm adelante del cuerpo, antebrazo hacia
  la cámara; el mío, más alto y amplio. Mismo ritmo (0,4 s por vaivén). Ninguno es "el correcto": es estilo, decide el usuario.
  Lo que aprendió agy en Blender 5.3:
  - `bpy.ops.wm.read_factory_settings(use_empty=True)` **descarga los complementos** (se pierde el de VRM). Para
    vaciar la escena, borrar `bpy.data.objects` sin resetear ajustes (o volver a habilitar el complemento).
  - Acciones por capas: `action.fcurves` ya no existe; las curvas están en
    `action.layers[0].strips[0].channelbags[0].fcurves`. Al insertar `rotation_quaternion`, forzar
    `q.dot(q_anterior) >= 0` (si no, `q.negate()`): si no, la interpolación puede dar una vuelta de 360°.
  - Apuntar un hueso a un objetivo **más cerca que su largo** (muñeca a menos de 0,215 m del codo, p. ej. al bajar el
    brazo) hace que se pase de largo y la mano quiebre la muñeca hacia atrás. En transiciones, usar dirección relativa
    desde el codo/muñeca reales, no puntos fijos cortos.
  - Pulgares de `NYRA.vrm`: girar `Thumb1/2` en `Y` es torsión pura (no mueve la punta), y los signos `X`/`Z` del
    pulgar izquierdo no son espejo del derecho: medir cuánto se mueve la punta antes de asumir signos.
  - Visor: `nyra3d.gestures` se arma una sola vez, antes de que carguen los `.vrma`, así que un clip con nombre nuevo
    agregado solo en `CLIPS` no aparece en la lista, aunque `nyra3d.gesture(nombre)` sí lo reproduce.
- **Velocidad**: no marcar una velocidad como "error" sin medirla contra la referencia. Al comparar, contar en el GIF
  cuántos cuadros tarda en subir y bajar la mano y compararlo con los cuadros del `.vrma`.
- **Té en Blender (nov 2026)**, con un GIF de April (Parks and Rec) para el sorbo y fotos del usuario para el agarre.
  Lo que hubo que corregir, en orden:
  - **El objeto va fijo a la mano**: si el visor orienta la taza solo, "se adapta al brazo" y al tomar se va de costado.
    Ahora la mueven el brazo y la muñeca; `tomar_te.py` y `vrm.js` hacen la misma cuenta (eje de la taza = fila de
    nudillos meñique→índice, asa del lado de la palma) y un buscador (`solve`) mueve el brazo hasta que el borde toca
    el labio con la inclinación pedida. Se mide en el visor: borde→labio, inclinación y vuelco al costado.
  - **Agarre de taza** (fotos): mano horizontal con los nudillos en fila vertical, índice enganchado en el asa, pulgar
    encima, mayor debajo, anular y meñique cerrados contra la palma. Cerrados a medias parecen una garra.
  - **Al tomar, la taza va derecha con el asa al costado** (un poco adelante): con la palma a la cara el asa apunta a
    cámara y la taza "se cruza"; con el asa justo al costado el codo tendría que ir detrás del cuerpo (imposible).
  - **El giro del antebrazo se aplica al antebrazo, no a la mano**: el modelo no tiene huesos de giro y torcer la mano
    retuerce la muñeca como un caramelo ("¿qué le pasó a la muñeca?"). La muñeca se dobla al costado ~20° como mucho.
  - **Dedos: una bisagra por dedo**, sacada del primer tramo. Con un eje por falange (`dirección × palma`), al cerrar
    ~90° el eje se da vuelta y la falange siguiente dobla para afuera (le pasó al meñique).
  - `bend()` con ángulo negativo igual movía la punta hacia `want`: para valores con signo usar `signed()`.
  - Revisar con **la cámara del directo** (0, 1.236, 2.4): de cerca la mano no tapaba nada, desde abajo tapaba un ojo.
  - Buscadores en Blender: corregir con componentes de vectores (los ángulos saltan al dar la vuelta), arrancar con una
    búsqueda gruesa, pasos cortos, y nada de probar 180 giros por pose (tardaba más de 15 minutos; usar la cuenta directa).
  - La inclinación de la taza sale de cuánto sube el antebrazo (sostenida: antebrazo horizontal; sorbo: sube 30–45°
    con el codo al costado). Si el buscador no converge o da la taza dada vuelta, revisar primero la pose del codo.
  - Hicieron falta ~8 vueltas con el usuario: se adapta al brazo → agarre de garra → muñeca quebrada → taza cruzada →
    meñique para afuera. Cada una la vio el usuario antes que yo: mirar de cerca la mano en cada pose clave (frente, 3/4
    y desde arriba) y comparar con su foto antes de mostrar.
  - Si el puerto 3010 está ocupado (otro agente con su copia), cambiar el puerto de `nyra-copia` en `launch.json`
    después de `crear` (p. ej. 3011) y antes de `preview_start`.
- **Six seven en Blender (nov 2026)**, con ambas manos alternando y márgenes de OBS:
  - La normal de la palma con `Index1`/`Little1` cambia de signo entre manos: en la derecha es `(Index1 - Hand) × (Little1 - Hand)`;
    en la izquierda, el orden inverso (`(Little1 - Hand) × (Index1 - Hand)`).
  - Márgenes seguros del encuadre de OBS (`1015×1275`, con la cámara actual): `x` dentro de `±0.24` y manos a una altura
    `≥ ~0.95` (coordenadas de Blender). Fuera de eso se cortan en pantalla.
  - Para probar una rama o worktree, corré el `copia_prueba.sh` de esa worktree: el script toma como raíz su propia carpeta,
    así que copia esa rama (no hace falta copiar archivos a mano).
- **Variante `six_seven_numeros` en el visor (dic 2026)**: los números `6` y `7` flotantes con destellos van como capa 3D
  en `vrm.js` (`createSixSevenFx` con `CanvasTexture` + `THREE.Sprite` agregados directo a `scene` en espacio mundo, ya que
  `VRMUtils.rotateVRM0` gira `vrm.scene` 180° en `Y`), sincronizados con `head` y `rightHand`/`leftHand` reutilizando
  `six_seven.vrma` sin tocar el gesto base; `sideX = ±0.232` despeja puntas de pelo y bordes de `1015×1275` incluso en 3/4.
- **Gestos expresivos y `suspirar` / `encogerse_hombros` (dic 2026)**: `NYRA.vrm` tiene ojos L/R independientes
  (`Fcl_EYE_Joy_R`, `Fcl_EYE_Close_L/R`) y `Fcl_MTH_SkinFung_R/L` (asimetría de comisura/colmillo útil para `smirk`),
  mientras `VRMC_vrm.lookAt` topa el desvío ocular en `8°/12°` a `90°` (ampliable limpiamente a `13°/16°` vía
  `vrm.lookAt.applier.rangeMapHorizontalInner/Outer.outputScale` para `mirar_reojo` sin salirse de la esclerótica).
  Gestos cortos de cara/cabeza (`guinar`, `sonreir_de_lado`, `mirar_reojo`) se resuelven directo en `vrm.js` con
  `SPLIT_EXPR` + `gazeAt` + `spine/chest/neck` en `base` y suprimiendo `blink` durante gestos oculares. Para `Shoulder`
  en Blender (`~7 cm`), `clav_lift` necesita `~0.20–0.35 rad` (siempre con `clav_fwd=0`). En Antigravity, usar el MCP
  `chrome-devtools` (`evaluate_script`, `take_screenshot`) directo sobre `/obs?3d` para inyectar JS de prueba sin
  modificar `vrm.js` en la copia.
- **`scuba_dance` en Blender (dic 2026)**: brazo derecho extendido recto al frente (no doblado en L) con `hand_dir`
  relativo a la muñeca real y paso intermedio suave cada medio barrido dentro de `|x| <= 0.24`; mano izquierda fija frente
  a nariz/boca con `ClothCollider(arm, include_face=True)`. Mantener cadera y `Spine` quietos al centro y girar solo
  `Chest`/`UpperChest` siguiendo el barrido del brazo evita rigidez mecánica tipo péndulo.
- **`mostrar_taza` y `senalar` en Blender + visor (dic 2026)** (`mostrar_taza.vrma`, `senalar.vrma`):
  - **Taza a dos manos (`mostrar_taza`)**: importar `taza.glb` (escala `0.8`) en Blender con la misma base que `vrm.js` (`[cx, -cz, cy]` desde `R_Hand`/`Index1`/`Little1`) permite calcular el `cup_mid` real y posar la mano izquierda envolviendo la base/costado sin atravesar la porcelana ni asomar el pulgar detrás del borde (`hand_dir` casi horizontal y `thumb_open < 0`). En `vrm.js`, `cupAt(p)` oculta la taza durante los primeros/últimos ~0.18 s de entrada y salida en gestos con `ownEase: true`.
  - **Puño señalador (`senalar`)**: limpiar los cuaterniones de dedos al inicio de `pose_fingers` (si no, queda acumulado el `curl=0.25` de `apply_rest` y dobla la falange distal) y alinear `Index2`/`Index3` colineales con `Index1` para anular la curvatura nativa de la malla VRoid (`Bend12=0°, Bend23=0°`). Con mano semi-pronada, `bend_signed` en el pulgar hacia `n_world` puede estirarlo hacia abajo formando una "V"; usar `aim_bone` sobre `Thumb1..3` hacia `Middle1/2/Ring2` lo cierra limpio contra el puño. Afinar `Hand` midiendo `Index1 → Index3.tail` (`index_aim`) corrige el ángulo descendente del rig VRoid y apunta recto al lente; la expresión `verdict` en `SPLIT_EXPR` (`Fcl_EYE_Angry` + `Fcl_EYE_Close_L` + `Fcl_MTH_SkinFung_R`, suprimiendo `blink`) da gesto serio/smug de juez.
  - **Prioridad en `memoria.js`**: registrar `mostrar_taza` antes que `tomar_te` y `senalar` antes que `saludar` y `mirar_reojo` para que frases compuestas (`"mostrar la taza de té"`, `"señalar con la mano ladeando la cabeza"`) no caigan en gestos más amplios.
- **Cruzar brazos y pensativa en Blender (nov 2026)** (`cruzar_brazos.vrma`, `pensativa.vrma`):
  - **Pliegues del buzo en hombros (`Tops_01_CLOTH`)**: adelantar demasiado la clavícula (`clav_fwd > 0`) junto con codos muy cerrados pincha la malla y genera picos en hombros; validar hombros y axilas en grilla.
  - **`cloth_collision.py` y `pensativa`**: usar `include_face=True` (aislando y cerrando `Face_00_SKIN`, pues `Face` completo tiene bordes abiertos) en gestos faciales. Aun así, contrastar tela-contra-tela, cuello del buzo y paridad radial con renders reales.
  - **Visor y `memoria.js`**: verificar los ejes normalizados de VRM (`x < 0` adelanta el brazo desde reposo) para respaldos procedurales y ubicar los nuevos gestos compuestos antes que reglas más amplias como `saludar` (`/salud|mano/`).
- **Capa automática del visor (nov 2026)**, en el bucle de `vrm.js`, sin `.vrma`: respiración (spine + upperChest
  desfasado), peso de cadera lento, cabeza que deriva con dos senos (`wob`) y gira más al hablar, cuello que cabecea con
  la apertura de boca suavizada (`voice`, sale de los visemas) y mirada con escapes cortos (`gaze`, un Object3D que
  persigue a la cámara + desvío; pensando, arriba a un costado). Todo ≤ ~5°: medido y visto de frente, 3/4 y perfil.
  - Para probar el habla sin IA: `POST /api/tts/speak` con `x-panel-key: prueba-local-3d` (texto fijo, en la copia).
  - El estado sale de `#avatar.className`: forzar `'avatar thinking'` con un `setInterval` para revisar la pose de pensar.
  - Para mirar de costado mover `__cam` (el bucle pisa `vrm.scene.rotation.y` en cada cuadro) y devolverla al final.
  - Al copiar un `vrm.js` nuevo a la copia de prueba se pierden los ganchos (`__scene`, `__cam`…): volver a aplicarlos.
- **`shh` (silencio de Faker) en Blender + visor (dic 2026)** (`shh.vrma`, `scripts/blender/shh.py`, reusa funciones de `senalar.py`):
  - **Contacto dedo-labio con buscador + medición, no a ojo**: `ik_elbow` (codo por 2 huesos con polo) + bucle que mueve la
    muñeca hasta que un punto de la falange distal llega al labio, y otro bucle que corre el objetivo adelante/atrás hasta
    que la piel del índice queda a `−0,5 mm` de `Face_00_SKIN` (`collider._signed_zone_distance(..., "FACE")` sobre
    `finger_verts["R"]["Index"]`). Apuntando el eje del hueso a "labio + radio del dedo" quedaba 8 mm adentro.
  - **Medidas de la cara** (Blender, reposo, `x=0`): labio `z 1.383, y −0.073`; base de nariz `z ~1.40`, punta `z 1.408,
    y −0.089`; mentón `z ~1.354, y −0.055`. La boca es textura plana: el dedo apoyado la tapa entera.
  - **Índice vertical = puño adentro del cuello**: con el índice 100 % vertical, el puño cae en el cuello del buzo y entre
    los **auriculares** (`Accessories`, no los cubre `cloth_collision.py`: medir aparte con un BVH). Inclinar el índice
    ~22° hacia atrás (`index_aim (0.16, 0.36, 0.92)`) deja el puño ~5 cm delante del mentón; de frente se sigue viendo vertical.
  - **Transiciones de mano que se dan vuelta**: de la cadera (dedos abajo) al mentón (índice arriba) en 5 cuadros la mano
    giraba 180° de golpe. Paso intermedio con la mano apuntando adelante frente a la panza, y al bajar soltar el índice
    (`finger_curl`, sin `point_strength`) o parece que señala a cámara.
  - **Visor con el panel oculto**: `setAnimationLoop` usa `requestAnimationFrame` y en el navegador del panel oculto **no
    corre nada** (las posiciones no cambian). En la copia, inyectar en `obs.html` antes del `importmap`:
    `if (location.search.includes('raf=timer')) window.requestAnimationFrame = cb => setTimeout(() => cb(performance.now()), 33);`
    y abrir `/obs?3d&raf=timer`. `nyra3d` es local del módulo de `obs.html`: disparar con
    `POST /api/gesture {name}` y `x-panel-key: prueba-local-3d`; congelar con `__G.<gesto> = { ...orig, dur: 999, clip: (t,k) => orig.clip(T,1) }`.
  - **Contacto en el visor**: guardar el labio en espacio local de `J_Bip_C_Head` en reposo (`head.worldToLocal`) y medir
    durante el sostén la distancia del dedo a ese punto: varió 0,2 mm, la capa automática (respiración, mirada) no despega el dedo.
  - El respaldo en código (`GESTURES.shh`) se calibró midiendo `J_Bip_R_Index3` en el visor hasta que quedó en los labios
    (`rightUpperArm [-0.18, 0.62, 1.18]`, `rightLowerArm [0, 2.6, 0]`); el primer intento copiado de `pensativa` lo dejaba 18 cm adelante.
- **`padoru` en el visor (dic 2026)**, sin Blender: `createPadoruFx` en `vrm.js` esconde `vrm.scene` (`visible = false`) entre
  dos nubes de humo y muestra la imagen chibi `avatar3d/padoru.webp` como `THREE.Sprite` que rebota, con el título
  "♪ PADORU PADORU ♪" en un `CanvasTexture`. La nube copia el ritmo de `puf.py` de los videos (0–42 % crece y tapa, después
  se abre y se va) con 22 sprites de gradiente blanco, `depthTest: false` y `renderOrder` encima del chibi. Lo que hubo que
  corregir mirando capturas: centrada en el pecho dejaba ver desaparecer la cara; tiene que ir de la cabeza a la cintura
  (`center.y + 0.04`, ±0.34 m). El chibi a 0,62 m de alto se cortaba abajo en el encuadre de busto: 0,53 m.
  Con canción (`avatar3d/padoru.mp3`, en `.gitignore` por derechos): `new Audio()` que arranca al aparecer el chibi y se
  apaga con el segundo puf; dura 9,6 s para cubrir los ~8,9 s de padoru del video. En la pestaña de fondo los timers se
  frenan y el audio "no sonaba": medir `currentTime` con la pestaña al frente (`tabs_select`).
  Para capturar efectos que dependen del tiempo, sin cuadro congelable: `POST /api/gesture` y screenshots con `wait` en
  el mismo `browser_batch`.

### proyectarse (meme del rayo de los ojos, "Amor es tan corto el cariño", parodia de "California" de Los Vaguens)
- Referencia: de rodillas, pecho afuera, brazos abiertos ~40° hacia abajo con manos crispadas, cabeza atrás, rayo enorme de
  los ojos hacia arriba. NYRA lo hace parada y con su ropa; nada de visor ni traje (son de Marvel).
- Fases en `proyectarse.py`: carga (puños adelante, hombros arriba, cabeza abajo) → explota en f=14 → sostén con temblor
  alternado cada 6 cuadros → se desinfla. El salto de 130 mm/cuadro en f=14 es a propósito (explosión).
- La cabeza atrás tiene que ser marcada (`head_pitch_fwd=-0.52`, `pitch_fwd=-0.12`): con -0.34 casi no se notaba en la grilla.
- El rayo es `createBeamFx` en vrm.js: un abanico por ojo (3,5 cm en el iris → 2,6 m al final, tres planos cruzados con
  blending aditivo) en la dirección de la cara. Los dos se funden arriba en una V y abajo la base va de ojo a ojo
  (\____/), como pidió el usuario.
- **No usar los huesos de los ojos como origen**: en NYRA `J_Adj_*_FaceEye` quedan 2,5 cm hacia adentro y 6 cm atrás del
  iris, y el rayo "salía de entre los ojos". El centro del iris (`IRIS_LOCAL`, en el marco de `J_Bip_C_Head`) lo medí con
  un raycast desde la cámara a la malla `EyeIris`. Revisar SIEMPRE de cerca a la cara (cámara a ~1 m): en el plano de busto
  y de perfil el error no se notaba.
- Historial: v1 columna de ancho fijo (parecía salir de la frente) → v2 abanico desde el punto medio → v3 un abanico por iris. Color = verde lima de las puntas del pelo (el usuario lo pidió así, no rosa).
  Brillo de los ojos chico (0.06): más grande tapa toda la cara.
- **Arrodillarse (primer gesto con piernas)**: `pose_legs` en `proyectarse.py` gira muslo, canilla y pie alrededor del
  eje X del mundo (`rot_world_x`, en orden de jerarquía) y baja la cadera con `P[HIPS].matrix` + keyframe de `location`.
  Medidas de NYRA: muslo 35,3 cm, canilla 41,4 cm, cadera a 90,8 cm, tobillo a 10 cm; de rodillas la cabeza baja ~45 cm.
  - Al pasar de parada a rodillas el pie gira 180° (empeine al piso) y por el medio la punta se mete en el piso (-6 cm).
    Solución: las rodillas caen primero con los pies en el aire atrás (canilla a 115°) y después caen los pies; al
    levantarse, al revés. El script imprime `[PISO]` con cada cuadro que queda debajo del piso: tiene que dar "nada".
  - En vrm.js: `LEGS` (incluye `hips`) en los huesos del clip, el track `hips.position` se aplica con lerp, la cadera
    vuelve a `hipsHome` en cada cuadro (si el gesto se corta no queda abajo) y los pies están en `REST`.
  - La grilla de Blender es de busto: las piernas se revisan en el visor (perfil) o en la vista de arriba.
  - **Brazos al arrodillarse**: `pose_arm` sigue al pecho solo en parte (`follow`), así que con la cadera 45 cm más abajo
    las manos bajaban la mitad y "quedaban como parada". Hay que correr los objetivos de codo y muñeca con la traslación
    de la cadera (`T`) y pasar `delta = T @ (T⁻¹ @ delta) @ T⁻¹`, así `follow` reparte solo el giro del pecho.
  - **Pies en triángulo** (lo pidió el usuario): rodilla en el piso, canilla apenas subiendo atrás (`TUCK_A = 98`, tobillo
    a ~13 cm), pie inclinado y la punta del pie en el piso (`tuck_foot`). Los dedos se doblan como mucho 30°
    (`TOE_MAX`): aplanarlos del todo daba ~80° y con zapatilla se veía quebrado (lo marcó el usuario). Con el tobillo a 19 cm el pie no llega al piso. La búsqueda es un barrido de ángulos que,
    entre los que apoyan, elige el de menor giro (tobillo cerca de neutro).
  - **Tocar el cargador de clips rompe TODOS los gestos**: un error dentro del `.then` cae al `catch` y el gesto sigue con
    la pose de respaldo en código, sin romper nada visible salvo la postura. Pasó con `false?.createInterpolant()` (el `?.`
    solo frena con null/undefined): shh, six seven y el resto cambiaron de pose. Después de tocarlo, buscar
    "No cargó" en la consola y comparar la posición de las manos de un gesto viejo antes y después. Los dedos (`leftToes`/`rightToes`) van en
    `LEGS` y `REST` del visor.
- Plano de cámara: `camShot: p => band(...)` en el gesto mueve la cámara del visor (y de OBS): se aleja (2,4 → 7,4 m, cuerpo entero)
  y gira 90° hasta quedar de perfil, con el encuadre corrido hacia donde va el rayo; al terminar vuelve exacto al busto.
  El encuadre baja con la cabeza (`drop`) para que no se pierda al arrodillarse.
  Los ojos siguen mirando al encuadre de busto (`camHome`), no a la cámara que se mueve.
- Para la grilla de efectos en el visor: en la copia, `obs.html?manual` congela `performance.now` y `requestAnimationFrame`
  (`__step(ms)` avanza a mano) y `__cam` deja poner cámaras de frente, de perfil y desde abajo en el mismo instante. Las
  capturas quedan como archivos en `tool-results/` y se arman en una grilla junto a los cuadros de la referencia.
- La canción (`avatar3d/proyectarse.mp3`, tema entero, local y en `.gitignore`) no se recorta: `SONG_AMOR = 38.44` la
  hace arrancar para que el "Amor" caiga cuando sale el rayo. El segundo lo saqué transcribiendo con el Whisper del
  proyecto (`.whisper/venv/Scripts/python.exe`, modelo small en CPU, `word_timestamps=True`). La frase dura hasta
  "cariño" (42,5 s): por eso el gesto dura 5 s y el rayo aguanta hasta los 4,25 s.
- **`acomodar_auriculares` y `mirar_seria` (dic 2026)**, con Rosa Diaz / Sway's Universe (auriculares) y Tom Hiddleston / Dumisani Mbebe (mirada seria):
  - **Auriculares (`Accessories`, `N00_006_01_Headphones_01_ACC`)**: descansan al cuello ligados a `UpperChest`/`Neck` (`x ∈ [±0.030, ±0.103]`, `y ∈ [-0.079, +0.009]`, `z ∈ [1.294, 1.378]` en Blender). Orientar la palma hacia el cuello (`+Y` atrás-adentro) con polo de codo abajo-adelante (`pole = (±0.24, -0.44, -0.86)`) evita "alas de pollo" (`elb |x| ≤ 0.174 m`) y el pulgar apuntando hacia afuera (`tuck_thumb_to_cup` con `aim_bone`), logrando contacto de `0.02–1.3 mm` sin vértices adentro ni penetración con el cuello del buzo (`0` en 91 cuadros, verificado en instancia limpia de Blender y visor).
  - **Expresión seria y preocupada (`mirar_seria`)**: en `NYRA.vrm`, combinar `Fcl_BRW_Sorrow` (0.65) + `Fcl_BRW_Angry` (0.30) + `Fcl_EYE_Sorrow` (0.28) + `Fcl_EYE_Close` (0.08) y `Fcl_MTH_Down` (0.55) + `Fcl_MTH_Small` (0.28) en `SPLIT_EXPR.serious` (suprimiendo `blink`) produce una mirada seria y empática al frente sin parecer enojada ni triste. En `memoria.js`, poner `mirar_seria` después de `mirar_reojo` para que `"mirar de reojo con gesto serio"` siga resolviendo a `mirar_reojo`.
  - **Copia de prueba rápida**: si `public/tts/` tiene miles de audios cacheados, `cp -r public` en `copia_prueba.sh` tarda varios minutos; excluir `public/tts` y `public/music` en copias de prueba de 3D acelera la creación a segundos.
- **El cuerpo reacciona solo (Cero, dic 2026)**: `createBody` en `vrm.js` corre después de cada gesto y calcula contrapeso de la
  cadera, inercia, arrastre del torso, brazo libre como péndulo y piernas con los pies plantados. Al animar un gesto nuevo:
  - **No animar a mano la cadera, las rodillas ni el rebote**: salen de los pesos del cuerpo. Sí animar la intención del torso, los brazos y la cabeza.
  - Antes de esto la cadera giraba ~1° y las rodillas 0° en todos los gestos: por eso se veía rígida aunque el torso estuviera animado.
    Medir cadera y rodillas, no solo el miembro que se mueve.
  - Si el gesto se baila o salta, sumar su compás en `GROOVE` (metros de cadera y giros de más). El compás se mide en las manos del `.vrma`, no a ojo.
  - Si el gesto mueve las piernas por su cuenta (`LEGS` en `CLIPS`, o `walk`), los pies dejan de estar plantados solos.
  - Una mano a menos de 25 cm de la cara hace que la cabeza vaya con el pecho, así el contacto no se pierde. No hace falta marcar nada.
  - Hablando, las manos las lleva `talk-hands.js` (ver el punto siguiente).
  - Se activa por modelo con `body: true` en `FACES`; Clásica y Tinta siguen como antes.
  - Pruebas: `node --test tests/body.test.js` (pies, contrapeso, mano en la cara, cuadros perdidos).
- **Manos al hablar (Cero, dic 2026)**: `public/avatar3d/talk-hands.js` elige el gesto por lo que dice (`SAYS`, `ASKS`), lo pone en la sílaba
  acentuada y resuelve el brazo por cuenta, sin `.vrma`. Las poses (`POSES`) son: dónde va la mano, para dónde apuntan los dedos, para dónde mira
  la palma y la forma de los dedos (`SHAPES`). Lo que se aprendió:
  - **Gesto = preparación, golpe, sostén y golpecitos.** El golpe cae en la sílaba fuerte o apenas antes; entre gestos la mano espera en el aire y recién
    cuelga al terminar de hablar. Volver al descanso después de cada uno se ve nervioso. Uno cada ~2 s, como la gente que habla bien en público.
  - **La mano dice algo aunque esté quieta**: palma arriba ofrece o pregunta, palma abajo calma o niega. Con la palma horizontal de frente se ve de canto: inclinarla.
  - **Al soltar el brazo, primero cae el codo y después la mano**, y una mano llega después que la otra. Fundir directo con el brazo colgando abre los
    dos brazos para el costado como un pingüino. Al subir, lo mismo al revés.
  - **La mano que descansa también vive**: dedos curvos y un eco chico de cada golpe de la otra, apenas después. Quieta unos segundos y con los dedos estirados parece rota.
  - **Lo que está bien en una mano puede estar mal en la otra**: la derecha en el pecho metía el meñique bajo el cordón del buzo y la izquierda no. Medir las dos contra la tela.
  - El torso acompaña y corre las manos hasta 5 cm respecto de la pose: los bordes del cuadro de OBS se miden hablando, con muchas frases reales, no en la pose quieta.
  - Cambios de palabras o poses: revisar que no se crucen las manos entre sí ni tapen la cara, y volver a correr `node --test tests/body.test.js`.
  - Copia de prueba desde un worktree: `copia_prueba.sh crear` falla si faltan los archivos de memoria sin versionar; y `/api/live/avatar-model` necesita
    modelo **y** ropa, si no responde error y queda el modelo anterior en pantalla.
