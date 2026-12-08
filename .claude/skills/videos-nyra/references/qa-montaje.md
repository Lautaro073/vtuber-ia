# Montaje, grabación local y control audiovisual

Referencia selectiva de `videos-nyra`. Las reglas de `../SKILL.md` prevalecen; leer solo cuando corresponda.

## 11. Montaje y modalidades especiales

Bajar las tomas aprobadas a `videos-nyra/<serie>/`. Inspeccionar la versión existente de `scripts/montar-video-nyra.mjs` antes de usarla, sin modificarla. Plan habitual (rutas conforme al contrato real del script):

```json
{
  "salida": "videos-nyra/zombie-p1.mp4",
  "ambiente": 0,
  "tomas": [
    {"video": "zombie/toma1.mp4", "texto": "Mi plan era quedarme en el Umbral."},
    {"video": "zombie/toma2.mp4", "texto": "Hasta que se acabó el té."}
  ]
}
```

```bash
node scripts/montar-video-nyra.mjs videos-nyra/zombie-p1.plan.json
```

- Voz habitual Edge TTS `es-AR-ElenaNeural` (msedge-tts), con `TTSEngine.clean()` (NYRA→Nira) y `applyPhonetics()` de `piper-phonetics.js`. No migrar voz por iniciativa propia. Verificar pronunciación y duración real; no dejar narración truncada. El pipeline coloca voz ~0,4 s después de iniciar toma, escala/recorta a 1080×1920 y quema subtítulos con NYRA y handle `@nyravtia` arriba a la derecha. Confirmar versión real antes de asumir soporte de campos.
- Objetivo habitual de voz: -14 LUFS y pico ≤-1,5 dBTP, medir salida (la corrección de ganancia histórica buscaba ese objetivo). No normalizar silencio ni interpretar -70 LUFS de un video sin voz como error. Controlar que el ajuste de ganancia no eleve el pico por encima del límite.
- Recortar aire muerto, entradas largas y movimientos no deseados según ritmo y continuidad. Usar `ffmpeg -i out.mp4 -af silencedetect=n=-45dB:d=1.5 -f null -` como pista, no como regla que elimine silencios dramáticos. En narrativa con voz, pausas involuntarias de más de ~2 s requieren revisión. Una frase que solo excede por silencio final de MP3 no equivale a habla cortada.
- Cuando el remate necesite más tiempo, usar un freeze intencional (`tpad=stop_mode=clone`) o repartir narración en segmentos de una misma toma sin alterar la historia. Corte a negro opcional, solo si funciona dramáticamente; evitar negro prolongado antes del cierre. Para generar negro local sin costo:

```bash
ffmpeg -f lavfi -i color=black:s=1080x1920:d=1 -f lavfi -i anullsrc=r=48000:cl=stereo -shortest -c:v libx264 -c:a aac negro.mp4
```

- Títulos, subtítulos y textos con `drawtext textfile=` cuando corresponda; comprobar centrado, contraste, acentos, visibilidad sobre el pelo y UI real de TikTok. No incrustar textos con errores del generador. Hacer subtítulos en unidades de lectura breves si el pipeline lo permite; no cambiar el script para conseguirlo sin permiso.
- Videos sin voz: plan sin `texto` si el script lo soporta; salida silenciosa para sonido añadido por el usuario en TikTok. No descargar música ni añadir sonidos no autorizados; si se planea sincronizar con un audio de tendencia, confirmar duración y beats del audio realmente disponible.

### Grabación local del avatar 3D (sin Flow)

Usar esta modalidad para memes o gestos que ya existan y tengan sentido; no sustituir una escena cinematográfica por el VRM para ahorrar sin decisión del usuario. Mantener `herramientas/grabar.py` y `herramientas/puf.py` originales.

- Verificar copia aislada (`animar-nyra/herramientas/copia_prueba.sh crear` + `arrancar`, puerto 3010) y presencia de `__n3d`, `__setFace`, opcionalmente `__say` en el visor de la copia. Nunca añadirlos al directo por esta skill. Verificar modelo/gestos disponibles; viejo VRM solo si está expresamente solicitado, no alterar el oficial.
- `grabar.py` recibe cinco argumentos: `vrm mp3 text gesture out`. Usa Playwright Chrome headless, GPU, viewport y grabación 1080×1920, `device_scale_factor=1`, y un fondo lofi. Puede usar el Python de gflow en `%APPDATA%\uv\tools\gflow-cli\Scripts\python.exe` si está instalado. El resultado JSON indica video, `t_say`, `raf_fps` y `gestos: null`. `raf_fps` mide callbacks del visor, no fps real del archivo: comprobar con ffprobe. Requiere MP3 legible, directorio y visor funcional.
- La boca usa envolvente RMS cada 50 ms y visemas aproximados desde texto, no sincronización fonética exacta. Inspeccionar el resultado real. El script adjunto pasa el argumento `gesture` directamente a `__n3d().gesture()`; **no implementa por sí mismo una secuencia separada por comas**. Verificar si el visor de la copia lo admite; si no, no prometer esa secuencia ni modificar el script sin pedido. `-` significa sin gesto.
- Alineación histórica: recortar desde `t_say - 0,55` para colocar voz a 0,4 s. Medir cada grabación; no asumir desfase constante. Usar `?vrm=NYRA` cuando sea el modelo actual confirmado en copia.
- `puf.py` genera 18 cuadros PNG RGBA 1080×1920 (0,6 s a 30 fps) con nube determinista. Crear directorio de salida antes de ejecutar. No genera audio ni GIF/MP4 por sí mismo. Mezclar cuadros y efectos con FFmpeg; la antigua compensación +9 dB solo aplica cuando el montaje atenúa ambiente al 35%; con ambiente 0 mezclar efecto aparte y medir pico.

## 12. Control audiovisual sobre material real (QA)

No aprobar por haber leído el prompt o por una única captura. Si no se puede visualizar o escuchar, entregar estado parcial y pedir evidencia específica. El usuario tiene la última palabra, pero eso no elimina la obligación de detectar fallas antes de mostrárselo.

- **Imágenes base:** inspección individual y comparación con referencia oficial, todas las poses clave, encuadre y estado de continuidad. Descartar imágenes con texto accidental, accesorios mal colocados, anatomía defectuosa, utilería duplicada o fondo incompatible. Elegir por calidad narrativa y visual, no por ser la primera.
- **Cada clip:** ver a velocidad normal y revisar fotogramas de inicio, 25%, 50%, 75%, último cuadro útil y momentos críticos (manos, giro, contacto, revelación). Cuando solo haya acceso a fotogramas, declarar que movimiento/audio no fueron verificados. Buscar metamorfosis, caras que cambian, ojos verdes, lunar invertido, flicker, texturas, manos extra, ropa rota, objetos que aparecen/desaparecen, trayectorias imposibles, teletransporte, zoom/cortes no pedidos y habla no solicitada.
- **Uniones:** comparar último cuadro usado e inicio real del clip siguiente; observar al menos ~0,5 s a cada lado del corte. Revisar continuidad de espacio, mirada, objeto, vestuario, acción, emoción y sonido. Auditar también cliffhanger→inicio de próxima parte. Si hay salto intencional, el espectador debe entenderlo.
- **Montaje:** ver de principio a fin sin detener; luego sin sonido (hook/lectura visual) y solo audio (narración/ritmo), y revisar subtítulos y safe zones a tamaño móvil. Comprobar que los primeros segundos no sean aburridos, cada beat cambie algo y el cierre cumpla su promesa. No ocultar un defecto con texto, música o zoom si sigue siendo visible o rompe historia.
- **Comprobaciones locales** (ajustar rutas y tiempos):

```bash
ffprobe -v error -show_streams -show_format -of json out.mp4
ffmpeg -ss 0.5 -i out.mp4 -frames:v 1 inicio.png
ffmpeg -i out.mp4 -vf "fps=2,scale=270:-1,tile=5x4" -an grilla-%03d.jpg
ffmpeg -i out.mp4 -af ebur128=peak=true -f null -
ffmpeg -i out.mp4 -af silencedetect=n=-45dB:d=1.5 -f null -
ffmpeg -v error -i out.mp4 -f null -
```

- Medir duración, resolución, fps, audio, clipping, silencios, presencia de los subtítulos y decodificación. Los comandos no prueban continuidad semántica, calidad artística ni lip-sync: inspección visual/sonora obligatoria. Guardar capturas con versión y timestamps reales; nunca usar una grilla antigua para aprobar una revisión nueva.
- Clasificar problemas: bloqueante (identidad, continuidad, historia, voz truncada, fallo de render), importante (ritmo/claridad), menor (cosmético), preferencia (usuario decide). Corregir todos los bloqueantes; importantes con arreglo o aceptación explícita. Registrar qué se arregló, qué se conservó, por qué y qué quedó sin verificar. Si requiere regenerar, pedir autorización nueva antes de gastar.

## 13. Entrega, descripción y aprendizaje

Entregar MP4 y TXT según el núcleo, con plan/registro interno de producción y QA proporcional al pedido. El TXT contiene **solo** el copy publicable (no notas). Voz NYRA rioplatense, hook/remate/pregunta que suman al video en lugar de transcribirlo; entre 9–12 hashtags, incluidos `#vtuber #vtuberia #ia #nyra #fyp #parati` por preferencia histórica del usuario. Seleccionar el resto según contenido y tendencias verificadas, sin inventar viralidad. Si TikTok impone un límite menor, avisar y proponer adaptación, no asumir capacidad de publicación.

Informe al usuario: archivos y duración, guion/hook/cliffhanger elegidos y motivo, modelos reales/resolución nativa y final, costo aprobado/real, tomas conservadas o corregidas, resultado QA y limitaciones. Diferenciar aprobación interna y del usuario. Nunca declarar publicado si solo está listo. Registrar estado final y pregunta pendiente para la siguiente parte.

Aprendizajes: agregar reglas reutilizables verificadas, no diarios de sesión. Si una lección corrige una regla anterior, editar la regla y conservar el antecedente como histórico. Si solo es un caso particular, registrar en producción de esa serie; si es gusto del usuario, etiquetarlo. Nunca añadir secretos, material ajeno ni supuestas pruebas no realizadas.

Método de referencia: Generated Media QA y Visual Skills. Los comandos no sustituyen inspección humana/visual.
