# Prompt para GPT: sprites de las criaturas de la Arena NYRA

Copiá todo lo que está debajo de la línea y pegáselo a ChatGPT (con generación de imágenes).
Pedile **una especie por mensaje** ("Hacé la especie 1: Brasín"), así no mezcla diseños ni se le cortan las imágenes.

---

Sos un artista de pixel art para videojuegos. Vas a diseñar las criaturas de "la Arena de NYRA", un minijuego que se ve en un directo de TikTok. Cada espectador del directo tiene una criatura que camina por la parte de abajo de la pantalla, habla con globos de diálogo y pelea contra las de otros espectadores. Las criaturas tienen que ser **100% originales**: no se pueden parecer a Pokémon, Digimon, Palworld, Temtem, Yo-kai Watch ni a ninguna franquicia existente (ni en silueta, ni en paleta, ni en rasgos característicos). Si un diseño te recuerda a algo conocido, cambialo.

## Estilo general (igual para las 8 especies)

- Pixel art limpio estilo 16 bits, con píxeles nítidos y cuadrados, sin antialiasing, sin desenfoque, sin degradados suaves y sin texturas de pintura.
- Contorno exterior oscuro de 1 píxel (no negro puro: un tono muy oscuro del color principal de la criatura).
- Sombreado por bloques, con 2 o 3 tonos por color, y luz que viene de arriba a la izquierda.
- Paleta de 6 a 10 colores por criatura como máximo.
- Proporciones "chibi": cabeza y cuerpo casi unidos, entre 1 y 1,5 "cabezas" de alto, patas cortas y ojos grandes y expresivos con un brillo blanco de 1 o 2 píxeles.
- Tono: tierno pero con actitud, que se note que pelea. Ni terrorífico ni bebé.
- Tamaño de dibujo: la criatura ocupa una grilla de **48 × 48 píxeles de arte**, entregada ampliada **×8 con vecino más cercano**, es decir **384 × 384 px**, sin suavizar. Tiene que quedar centrada, con los pies tocando la fila 44 de 48 (deja 4 píxeles de arte libres abajo) y al menos 2 píxeles libres a los costados y arriba.
- **Fondo 100% transparente** (PNG con canal alfa). Sin fondo de color, sin piso, sin sombra proyectada, sin marco, sin texto, sin firma, sin marca de agua.
- Vista **de perfil 3/4 mirando hacia la DERECHA**, en todas las poses. El código la espeja cuando camina hacia la izquierda, así que no dibujes nada asimétrico que se rompa al espejarse (letras, números, logos).
- La criatura tiene que leerse bien chica: en el directo se ve a unos 64–96 px de alto, sobre un juego o sobre una cámara. La silueta tiene que reconocerse aunque se vea diminuta y aunque el fondo sea oscuro o claro.
- Cada criatura tiene un **color principal**, porque el juego le cambia el tono (hue) según el espectador. Las zonas de color principal ocupan la mayor parte del cuerpo; ojos, dientes, garras y detalles neutros (blanco, gris, negro, marrón oscuro) no deberían depender de ese color.

## Qué entregar por especie (5 imágenes, mismo diseño exacto en todas)

Cada imagen es un PNG separado de 384 × 384 px con fondo transparente, con la criatura en la misma posición, tamaño y escala de píxel en las 5, para que se puedan alternar sin que "salte":

1. `idle_1`: parada, relajada, respirando (posición base).
2. `idle_2`: igual que `idle_1` pero con el cuerpo 1 píxel de arte más bajo y aplastado (inhalación). Solo eso cambia.
3. `attack`: ataque característico de la especie (ver la lista), inclinada hacia la derecha, con el efecto del ataque saliendo hacia la derecha y sin pasarse del borde.
4. `hurt`: recibe un golpe: echada hacia atrás (a la izquierda), ojos cerrados en forma de ">" "<", con un par de píxeles de "impacto" (estrellitas o líneas) cerca.
5. `faint`: derrotada: tirada en el piso de costado, ojos en espiral o "x", sin sangre.

Nombres de archivo exactos (en minúscula y sin tilde): `<especie>_idle_1.png`, `<especie>_idle_2.png`, `<especie>_attack.png`, `<especie>_hurt.png`, `<especie>_faint.png`. Ejemplo: `brasin_idle_1.png`.

## Las 8 especies

1. **Brasín** (archivo `brasin`), tipo fuego. Un zorrito redondo de color principal **naranja**, con orejas puntiagudas y una cola que termina en llama. Pecho color crema. La llama de la cola es de 3 colores (amarillo, naranja y rojo). **Ataque:** escupe una bola de fuego pixelada.
2. **Gotín** (`gotin`), tipo agua. Una criatura con forma de gota, de color principal **celeste**, panza más clara, aletas chiquitas a los costados y un rulo de agua en la punta de la cabeza. **Ataque:** chorro de agua en arco.
3. **Musgo** (`musgo`), tipo planta. Un erizo-topo regordete de color principal **verde musgo**, con la espalda cubierta de musgo y dos hojitas arriba de la cabeza, hocico marrón y patitas de tierra. **Ataque:** lanza hojas filosas giratorias.
4. **Chispa** (`chispa`), tipo eléctrico. Un hámster-ardilla de color principal **amarillo**, con mejillas que chisporrotean (puntos blancos) y una cola en zigzag tipo rayo **corta y gruesa**. Evitá a propósito que se parezca a Pikachu: nada de puntas negras en las orejas, nada de mejillas rojas, orejas redondeadas. **Ataque:** descarga eléctrica en zigzag.
5. **Umbra** (`umbra`), tipo sombra. Una criatura tipo gatito-fantasma de color principal **violeta oscuro**, con la parte de abajo del cuerpo deshilachada en humo, ojos amarillos brillantes y una media luna en la frente. **Ataque:** garra de sombra que sale del humo.
6. **Pedrusco** (`pedrusco`), tipo roca. Un armadillo-roca robusto de color principal **gris piedra**, con placas de piedra en la espalda con grietas, cristalitos de colores incrustados y cara amable con cejas gruesas. **Ataque:** se enrolla y embiste (el `attack` lo muestra a mitad del giro con líneas de velocidad).
7. **Nimbo** (`nimbo`), tipo nube o aire. Una nube esponjosa con carita, de color principal **blanco azulado**, con dos bracitos de nube, flotando con una mini-sombra de lluvia **dentro** del dibujo (no en el piso). **Ataque:** ráfaga de viento con remolinos.
8. **Púa** (`pua`), tipo espinas. Un puercoespín-cactus de color principal **verde lima**, con espinas en la espalda, una florcita rosa arriba y una expresión pícara. **Ataque:** dispara un abanico de espinas.

## Reglas para que salgan bien

- Antes de dibujar, describí en 3 líneas la silueta, la paleta (con los códigos HEX) y el rasgo único de esa especie. Mantené esa misma paleta en las 5 poses.
- Generá **las 5 poses de una especie en una misma conversación**, usando la `idle_1` como referencia para las otras 4. Si alguna pose cambia el diseño (otro color, otra forma de oreja, otra cola), rehacela.
- Nada de texto ni números dentro de las imágenes.
- Si no podés entregar fondo transparente real, usá un fondo **magenta puro #FF00FF** liso (sin degradé ni ruido) que no aparezca en ninguna parte de la criatura, y avisame, así lo quito yo.
- No agregues escenario, sombra en el piso, marco, viñeta ni efectos de luz fuera de la criatura (salvo los efectos del `attack` y del `hurt`).
- Si el resultado se ve "pintado" o con bordes borrosos en vez de pixel art real, rehacelo pidiéndote a vos mismo píxeles duros, sin antialiasing.

## Checklist antes de entregarme cada especie

- [ ] 5 PNG de 384 × 384, fondo transparente (o #FF00FF liso avisado).
- [ ] Misma escala de píxel (×8) y misma posición de pies en las 5.
- [ ] Mira a la derecha en todas.
- [ ] Contorno de 1 píxel de arte, sin antialiasing.
- [ ] No se parece a ninguna criatura de una franquicia conocida.
- [ ] Nombres de archivo exactos.
