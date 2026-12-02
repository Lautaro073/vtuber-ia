# Prompt para GPT: fondo de la Arena NYRA

Copiá todo lo que está debajo de la línea y pegáselo a ChatGPT (con generación de imágenes). Si sale algo que no cumple una regla, decíselo citando la regla ("no cumple la regla del piso plano") y pedí que lo rehaga.

---

Sos un artista de pixel art para videojuegos. Necesito el **fondo** de un minijuego que se ve en un directo de TikTok: unas criaturitas pixel art (vistas **de costado**, estilo 16 bits, contorno oscuro de 1 píxel, colores vivos) caminan de izquierda a derecha sobre un piso y pelean entre ellas. El fondo tiene que combinar con ellas y no competir.

## Lo más importante (si no se cumple, no sirve)

1. **Vista lateral pura, como un juego de plataformas o de pelea 2D** (tipo escenario de juego de lucha clásico). Nada de vista desde arriba, nada de 3/4, nada de piso en perspectiva que se aleja. El piso es una **franja horizontal plana** que se ve de frente.
2. **Resolución de arte: 960 × 540 píxeles**, entregada ampliada **×2 con vecino más cercano** a **1920 × 1080**, sin suavizar. Cada píxel del dibujo tiene que ser un bloque nítido de 2 × 2.
3. **El borde de arriba del piso (donde se paran las criaturas) es una línea recta horizontal a la altura y = 427 del arte de 960 × 540** (en la imagen final de 1920 × 1080: y = 854). De esa línea para abajo, hasta el borde inferior, es piso o tierra.
4. **Toda la franja del piso y la zona justo encima, desde y = 300 hasta y = 427 del arte, tiene que estar LIBRE** a lo ancho de toda la imagen: sin rocas, plantas, columnas, carteles ni nada delante o encima de donde caminan las criaturas. Las criaturas miden unos 50 píxeles de arte de alto.
5. **Nada en primer plano** que tape el piso (ni pasto alto, ni piedras, ni marco, ni bordes decorativos abajo).

## Estilo y color

- Pixel art 16 bits limpio, sin antialiasing, sin degradados suaves, sin texturas pintadas ni desenfoque.
- Mismo tamaño de píxel en toda la imagen: los detalles lejanos se simplifican, pero **no** se hacen con píxeles más chicos.
- **Colores apagados y poco saturados**, con contraste medio-bajo, para que las criaturas (de colores fuertes) se destaquen encima. El piso en particular tiene que ser liso y con poco detalle (un par de tonos y alguna grieta o baldosa suelta), sin patrones que distraigan.
- Luz desde arriba a la izquierda, igual que en las criaturas.
- Contornos oscuros de 1 píxel solo en los objetos del plano medio. El fondo lejano va sin contorno, más claro y más azulado (perspectiva atmosférica).

## Qué tiene que tener

- Tema: **una arena de combate de fantasía**, de noche o al atardecer (la anfitriona del directo es una vampira a la que le gusta la noche): cielo con luna y estrellas, o atardecer violeta.
- Plano lejano (arriba): cielo, montañas o castillo en silueta.
- Plano medio (entre y = 120 y y = 300 del arte): las gradas o muros de la arena, estandartes y antorchas, **sin espectadores dibujados**.
- Plano del piso (de y = 427 para abajo): el suelo de la arena, liso, plano y de frente.
- **La zona de arriba a la derecha** (más o menos x de 780 a 960 e y de 0 a 120 del arte) tiene que ser tranquila y oscura, porque ahí va un cuadro de puntajes. **La franja del centro** a la altura de y = 280–330 del arte también tiene que ser tranquila, porque ahí aparecen carteles con texto.

## Prohibido

- Texto, letras, números, logos, firmas o marcas de agua.
- Personajes, criaturas o espectadores.
- Viñeta oscura en los bordes, marco, efectos de luz exagerados, niebla que tape el piso.
- Parecerse a escenarios de franquicias conocidas.

## Entrega

- Un PNG de **1920 × 1080**, opaco (sin transparencia), nombrado `arena-bg.png`.
- Antes de dibujar, describí en 3 líneas la composición y la paleta (con los códigos HEX). Después generalo.
- Al final, confirmá punto por punto las 5 reglas de "Lo más importante".
