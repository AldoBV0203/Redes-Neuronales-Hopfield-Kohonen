# Redes neuronales · Unidad 4
Dos programas independientes implementan la memoria asociativa de Hopfield y un mapa de Kohonen. Las funciones de entrenamiento están escritas con NumPy. Matplotlib guarda las figuras sin requerir una ventana gráfica. No se necesitan GPU, descargas de datos ni credenciales.

## Inicio en Windows
1. Descomprime el ZIP completo. Abre la carpeta que contiene este README en VS Code y abre una terminal de PowerShell.
2. Comprueba que tienes Python con `py --version`. La ejecución de referencia utilizó Python 3.12.16, NumPy 2.3.5 y Matplotlib 3.10.8. Para reproducir con esas versiones usa Python 3.12 y ejecuta `py -3.12 -m pip install numpy==2.3.5 matplotlib==3.10.8`. Para otras versiones recientes de Python, instala las dependencias con `py -m pip install -r requirements.txt`.
3. Ejecuta en la misma terminal (si elegiste una versión concreta, sustituye `py` por `py -3.12` en todos los comandos). Si usas el comando `python` en tu instalación, puedes sustituir `py` por `python`.

```powershell
py hopfield.py --letra A --ruido 10 --semilla 17 --pruebas
py hopfield.py --letra B --ruido 10 --semilla 17
py kohonen.py
```

## Hopfield
Los patrones A y B tienen 7 × 7 píxeles. En consola, # indica un píxel encendido y el punto uno apagado. Se imprime el estado inicial y cada barrido, incluido el último que verifica estabilidad. Se usa un orden fijo, de izquierda a derecha y de arriba abajo. El nombre de la letra sirve para generar ruido y no se entrega a la función de recuperación.

Para probar tu propio patrón, modifica una copia de entrada_A.txt y ejecuta `py hopfield.py --entrada entrada_A.txt`. Escribe siete líneas de siete bits sin espacios. El modo manual toma el archivo como entrada, sin agregarle ruido. En el ejemplo se corrige el píxel faltante y se recupera A. Una entrada muy alejada puede converger a otro estado.

Con --pruebas se generan 100 ensayos por cada letra y nivel, con 0, 5, 10, 15, 20 y 24 bits invertidos. La semilla de esta batería es 2026, independiente de la semilla de la demostración. El generador reutiliza una secuencia reproducible. Las posiciones de cada máscara se eligen sin reemplazo. La tasa de recuperación cuenta coincidencias exactas con el patrón de origen.

## Kohonen
datos() genera 200 muestras con semilla 73. entrenar() usa la semilla 19 para inicializar cuatro pesos y mezclar las muestras en cada época. El entrenamiento usa solo las dos coordenadas. El grupo de origen se reserva para el recuento posterior. Los nodos se numeran por posición en la rejilla. El error de cuantización es la distancia media de cada punto al prototipo más próximo. Los ejes de las gráficas representan unidades simuladas.

## Resultados
- resultados/hopfield_A.png y hopfield_B.png muestran todas las iteraciones de las dos demostraciones. El modo manual genera hopfield_manual.png.
- resultados/demo_A.txt y demo_B.txt contienen las trazas de consola que se usaron para el informe. Para actualizarlas, añade `> resultados/demo_A.txt` o el nombre correspondiente al final del comando.
- resultados/ruido.csv contiene los aciertos, las confusiones con la otra letra y los demás estados estables por nivel de ruido.
- resultados/som_mapa.png superpone datos, prototipos y vecinos. Los rombos indican prototipos, los colores indican la neurona ganadora y cada línea une dos nodos contiguos de la rejilla.
- resultados/som_error.png y som_error.csv registran el error al inicio y tras cada época. som_centros.csv reúne los pesos finales y los conteos por origen para cada neurona.

En la ejecución de referencia, ambos ejemplos recuperan la letra de origen. En el SOM, el error pasa de 2.2706 a 0.5715 y cada nodo representa 50 puntos. Si cambias las semillas o los parámetros, interpreta las nuevas salidas antes de compararlas con el informe.
