# Ritmo en rectas con PPO

En los 50 pares de vueltas completadas por ambos pilotos sin incidentes, Recta tardó **45,20 s** y Uniforme **47,49 s** de media. El ahorro de **2,29 s** se acompañó de menos vueltas completadas. El padre común fue el único piloto que completó sus 25 circuitos sin salidas ni bloqueos.

| Prueba nominal | Intentos | Vueltas completas | Completas sin salidas ni bloqueos | Episodios con salida | Episodios con bloqueo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Padre común | 25 | 25 | 25 | 0 | 0 |
| Uniforme | 75 | 72 | 60 | 4 | 13 |
| Recta | 75 | 65 | 57 | 12 | 13 |

| Semilla de continuación | Pares sin incidentes | Uniforme (s) | Recta (s) | Ahorro con Recta (s) |
| --- | ---: | ---: | ---: | ---: |
| 42 | 22/25 | 49,66 | 45,69 | +3,98 |
| 43 | 11/25 | 43,96 | 41,31 | +2,65 |
| 44 | 17/25 | 46,95 | 47,08 | −0,13 |
| Media sobre pares válidos | 50/75 | 47,49 | 45,20 | +2,29 |

Los 25 pares excluidos del cálculo de tiempo siguen en el recuento de intentos. El intervalo descriptivo del 95 % para el ahorro es de 2,05 a 2,55 s al remuestrear circuitos con las políticas fijas. La semilla 43 explica los diez abandonos de Recta, seis por salida sostenida y cuatro por agotar el tiempo. Frente al padre, Recta ahorró 0,98 s en 57 pares válidos y Uniforme tardó 0,96 s más en 60. Esos dos contrastes usan subconjuntos distintos.

Con 15 % menos agarre, las vueltas completas sin incidentes pasaron de 5/5 a 3/5 para el padre y Uniforme, y de 5/5 a 1/5 para Recta (semilla 42 de continuación). Es una medida de sensibilidad dentro del simulador. La fidelidad respecto de un vehículo físico requiere datos de referencia.

Los [190 episodios individuales](episodios.csv) incluyen 175 nominales y 15 de sensibilidad. Para recalcular ambas tablas, los intervalos y los resultados separados de las cinco pistas originales y las veinte adicionales:

```bash
uv run --locked python experimentos/ritmo_ppo/analisis.py experimentos/ritmo_ppo/episodios.csv
```

## Protocolo previo a la prueba

¿Permitir más velocidad durante la práctica en rectas acorta la vuelta sin aumentar las salidas ni los bloqueos? Se comparan dos continuaciones de un mismo PPO de mandos directos. La única diferencia entre tratamientos es el coste de velocidad en la recompensa de entrenamiento. El piloto toma las decisiones de giro y pedal en ambos casos.

- **Uniforme.** El coste empieza por encima de 17 m/s en todo el circuito.
- **Recta.** El umbral sube a 24 m/s cuando el giro acumulado en los próximos 50 m es como máximo de 12°. Entre 12° y 30° baja linealmente hasta 17 m/s. El coche puede superar el umbral en ambos tratamientos.
- **Base.** El checkpoint anterior a las continuaciones permite distinguir el efecto de seguir entrenando del efecto de cambiar la recompensa.

Se fija un presupuesto de 98.304 transiciones por continuación. Se comparan los modelos finales después de la última actualización, con semillas 42, 43 y 44 emparejadas entre tratamientos. Las tres comparten el mismo padre. Los 60 circuitos de entrenamiento (0–59), el currículo, el optimizador nuevo y el resto de los parámetros proceden del preset `formula-road-learning-fast-cuda.toml`. El estudio usa CPU y ocho entornos secuenciales. Los controles en las pistas 100, 104, 116, 118 y 128 permiten observar el aprendizaje. No intervienen en la elección del paso ni de la semilla.

Las corridas usaron Gymnasium 1.2.3, Box2D 2.3.10, Stable-Baselines3 2.7.1, PyTorch 2.14.1 y NumPy 2.5.5. [corridas.csv](corridas.csv) identifica los seis modelos finales antes de abrir la prueba. [validacion.csv](validacion.csv) conserva los cinco episodios de control en los pasos 0, 49.152 y 98.304. El callback de SB3 toma esas medidas antes de la actualización correspondiente al último lote recolectado.

**Prueba nominal.** Se evalúan la base y las seis continuaciones de forma determinista en los cinco circuitos reservados (200–204) y en veinte adicionales fijados aquí (300–319). Una vuelta por modelo y circuito, siempre desde la meta. Se cuentan finalizaciones y vueltas sin incidentes. Un incidente es al menos un paso con menos de dos ruedas en asfalto o con alguna rueda bloqueada. Se compara el tiempo solo cuando ambos modelos de la misma semilla completan la misma pista sin incidentes. La ganancia es tiempo uniforme menos tiempo recta. Se informan los pares que entran y salen del cálculo, el resultado por semilla y la media sobre los pares válidos. Las réplicas sobre una pista comparten geometría.

**Sensibilidad.** Antes de consultar la prueba se fija, para la base y las dos continuaciones de semilla 42, una segunda evaluación en 200–204. Se multiplica solamente el coeficiente de agarre por 0,85. Se conservan los mandos de la política, los estados iniciales y las condiciones de terminación. Es un ensayo del modelo físico. Para la demostración en clase se fija la variante recta de semilla 42 en la pista de validación 100.

## Origen de los pesos

Las tres etapas del padre recorren las ramas de PPO directo `road-v5` con recompensas de avance y sectores definidos por la geometría del asfalto. Se comprobó el SHA-256 de cada archivo contra el registrado como entrada de la etapa siguiente. La primera corrida partió de pesos aleatorios. Los metadatos de las tres etapas registran PPO ordinario, sin demostraciones ni repaso de acciones. El piloto de la segunda entrega, que sí utilizó repaso supervisado, queda fuera de este experimento.

| Etapa, semilla 42 | Interacciones hasta el checkpoint | SHA-256 del ZIP de origen |
| --- | ---: | --- |
| Ritmo inicial | 393.216 | `92bb634de134890bffe2485f68399f40b8ac9aaca189ea1ad721735f2c0518ed` |
| Ajuste | 98.304 | `2f68cdcd3105c91e8fd72bcfc0bb28167af09999fa2ad9c2e1b16cfb3dab5909` |
| Ritmo de 17 m/s | 245.760 | `86c036e24d560dc5f4d0c98d37066629a218aef5ae84627a6fd45649b1388cc8` |

`base.npz` contiene los tensores del actor, del crítico y de exploración del último checkpoint. El comando de preparación los carga por nombre, sin pickle, y crea un modelo SB3 local. Cada continuación inicializa un optimizador nuevo y restablece la exploración configurada. No hace falta disponer de las corridas históricas.

## Reproducción

Desde la raíz del repositorio, con Python 3.12 y un directorio de resultados nuevo:

```bash
uv sync --locked
estudio=experimentos/ritmo_ppo/estudio.py
salida=runs/estudio-ritmo
uv run --locked python "$estudio" --directorio "$salida" preparar
for semilla in 42 43 44; do
  for variante in uniforme recta; do
    uv run --locked python "$estudio" --directorio "$salida" entrenar "$variante" "$semilla" || exit 1
  done
done
uv run --locked python "$estudio" --directorio "$salida" evaluar base 42
for semilla in 42 43 44; do
  for variante in uniforme recta; do
    uv run --locked python "$estudio" --directorio "$salida" evaluar "$variante" "$semilla" || exit 1
  done
done
```

El evaluador comprueba el contrato del modelo con la física nominal antes de ejecutar la perturbación de agarre. Cada política produce sus filas por circuito en `evaluacion/<modelo>/episodios.csv`. El archivo `modelo.json` identifica los bytes del ZIP local evaluado. La serialización del ZIP incluye metadatos que pueden cambiar entre ejecuciones.

Para recalcular los recuentos y la media pareada desde una corrida se usa `uv run --locked python experimentos/ritmo_ppo/analisis.py "$salida"`. El intervalo descriptivo del 95 % remuestrea 10.000 veces las pistas con reemplazo (semilla 252), conservando juntas todas las comparaciones de una pista. Describe la variación entre circuitos para estas políticas. Las tres continuaciones comparten su inicialización.

Como comparación secundaria se calcula, para cada tratamiento, tiempo del padre menos tiempo del hijo en sus vueltas nominales comparables. La vuelta del padre es la misma para las tres semillas de continuación de cada pista.

## Reproducir la vuelta de demostración

`recta-42.npz` contiene los pesos finales de la primera semilla fijada en el protocolo. Con ffmpeg instalado, este comando reconstruye la red en CPU y genera el vídeo, la captura de los 6 s y las estadísticas de la vuelta en un nuevo subdirectorio `demostracion/`:

```bash
uv run --locked python experimentos/ritmo_ppo/estudio.py --directorio runs/demo-clase reproducir
```

![El PPO Recta en la pista de validación 100 a los seis segundos, visto desde la cámara de persecución](vuelta-100.png)

En esta vuelta de demostración el piloto tardó 42,28 s y completó el recorrido sin salidas ni bloqueos. La pista 100 pertenece a validación y su tiempo queda fuera del contraste principal.
