# Mejora individual: el modelo B con tres semillas

Jorge Martin Mousist. Trabajo Final de Inteligencia Artificial, diciembre de 2026.
Fork [MartinMousist/iaproyecto](https://github.com/MartinMousist/iaproyecto), rama `mejora/semillas-b`,
que parte del tag `base-final` del repositorio del grupo
([Marcouzis11/iaproyecto](https://github.com/Marcouzis11/iaproyecto)).

Este documento se escribe **antes de entrenar**. Fija la pregunta, el diseño, cómo se elige
cada cosa y qué se va a informar, para que ningún criterio quede definido después de ver los
resultados. Los números se agregan en commits posteriores, sin modificar las reglas de acá.

## La pregunta

¿Cuánto cambia el resultado del modelo B si lo vuelvo a entrenar con los mismos datos,
cambiando únicamente la semilla del entrenamiento?

## Por qué

La devolución del MVP dice:

> Los intervalos miden el conjunto evaluado, no la variación entre entrenamientos.
> Repetir el modelo B con al menos 3 semillas lo resolvería.

El proyecto informa intervalos de confianza por bootstrap de pacientes. Ese intervalo
mantiene el modelo fijo y cambia los pacientes evaluados: responde "cuánto cambiaría el F1
si evaluara a otra gente". No responde "cuánto cambiaría si volviera a entrenar", porque el
MVP entrenó cada modelo una sola vez.

Esto no es un detalle formal. En validación, el modelo B superó al modelo A por 0,005 de F1
(0,800 contra 0,795), y esa diferencia decidió cuál fue el modelo final del trabajo. Si al
reentrenar B la variación entre semillas resulta mayor que 0,005, entonces esa elección no
se distingue del azar.

## Qué cambia la semilla y qué no

En `src/rx_torax/training/train.py` la semilla de la configuración alimenta tres fuentes de
azar, y solo esas tres:

| Fuente | Línea | Efecto |
|---|---|---|
| Inicialización de la capa de salida | `torch.manual_seed(seed)` | `model.classifier = nn.Linear(1024, 1)` se crea con otros valores iniciales |
| Orden de los lotes en cada época | `rng = np.random.default_rng(seed)` | `rng.permutation(indices)` baraja los 30.810 ejemplos distinto |
| Aumento de datos | `torch.Generator().manual_seed(seed)` | Otra rotación, escala y desplazamiento por imagen y por época |

**La partición de los datos no depende de esta semilla.** Qué pacientes van a train,
validación y test lo fijó `configs/nih_modelo_b.json` con `"seed": 42`, y ese archivo no se
toca. Las tres corridas ven exactamente las mismas radiografías, de los mismos pacientes, en
los mismos tres conjuntos.

## Diseño

Tres entrenamientos con las semillas **42, 1 y 2**, con la receta de B sin ningún otro cambio:
DenseNet121 con pesos de ImageNet, 224x224, AdamW con tasa 1e-4, hasta 15 épocas con paciencia
4, lotes de 32, aumento de datos y cada positiva repetida 3 veces por época.

Las configuraciones (`configs/modelo_b_semilla42.json`, `modelo_b_semilla1.json` y
`modelo_b_semilla2.json`) difieren de `configs/modelo_b.json` únicamente en `seed` y en `output`.

**Las tres se entrenan en la misma placa**, una Mac M5 con MPS. El modelo B publicado se
entrenó en una Mac M4, también con MPS; si las semillas 1 y 2 se entrenaran en otra máquina y
se compararan contra ese B, el cambio de semilla quedaría confundido con el cambio de hardware.
Por eso la semilla 42 se vuelve a entrenar acá, y las tres comparten placa, versiones y datos.

La diferencia entre esa semilla 42 reentrenada y el B publicado se informa aparte, como una
medición del efecto del hardware, no de la semilla.

## Datos

Se usa la carpeta preparada `data/processed/nih_effusion_pa_modelo_b_v1`, la misma que produjo
el modelo B. Antes de entrenar se verifica:

```bash
rx-verificar-datos data/processed/nih_effusion_pa_modelo_b_v1
```

Tiene que decir "14 archivos idénticos", comparando cada archivo contra el SHA-256 de
`configs/nih_effusion_pa_modelo_b_v1.sha256`. Sin esa verificación, una diferencia en los datos
se confundiría con el efecto de la semilla.

## Protocolo

Fijado antes de entrenar:

1. Cada corrida elige **su propia época** por AUC de validación (early stopping, paciencia 4).
2. Cada corrida elige **su propio umbral** por máximo F1 en validación.
3. El test se evalúa **una sola vez por modelo**, con el umbral ya fijado. `rx-evaluar` se
   niega a repetir una evaluación, así que la regla está hecha cumplir por el código.
4. Nada se elige mirando el test.
5. Cada experimento va a una carpeta nueva de `models/`; `rx-entrenar` se niega a pisar una
   existente.
6. Se versionan configuración, `report.json`, `historial.csv` y las predicciones por imagen de
   validación y test, para que las métricas se puedan recalcular sin NIH ni GPU.

## Qué se va a informar

Las tres corridas, sin descartar ninguna, en validación y en test:

| Corrida | Mejor época | Umbral | F1 val | AUC val | F1 test | AUC test | Recall test | Especificidad test |
|---|---|---|---|---|---|---|---|---|
| Semilla 42 | | | | | | | | |
| Semilla 1 | | | | | | | | |
| Semilla 2 | | | | | | | | |
| Media | | | | | | | | |
| Desvío | | | | | | | | |

Y la lectura, con el criterio fijado de antemano:

- Si el desvío del F1 de validación entre semillas es **mayor que 0,005**, la ventaja de B
  sobre A no se distingue de la variación entre entrenamientos, y así se informa.
- Si es **menor**, la elección de B se sostiene.

El desvío entre semillas se compara además con el ancho del intervalo bootstrap del F1 de test
de B (0,035), para mostrar que son dos incertidumbres distintas y de qué tamaño es cada una.

## Ensamble de las tres semillas

Como experimento adicional, el puntaje de cada imagen se promedia entre las tres corridas. El
umbral del ensamble se elige en validación y el test se evalúa una sola vez. No se ajustan
pesos: es un promedio simple. Trabaja sobre las predicciones ya guardadas, así que no requiere
GPU.

Se informa aunque no mejore.

## Lo que hay que declarar

- Tres semillas son pocas para estimar un desvío con precisión. El desvío informado es a su vez
  incierto, y se presenta como una magnitud aproximada, no como un valor exacto.
- Las corridas usan GPU. Con la misma semilla, operaciones no deterministas de la placa hacen
  que dos corridas no den pesos idénticos bit a bit, aunque sí prácticamente iguales. Eso
  agrega una variación chica que no es atribuible a la semilla.
- El experimento mide la variación del entrenamiento, no corrige el resultado del modelo. No se
  espera que ninguna semilla llegue a F1 0,80.
