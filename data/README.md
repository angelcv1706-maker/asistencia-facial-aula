# Datos: cómo obtenerlos (NO se suben al repositorio)

Esta carpeta está en `.gitignore`. Contiene datos biométricos (dato sensible según la Ley N.° 29733).

## Estructura esperada

```
data/
├── raw/
│   ├── metadata.csv              # una fila por recorte (generado por los scripts de captura)
│   ├── E01/E01_S01/f000.jpg ...  # recortes 160x160 de rostro por estudiante y sesión
│   └── DESCONOCIDO/U0001/...     # rostros externos (LFW o voluntarios)
├── splits/particion.csv          # generado por src.datos.particion (semilla 42)
└── privado/roster.csv            # id,nombre — SOLO local, para mostrar nombres en la UI
```

## 1. Estudiantes con FOTOS (flujo del plan A)

Una carpeta por persona, con el nombre de la persona (ese nombre solo se escribe en el roster privado):
```
fotos/Juan Perez/IMG_001.jpg ...
fotos/Maria Lopez/IMG_014.jpg ...
python -m captura.importar_fotos --origen fotos
```
El script detecta el rostro (frontal o de perfil), guarda solo el recorte, asigna E01, E02… y
anota la pose. Cada foto cuenta como una unidad de partición.

**Cuántas fotos:** con 5 por persona, 1 queda sellada para prueba y 4 forman el registro (la validación es
leave-one-out sobre esas 4). Más fotos dan métricas menos ruidosas; si se puede, 15 por persona (1 minuto):

| Fotos | Pose | Condición |
|---|---|---|
| 1–5 | frontal, 3/4 izquierda, 3/4 derecha, perfil izquierdo, perfil derecho | luz normal |
| 6–10 | las mismas 5 poses | luz baja (luces apagadas, solo ventana) |
| 11–15 | las mismas 5 poses | con lentes (si usa), otra ropa u otro fondo, o a ~3 m |

Para registrar condiciones distintas de la luz normal, cree `fotos/condiciones.csv`:
```
archivo,iluminacion,lentes,pose
Juan Perez/IMG_006.jpg,baja,no,
Juan Perez/IMG_011.jpg,alta,si,
```
(Las filas que falten toman `--iluminacion alta --lentes no`; la pose se detecta sola.)

Las fotos en formato HEIC del iPhone deben convertirse a JPG antes (o configure la cámara en
"Más compatible").

## 1B. Estudiantes con VIDEO (alternativa, no usada en el plan A)

Requisito previo: **consentimiento firmado** (`docs/consentimiento_informado.md`) de cada
participante. Sin consentimiento, esa persona no se captura.

**Protocolo por estudiante: 13 clips de 8 a 10 s.** Durante cada clip, la persona mira a la cámara
y gira levemente la cabeza (±20°). El script toma 20 recortes por clip, separados 0.3 s, y descarta
los movidos.

| Sesión | Iluminación | Lentes* | Distancia |
|---|---|---|---|
| 1–4 | alta (luces encendidas + ventana) | no | 2 cerca (~1 m), 2 lejos (~3 m) |
| 5–8 | baja (solo luz de ventana o luces apagadas a medias) | no | 2 cerca, 2 lejos |
| 9–10 | alta | sí | 1 cerca, 1 lejos |
| 11–12 | baja | sí | 1 cerca, 1 lejos |
| 13 | alta | no | cerca, otro día u otra ropa (variabilidad real) |

\* Quien no usa lentes graba esas sesiones con lentes sin medida (o sin lentes, marcando `--lentes no`).
Así, el análisis por lentes queda con menos muestras; repórtelo en 6.4.

Con 13 sesiones, la partición por sesión queda en **9 / 2 / 2 por estudiante (≈ 69 / 15 / 15 %)**.

**Opción A — webcam en vivo:**
```
python -m captura.capturar_sesion --id E07 --sesion 3 --iluminacion alta --lentes no --distancia lejos
```
**Opción B — videos del celular (recomendada para ir rápido):** cada compañero graba sus 13 clips y
los envía. Luego se llena `videos/plan_captura.csv` y se procesa todo de una vez:
```
python -m captura.procesar_videos --plan videos/plan_captura.csv
```

## 2. Clase DESCONOCIDO (personas ajenas al aula)

Labeled Faces in the Wild (LFW; Huang et al., 2007), de uso académico. La forma más simple, sin cuenta, la
descarga con scikit-learn (unos 200 MB la primera vez):
```
python -m captura.importar_desconocidos --sklearn --max-identidades 600 --max-por-identidad 4
```
Si ya tiene LFW descargado (carpetas por persona): `--origen ruta/a/lfw`. Los nombres se reemplazan por
U0001, U0002… y LFW no se redistribuye. Uso en el protocolo: las identidades de entrenamiento ajustan la PCA de
los descriptores clásicos, las de validación calibran τ y las de prueba miden el FAR con personas nunca vistas.

## 3. Roster (solo para la interfaz)

`data/privado/roster.csv`:
```
id,nombre
E01,Ana Pérez
E02,Luis Quispe
```

## 4. Eliminación al cierre del ciclo
```
rm -rf data/raw data/privado videos models mlruns mlflow.db
```
Borre también las copias en Colab y Drive.
