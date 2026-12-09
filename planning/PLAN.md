# Recognar — Plan de proyecto

> Capa de **identidad persistente** sobre YOLO para robots.
> YOLO dice *"hay un perro"*; Recognar dice *"es Jack, lo vi ayer en el pasillo B"*.

---

## 1. Qué es

Recognar se coloca entre el detector (YOLO) y el software del cliente (el robot, el dron, la app).
Recibe frames (y, si existe, la pose del robot) y entrega **identidades globales estables (`gid`)**:
el mismo objeto físico recibe el mismo `gid` aunque salga de cámara, pase un día o se reinicie el programa.

```
 cámara ─┐
         ├─► YOLO detect ─► tracker (track_id, corto plazo) ─► RESOLVER DE IDENTIDAD ─► eventos con gid ─► cliente
 pose  ──┘   (odom / rtabmap / GPS)                              │            │
                                                                 ▼            ▼
                                                     mapa de landmarks   galería de embeddings
                                                       (estáticos)        (dinámicos, persistente)
```

El tracker de YOLO (ByteTrack / BoT-SORT) ya da `track_id`, pero solo dentro de una secuencia continua.
Recognar añade lo que falta: **memoria a largo plazo**.

### Dos estrategias según la naturaleza del objeto

| Movilidad | Ejemplos | Cómo se reconoce "el mismo" | Requiere |
|---|---|---|---|
| `static` | semáforo, extintor, puerta, rack | **Posición en el mundo**: misma clase dentro de un radio R de un landmark conocido → mismo `gid` | pose del robot + estimación de profundidad |
| `semi_static` | incendio, vehículo aparcado, obstáculo | Posición + **estado/ciclo de vida** (activo, extinguido, desaparecido) | igual que static + reglas de caducidad |
| `dynamic` | personas, mascotas, carros, robots | **Apariencia**: embedding comparado con una galería persistente (re-identificación) | modelo de embeddings por dominio |

La movilidad se declara **por clase** en la configuración (lo indica el cliente como entrada).

### Tres dominios de re-identificación (dinámicos)

| Dominio | Señales | Modelos candidatos |
|---|---|---|
| **Personas** | cara (biometría, larga duración) + cuerpo/ropa/estilo (corta duración, cambia cada día) | InsightFace (ArcFace) para cara; OSNet / CLIP-ReID para cuerpo |
| **Mascotas** | cuerpo completo + cara del animal, pelaje, patrón | DINOv2 / MegaDescriptor afinados en datasets de animales |
| **Objetos genéricos** | apariencia visual | DINOv2 / CLIP como extractor genérico |

---

## 2. Decisiones técnicas base

- **Lenguaje**: Python 3.11+, gestionado con `uv`. Paquete `recognar` (layout `src/`).
- **Detección/tracking**: `ultralytics` (YOLO11 o la versión vigente), envuelto detrás de una interfaz propia para poder cambiar de detector.
- **Embeddings**: modelos exportables a ONNX / TensorRT (objetivo final: Jetson en el robot).
- **Persistencia**: SQLite (metadatos, identidades, landmarks) + índice vectorial (FAISS o `sqlite-vec`). Todo local, sin nube.
- **Integración robot**: nodo ROS 2 (subscribe imagen + `tf`/odometría de rtabmap o `NavSatFix`; publica identidades). También API Python directa y MQTT/WebSocket para clientes no-ROS.
- **Config**: YAML validado con Pydantic. Un fichero por escenario.
- **Privacidad**: caras = dato biométrico (RGPD art. 9). Cifrado en reposo, retención configurable, borrado por identidad, opción de guardar solo embeddings (nunca imágenes).

---

## 3. Contratos (lo primero que se fija; todos los subagentes trabajan contra esto)

Viven en `src/recognar/core/types.py`. Ningún paquete de trabajo los cambia sin pasar por el integrador.

```python
class Mobility(str, Enum):
    STATIC = "static"; SEMI_STATIC = "semi_static"; DYNAMIC = "dynamic"

class Domain(str, Enum):
    PERSON = "person"; PET = "pet"; OBJECT = "object"

@dataclass
class Frame:
    image: np.ndarray            # BGR HxWx3
    timestamp: float             # segundos, reloj del robot
    camera_id: str
    intrinsics: CameraIntrinsics | None
    depth: np.ndarray | None     # metros, alineada con image (opcional)

@dataclass
class Pose:                      # pose de la CÁMARA en el frame del mapa
    timestamp: float
    frame_id: str                # "map", "odom", "enu"...
    T_world_cam: np.ndarray      # 4x4
    covariance: np.ndarray | None  # 6x6
    anchor: str | None           # id de nodo rtabmap / fix GPS, para re-optimizar landmarks

@dataclass
class Detection:
    bbox_xyxy: np.ndarray; cls: str; score: float
    track_id: int | None         # del tracker, corto plazo
    mask: np.ndarray | None
    keypoints: np.ndarray | None

@dataclass
class Embedding:
    vector: np.ndarray           # L2-normalizado
    model: str                   # "arcface_r100@v1"
    modality: str                # "face" | "body" | "pet_body" | "pet_face" | "generic"
    quality: float               # 0..1 (blur, tamaño, oclusión, pose)

@dataclass
class IdentityObservation:       # SALIDA principal hacia el cliente
    gid: str                     # id global persistente
    label: str | None            # nombre dado por el cliente ("Jack", "operador_1")
    cls: str; domain: Domain; mobility: Mobility
    track_id: int | None
    bbox_xyxy: np.ndarray
    confidence: float            # confianza en la ASIGNACIÓN de identidad
    is_new: bool                 # primera vez que se ve esta identidad
    is_enrolled: bool            # identidad registrada/autorizada por el cliente
    world_position: np.ndarray | None   # xyz en frame del mapa (estáticos y, si hay pose, dinámicos)
    first_seen: float; last_seen: float
    evidence: dict[str, float]   # {"face": 0.71, "body": 0.55, "spatial": 0.9}

class EventType(str, Enum):
    NEW_IDENTITY; REAPPEARED; UPDATED; LOST; ENROLLED_MATCH; UNKNOWN_PRESENT; STATE_CHANGED

@dataclass
class IdentityEvent:
    type: EventType; observation: IdentityObservation; timestamp: float
```

Interfaces (ABCs) en `core/interfaces.py`:

```python
class FrameSource(Protocol):    def frames(self) -> Iterator[Frame]
class PoseSource(Protocol):     def pose_at(self, t: float) -> Pose | None
class Detector(Protocol):       def detect(self, frame: Frame) -> list[Detection]   # incluye tracking
class Embedder(Protocol):       modality: str; def embed(self, frame: Frame, dets: list[Detection]) -> list[Embedding | None]
class Gallery(Protocol):        # identidades dinámicas
    def query(self, emb: Embedding, k: int) -> list[tuple[str, float]]
    def add(self, gid: str, emb: Embedding) -> None
    def create_identity(self, domain: Domain, label: str | None = None) -> str
class LandmarkMap(Protocol):    # identidades estáticas
    def associate(self, cls: str, pos: np.ndarray, cov: np.ndarray | None) -> tuple[str | None, float]
    def upsert(self, gid: str | None, cls: str, pos: np.ndarray, cov, t: float) -> str
class OutputSink(Protocol):     def publish(self, events: list[IdentityEvent]) -> None
```

---

## 4. Estructura del repositorio

```
recognar/
├── pyproject.toml
├── CLAUDE.md                       # reglas para agentes: contratos, estilo, tests
├── docs/
│   ├── (PLAN.md vive en planning/, en español)
│   ├── ARCHITECTURE.md
│   └── PRIVACY.md
├── configs/
│   ├── default.yaml
│   └── scenarios/
│       ├── server_room_guard.yaml  # persona autorizada vs intrusos
│       ├── fire_patrol_drone.yaml  # incendios semi-estáticos con GPS
│       ├── pet_finder.yaml         # encontrar a Jack entre muchos perros
│       └── street_landmarks.yaml   # semáforos estáticos con odometría
├── src/recognar/
│   ├── core/          types.py, interfaces.py, config.py, pipeline.py, events.py, clock.py
│   ├── sources/       video.py, camera.py, rosbag.py, pose_odom.py, pose_rtabmap.py, pose_gps.py
│   ├── detect/        yolo.py, tracker.py
│   ├── embed/         base.py, quality.py, face.py, person_body.py, pet.py, generic.py
│   ├── gallery/       store.py (SQLite), index.py (FAISS/sqlite-vec), identity.py, enrollment.py
│   ├── spatial/       geometry.py (proyección 2D→3D), landmark_map.py, associator.py, lifecycle.py
│   ├── resolver/      identity_resolver.py, fusion.py, policies.py, track_state.py
│   ├── outputs/       python_api.py, mqtt.py, websocket.py, jsonl.py
│   ├── privacy/       crypto.py, retention.py
│   └── cli.py         `recognar run`, `recognar enroll`, `recognar gallery ls/rm`
├── ros2/recognar_ros/              # paquete ROS 2 (nodo, msgs, launch)
├── eval/                           # benchmarks y métricas
│   ├── datasets/      (descargadores, no datos)
│   ├── reid_bench.py, tracking_bench.py, landmark_bench.py
│   └── reports/
├── examples/                       # scripts de demo por escenario
└── tests/
    ├── unit/   (espejo de src/)
    ├── integration/
    └── fixtures/  (vídeos cortos, poses sintéticas)
```

Cada paquete de trabajo **es dueño de sus carpetas**: dos subagentes nunca escriben en los mismos ficheros.

---

## 5. Lógica del resolver (corazón del sistema)

Por cada frame:

1. **Detect + track** → `Detection` con `track_id`.
2. **Estado por track** (`track_state.py`): cada `track_id` vivo acumula evidencias (embeddings con calidad, posiciones). Si el track ya tiene `gid` confirmado, se mantiene (barato); se re-verifica cada N frames.
3. **Ruta según movilidad de la clase**:
   - `static` / `semi_static`:
     1. Proyectar la detección al mundo: profundidad (cámara de profundidad / estéreo) → si no hay, triangulación por varias vistas del mismo track → si no, suposición de plano del suelo.
     2. `LandmarkMap.associate(cls, pos, cov)`: misma clase, distancia (Mahalanobis si hay covarianza) < radio R por clase.
     3. Si hay match → mismo `gid`, refinar posición (media ponderada). Si no → nuevo landmark tras K observaciones consistentes (evita fantasmas).
     4. Landmarks anclados a nodos de rtabmap (`Pose.anchor`) para corregirlos tras un *loop closure*. Con GPS, coordenadas ENU respecto a un origen fijo.
     5. `semi_static`: ciclo de vida (`lifecycle.py`): ACTIVE → NOT_SEEN (pasé por ahí y no está) → GONE; emite `STATE_CHANGED`. Ej.: el dron vuelve a patrullar, el incendio ya conocido sigue con el mismo `gid`; si ya no está, se marca extinguido.
   - `dynamic`:
     1. Embeddings de cada modalidad disponible (persona: cara si es visible y con calidad + cuerpo).
     2. `Gallery.query` por modalidad → candidatos con similitud.
     3. **Fusión** (`fusion.py`): puntuación combinada ponderada por calidad; la cara pesa más y a largo plazo; el cuerpo/ropa vale dentro de la misma sesión/día (decaimiento temporal configurable). Si hay pose, añade gating espacio-temporal (nadie se teletransporta).
     4. **Conjunto abierto**: si la mejor puntuación < umbral de aceptación → identidad nueva (tras confirmación en varios frames); entre umbral bajo y alto → `UNKNOWN` provisional hasta acumular evidencia.
     5. **Asignación global por frame** (Hungarian) para que dos tracks del mismo frame no reciban el mismo `gid`.
     6. Actualizar galería solo con embeddings de alta calidad (varios prototipos por identidad, con límite y diversidad).
4. **Eventos** (`events.py`): NEW_IDENTITY, REAPPEARED (gid conocido tras ausencia > T), LOST, ENROLLED_MATCH, UNKNOWN_PRESENT, STATE_CHANGED.
5. **Salida** a los sinks configurados.

**Enrollment**: el cliente puede registrar identidades con nombre ("Jack", "técnico autorizado") desde fotos/vídeo (`recognar enroll`). Así el robot de la sala de servidores sabe quién es el permitido y emite `UNKNOWN_PRESENT` para cualquier otro `gid`.

---

## 6. Etapas y paquetes de trabajo (para subagentes)

```
E0 Fundaciones ──► E1 Pipeline mínimo ──┬─► WP-A Galería ───────────┐
   (secuencial)      (secuencial)       ├─► WP-B Espacial/landmarks ─┤
                                        ├─► WP-C Embeddings persona ─┤
                                        ├─► WP-D Embeddings mascota ─┼─► E3 Resolver integrado ─► E4 Escenarios/robot ─► E5 Edge + hardening
                                        ├─► WP-E Embeddings genérico ┤      (secuencial)            (paralelo por escenario)
                                        ├─► WP-F Salidas + ROS 2 ────┤
                                        └─► WP-G Evaluación ─────────┘
                                             E2 (7 subagentes en paralelo)
```

### E0 — Fundaciones (1 agente, secuencial, lo hace el integrador)
- **Objetivo**: repo arrancable y contratos congelados.
- **Entregables**: `pyproject.toml` (uv, ruff, mypy, pytest), `core/types.py`, `core/interfaces.py`, `core/config.py` (Pydantic + YAML), `CLAUDE.md` con reglas para agentes, CI local (`make check`), fixtures sintéticas mínimas.
- **Aceptación**: `uv run pytest` y `uv run mypy src` pasan; los contratos de la sección 3 existen tal cual.

### E1 — Pipeline mínimo de extremo a extremo (1 agente, secuencial)
- **Objetivo**: vídeo → YOLO + tracker → `IdentityObservation` con `gid = f"trk-{track_id}"` → JSONL. Esqueleto donde los WP de E2 encajan.
- **Dueño de**: `sources/video.py`, `sources/camera.py`, `detect/`, `core/pipeline.py`, `core/events.py`, `outputs/jsonl.py`, `cli.py`.
- **Aceptación**: `recognar run --source video.mp4 --config configs/default.yaml` produce eventos; test de integración con vídeo fixture.

### E2 — Módulos en paralelo (7 subagentes, cada uno en su worktree)

| WP | Dueño de | Objetivo | Aceptación |
|---|---|---|---|
| **A · Galería persistente** | `gallery/`, `privacy/` | Store SQLite + índice vectorial, varios prototipos por identidad, enrollment, borrado, cifrado en reposo, migraciones | Sobrevive reinicio; query top-k < 5 ms con 100k vectores; borrar identidad elimina todo rastro |
| **B · Espacial / landmarks** | `spatial/`, `sources/pose_*.py` | Proyección 2D→3D (profundidad, triangulación, plano suelo), mapa de landmarks con radio por clase, anclaje a nodos rtabmap, GPS→ENU, ciclo de vida semi-estático | Con poses sintéticas y ruido, mismo semáforo = mismo gid en ≥ 98 % de revisitas; 0 fusiones de landmarks a > 2R |
| **C · Persona (cara + cuerpo)** | `embed/face.py`, `embed/person_body.py`, `embed/quality.py` | Detección/alineación de cara dentro del bbox de persona, ArcFace; ReID de cuerpo; puntuación de calidad | Rank-1 cara (LFW-like) ≥ 99 %; Rank-1 cuerpo Market-1501 ≥ 90 %; ≤ 15 ms/persona en GPU de escritorio |
| **D · Mascotas** | `embed/pet.py` | Embedding de individuo animal (perro/gato); evaluar DINOv2 vs MegaDescriptor; fine-tune opcional | Informe comparativo + Rank-1 en dataset de re-ID de perros; modelo elegido exportado a ONNX |
| **E · Objetos genéricos** | `embed/generic.py` | Embedding genérico (DINOv2/CLIP) para clases dinámicas sin modelo específico | Funciona con cualquier clase YOLO; separa instancias en test sintético |
| **F · Salidas + ROS 2** | `outputs/`, `ros2/` | API Python (callbacks/iterador), MQTT, WebSocket; nodo ROS 2 con msgs `IdentityArray`, subscripción a imagen + tf/odom + NavSatFix | Nodo funciona con un rosbag de ejemplo; mensajes documentados |
| **G · Evaluación** | `eval/`, `tests/fixtures/` | Descargadores de datasets, métricas (IDF1, HOTA, Rank-1, mAP, FAR/FRR en conjunto abierto, ID switches a largo plazo), benchmark "re-aparición tras ausencia" | `uv run python -m eval.reid_bench --domain person` genera informe en `eval/reports/` |

Todos los WP de E2 dependen solo de E0/E1 y de los contratos; se prueban con *mocks* de las otras piezas.

### E3 — Resolver integrado (1 agente, secuencial)
- **Dueño de**: `resolver/`, cableado en `core/pipeline.py`.
- **Objetivo**: lógica de la sección 5: estado por track, ruta por movilidad, fusión multimodal, umbrales de conjunto abierto, Hungarian, actualización de galería, eventos.
- **Aceptación**: en el benchmark de WP-G, una persona/mascota que sale y vuelve (minutos u otro día, programa reiniciado) recupera su `gid` en ≥ 95 % con FAR ≤ 1 %.

### E4 — Escenarios y demos (paralelo, un subagente por escenario)
Cada uno: config YAML + script en `examples/` + test de integración + vídeo/rosbag de prueba.
1. **Guardián de sala de servidores**: una persona enrolada; cualquier otro `gid` → `UNKNOWN_PRESENT`. Persona = cara + ropa.
2. **Dron de patrulla de incendios**: clase `fire` semi-estática con GPS; segunda pasada reconoce el mismo incendio, detecta nuevos y marca extinguidos.
3. **Buscador de mascotas**: Jack enrolado desde fotos; localizarlo entre muchos perros y reportar su posición.
4. **Landmarks urbanos**: semáforos estáticos con odometría rtabmap; mismo semáforo = mismo `gid` en cada vuelta.

### E5 — Edge y endurecimiento
- Exportación ONNX/TensorRT, perfilado en Jetson, ejecución de embeddings asíncrona (no en cada frame).
- Privacidad: `PRIVACY.md`, retención, consentimiento, modo "solo embeddings".
- Documentación de API, versionado de la base de datos, paquete pip + paquete ROS 2.

---

## 7. Cómo se reparte entre subagentes

- **Idioma**: código, comentarios, documentación y commits en **inglés**. Solo `planning/` (coordinación) en español; los briefs a subagentes pueden ir en español pero piden entregables en inglés.
- **Estado**: E0–E5 completadas (versión 0.1.0). E4: `examples/` con los 4 escenarios, `recognar enroll`, `run --pose`, sección `camera`. E5: perfilado por etapas (`run --profile`, `Pipeline.profile()`), modo tiempo real con descarte de frames (`--realtime`, `LatestFrameSource`), presupuesto `max_embeddings_per_frame`, `recognar export timm|yolo` (DINOv2 ONNX verificado), retención aplicada de verdad (antes no se aplicaba), `recognar gallery list|delete|purge`, `PRIVACY.md`, `docs/API.md`, `docs/DEPLOYMENT.md`, versión única y metadatos del paquete. Después de E5: cabeza de proyección DogFaceNet (perros encontrados 67/88 → 82/88) y corregido un fallo por el que `build_resolver(embedders=...)` ignoraba las calibraciones (los resultados de E4 se habían medido sin calibrar). Pendiente: pruebas en robot real y en Jetson, pesos OSNet, detector de fuego, nodo ROS 2 en ROS real.

- **Integrador (sesión principal)**: hace E0 y E3, revisa y fusiona cada WP, es el único que toca `core/types.py` e `interfaces.py`.
- **Un subagente por WP**, cada uno en su propio git worktree/rama (`wp/a-gallery`, `wp/b-spatial`, …), dueño exclusivo de sus carpetas.
- **Brief tipo** que recibe cada subagente:

```
Proyecto: Recognar (lee CLAUDE.md, docs/ARCHITECTURE.md y planning/PLAN.md antes de empezar).
Paquete: WP-X — <nombre>.
Eres dueño de: <carpetas>. No modifiques nada fuera de ellas; si necesitas
cambiar un contrato de core/, detente y explica el cambio propuesto.
Objetivo: <de la tabla>.
Aceptación: <criterios de la tabla> + `make check` en verde.
Entrega: rama wp/x-..., resumen de decisiones, números de benchmark, riesgos abiertos.
```

- **Orden de lanzamiento**: E0 → E1 → (A, B, C, D, E, F, G en paralelo) → E3 → (4 escenarios en paralelo) → E5.

---

## 8. Riesgos principales

| Riesgo | Mitigación |
|---|---|
| Ropa cambia entre días → falla ReID de cuerpo | Cara como ancla de largo plazo; cuerpo con decaimiento temporal |
| Mascotas de la misma raza casi idénticas | Varios prototipos, cara del animal, gating espacio-temporal, enrollment con muchas fotos |
| Deriva de odometría → landmarks duplicados | Anclaje a nodos rtabmap + re-optimización tras loop closure; radio por clase con covarianza |
| Sin sensor de profundidad | Triangulación multivista del track; plano del suelo como último recurso |
| Coste en edge | Embeddings solo al crear/re-verificar track, no en cada frame; TensorRT |
| Biometría y RGPD | Local, cifrado, retención, borrado por identidad, documentación de consentimiento |
| Licencias de modelos (p. ej. pesos de InsightFace solo uso no comercial, YOLO AGPL) | WP-C y WP-G documentan licencias; alternativas comerciales identificadas antes de E5 |
