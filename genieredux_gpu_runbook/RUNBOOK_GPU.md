# Runbook: benchmark de latencia + demo interactiva de GenieRedux-G en una laptop con GPU NVIDIA

Este documento reemplaza el borrador original de instrucciones. Todo lo que aquí se marca
como **verificado** fue confirmado leyendo el código real de la rama `neurips` del
repositorio (commit `4699560d099af48c6be749d121f6584cafd50af`), clonado y ejecutado
en una sesión previa en una máquina *sin* GPU NVIDIA (por eso este runbook existe: para
que se ejecute en la laptop que sí tiene GPU). Todo lo marcado como **no verificado**
son ajustes que dependen del hardware/driver de esa otra laptop y deben confirmarse ahí.

---

## 0. Diferencias encontradas vs. el documento original

| Asunción original | Realidad verificada en `neurips` |
|---|---|
| `bash install.sh` | No existe `install.sh` en `neurips`. El entorno se crea con `conda env create -f genie_redux_env.yaml` (nombre de entorno: `genie_redux`). Aparte existe `data_generation/external/install_coinrun.sh` para el entorno `coinrun` — **no se necesita para este benchmark** (ver §0.1). |
| `huggingface-cli download ... --local-dir ./checkpoints/genieredux_coinrun` | El repo espera una estructura específica (`checkpoints/<nombre_modelo>/model.pt`) que solo genera su propio `download_models.py`. Usar `huggingface-cli` directo deja los archivos con nombres/carpetas que Hydra no reconoce. Además, **`download_models.py` tiene un bug**: no tiene guard `if __name__ == "__main__"`, así que hasta un simple `import` dispara la descarga de los 3 checkpoints (incluido el de 1.6GB que no se necesita). Usa el `download_checkpoints.py` incluido aquí, que corrige esto y solo baja los 2 archivos necesarios. |
| `eval_genie_redux.py` con args `eval.xxx=yyy` sueltos | El script real se llama `evaluate.py` (en la raíz del repo) y se invoca a través de `run.sh` (que a su vez llama `accelerate launch ... evaluate.py +config=... ++config.xxx=yyy`), no directamente. El comando real de smoke-test está en el README (ver §4). |
| "confirma si el script de evaluación requiere Procgen/Stable-Retro activo" | **No lo requiere para lo que necesitamos.** `evaluate.py` sí necesita un dataset real generado (vía `data_generation/`, que sí requiere el entorno `coinrun`), pero eso es solo para el modo FID/PSNR/SSIM sobre un dataset completo. Para benchmarking de latencia y para la demo interactiva, los scripts de este runbook (`benchmark_gpu.py`, `interactive_demo.py`) instancian el modelo directamente (sin Hydra/Accelerate/DataLoader) y alimentan un frame inicial sintético — **no necesitas instalar CoinRun/Procgen en absoluto.** |
| Rama basada en Stable-Retro | Confirmado: `neurips` usa CoinRun (Procgen) directamente, no Stable-Retro. Stable-Retro/ROMs es cosa de la rama `main` (proyecto relacionado "RetroAct"), no aplica aquí. |

### 0.1 Por qué no hace falta el entorno CoinRun/Procgen aquí

`GenieReduxGuided.sample()` (en `models/genie_redux.py`) solo necesita como entrada un
tensor de píxeles `prime_frames` (forma `(batch, canales, frames, alto, ancho)`) y un
tensor de índices de acción `actions`. No llama a ningún entorno de juego. El entorno
CoinRun/Procgen real solo es necesario si quieres **generar un dataset nuevo** o correr
el harness `evaluate.py` completo (FID/PSNR/SSIM) contra un dataset real. Para
benchmarking de latencia pura y para la demo interactiva con teclado, generamos el
contexto inicial de forma sintética (ruido aleatorio como primeros frames) — el costo
computacional del forward pass es el mismo independientemente de si el contexto es un
frame real o sintético.

---

## 1. Paso 0 — Diagnóstico (ejecutar primero, tal como pedía el plan original)

```bash
uname -a
python3 --version
nvidia-smi
nvcc --version || echo "nvcc no encontrado"
conda --version || echo "conda no encontrado"
```

Detente y reporta si:
- `nvidia-smi` no muestra GPU NVIDIA → no hay ruta CUDA válida, no fuerces nada.
- Windows nativo sin WSL2 → instala WSL2+Ubuntu antes de seguir (el repo solo está probado en Linux-64).

Anota: modelo exacto de GPU, VRAM total, versión de driver, versión de CUDA que soporta el driver (columna "CUDA Version" en `nvidia-smi`).

---

## 2. Clonar el repo

```bash
git clone https://github.com/insait-institute/GenieRedux.git
cd GenieRedux
git checkout neurips
git branch --show-current   # debe imprimir "neurips"
git rev-parse HEAD          # para comparar con 4699560d099af48c6be749d121f6584cafd50af
```

Si el commit difiere del anotado arriba, el repo se actualizó desde que se escribió este
runbook — vuelve a leer `README.md`, `models/dynamics.py` y `models/genie_redux.py` por
si cambiaron las firmas de funciones antes de usar los scripts de este paquete.

---

## 3. Entorno Python

El `genie_redux_env.yaml` del repo fija `pytorch=2.1.2` + `pytorch-cuda=12.1`. Antes de
crear el entorno, mira qué versión de CUDA soporta tu driver (`nvidia-smi`, columna
"CUDA Version" arriba a la derecha — esa es la versión MÁXIMA soportada, no la que hay
que instalar exactamente).

```bash
conda env create -f genie_redux_env.yaml
conda activate genie_redux
```

**No verificado / depende de tu máquina:** si el `conda env create` falla por conflicto
de CUDA, o si tu driver es más viejo que CUDA 12.1, reinstala PyTorch apuntando al índice
de CPU... perdón, al índice CUDA correcto de pytorch.org, por ejemplo:

```bash
# Ejemplo para CUDA 12.1 (ajusta cu121 según lo que tu driver soporte, ver
# https://pytorch.org/get-started/locally/ para el selector oficial):
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
```

Verifica que quedó con soporte CUDA real (a diferencia del benchmark CPU-only ya hecho,
aquí **sí** debe decir `True`):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Si esto imprime `False`, no sigas — algo en la instalación de PyTorch/driver no está
alineado; no tiene sentido correr el benchmark hasta que esto diga `True`.

Instala además `pygame` y `psutil` (no vienen en `genie_redux_env.yaml` pero los usan los scripts de este runbook):

```bash
pip install pygame psutil
```

---

## 4. Descargar los checkpoints (usa el script corregido de este runbook, no el del repo directamente)

```bash
cp /ruta/a/este_runbook/download_checkpoints.py .
python download_checkpoints.py
```

Esto crea:
- `checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt` (~1.2 GB)
- `checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt` (~0.9 GB)

**Confirma explícitamente** que descargaste `GenieRedux_Guided_...` (Dynamics only,
acción real, sin LAM) y NO `GenieRedux_CoinRun_250mln_v1.0` (Dynamics+LAM, ese es
el otro modelo, no lo necesitamos y el script de este runbook no lo descarga).

Si `huggingface_hub` pide token/autenticación: el repo `INSAIT-Institute/GenieRedux` es
público según el README, así que no debería pedirlo. Si lo pide, detente y repórtalo
en vez de intentar bypasear.

---

## 5. Sanity check mínimo (reemplaza el Paso 4 del documento original)

En vez de forzar el harness completo `run.sh --mode=eval` (que exige un dataset real
generado con el entorno CoinRun), usa esta prueba mínima que solo carga el modelo y
corre un `sample()` de un frame:

```bash
python -c "
import torch
from benchmark_gpu import build_model
m = build_model('checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt',
                 'checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt',
                 inference_steps=25, device=torch.device('cuda'))
prime = torch.rand(1,3,8,64,64, device='cuda')
actions = torch.zeros(1,8, dtype=torch.long, device='cuda')
with torch.no_grad():
    out = m.sample(prime_frames=prime, actions=actions, num_frames=1)
print('OK, output shape:', out.shape)
"
```

Si esto falla, reporta el error completo (probablemente shapes/keys del checkpoint) antes
de tocar nada — puede indicar que el commit de `neurips` cambió desde que se escribió
este runbook (ver §2).

Si además quieres correr el harness "oficial" `one_go` del README (opcional, requiere
haber generado un dataset con el entorno `coinrun` primero — no es necesario para el
benchmark de latencia):

```bash
bash run.sh --config=genie_redux_guided.yaml --mode=eval --eval.action_to_take=-1 \
  --eval.inference_method=one_go \
  --eval.model_fpath=checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
  --tokenizer_fpath=checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt
```

---

## 6. Benchmark de latencia (el experimento central)

```bash
cp /ruta/a/este_runbook/benchmark_gpu.py .
python benchmark_gpu.py \
  --tokenizer-ckpt checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
  --guided-ckpt checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
  --inference-steps 25 \
  --n-steps 300 \
  --warmup 20 \
  --out benchmark_report.json
```

Qué hace (ver comentarios extensos al inicio de `benchmark_gpu.py` para el detalle):
- Carga tokenizer + GenieRedux-G directamente (sin Hydra/Accelerate/dataset).
- Mantiene una ventana deslizante de `CONTEXT_FRAMES=8` frames previos + 1 nuevo por
  paso (necesario: `max_seq_len=4000` tokens del MaskGit / 256 tokens por frame de
  64×64 con patch 4 → máx. ~15 frames de contexto; un contexto sin límite, como en
  `generate_interactive_video()` del repo, eventualmente rompe el assert de
  `max_seq_len` en un rollout de 300 pasos).
- Alterna acciones RIGHT/LEFT/JUMP/no-op (índices 1/2/3/0, verificados contra
  `coinrun.cpp` del repo oficial de OpenAI CoinRun).
- Mide con `torch.cuda.synchronize()` antes/después de cada paso (indispensable en GPU:
  las llamadas CUDA son asíncronas y sin esto los tiempos son ficticios).
- Trackea `torch.cuda.max_memory_allocated()`.
- Descarta los primeros `--warmup` frames de las estadísticas pero los imprime aparte.
- Repite automáticamente si quieres variar `--inference-steps` (ver nota de la firma
  ignorada, abajo) para cuantificar velocidad vs. pasos de MaskGIT:

```bash
python benchmark_gpu.py --tokenizer-ckpt ... --guided-ckpt ... --inference-steps 12 \
  --n-steps 300 --warmup 20 --out benchmark_report_steps12.json
```

**Nota importante verificada en el código:** el kwarg `inference_steps` que aceptan
`GenieReduxGuided.sample()` / `generate_interactive_video()` se ignora silenciosamente
dentro de `Dynamics.sample()` (que solo usa `self.inference_steps`, fijado al construir
`Dynamics(...)`). Por eso `benchmark_gpu.py` reconstruye el modelo completo cada vez que
cambias `--inference-steps`, en vez de solo cambiar un argumento en la llamada — si
escribes tu propia variante, no caigas en pasar `inference_steps=` a `sample()` esperando
que tenga efecto, porque no lo tiene.

El script genera `benchmark_report.json` con exactamente el esquema pedido
(`gpu_model`, `vram_gb`, `driver_cuda_version`, `frames_tested`, `latency_ms_mean`,
`latency_ms_median`, `latency_ms_p95`, `latency_ms_p99`, `fps_sustained`,
`peak_vram_used_gb`, `meets_10fps_100ms_target`, `errors_or_warnings`), más algunos
campos extra (`inference_steps`, `context_frames`, `load_time_s`, `torch_version`) que
no sobran para el reporte final.

Si el rollout se cae por out-of-memory a mitad de camino, el script captura el
`RuntimeError`, lo anota en `errors_or_warnings`, y aun así escribe el JSON con las
estadísticas parciales acumuladas hasta ese punto — no lo dejes morir en silencio.

---

## 7. Si el benchmark cumple el objetivo (≤100ms/frame sostenido): demo interactiva

```bash
pip install pygame  # si no lo hiciste antes
cp /ruta/a/este_runbook/interactive_demo.py .
python interactive_demo.py \
  --tokenizer-ckpt checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
  --guided-ckpt checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
  --inference-steps 25
```

- Abre una ventana nativa (512×512, upscale nearest-neighbor de los 64×64 reales).
- Lee flechas del teclado en tiempo real (ver tabla de acciones verificada en §6 /
  comentarios del script). ESC o cerrar la ventana para salir.
- Muestra en pantalla, superpuesto, el tiempo de generación del frame actual y el FPS
  promedio de los últimos 30 frames — para juzgar honestamente si se siente fluido, no
  solo confiar en el número.
- Esto corre 100% local (ventana nativa vía X11/Wayland de esa misma laptop) — no hay
  nada que exponer en red ni resolver de GUI remota.

---

## 8. Qué reportar al final

1. Salida completa del Paso 0 (§1): GPU exacta, VRAM, driver, versión de CUDA.
2. Cualquier diferencia adicional entre lo que encontraste en el repo real y lo que dice
   este runbook (el commit pudo haber cambiado, ver §2).
3. El contenido completo de `benchmark_report.json` (y de la segunda corrida si probaste
   con menos pasos de MaskGIT).
4. Si llegaste a correr la demo interactiva (§7): descripción honesta de cómo se sintió
   (fluido / lag perceptible / etc.), no solo el número de FPS.
5. Cualquier error de compatibilidad (versión de PyTorch/CUDA, conflictos de driver) y
   cómo se resolvió.
6. Recomendación final: ¿esta GPU alcanza para la demo en vivo local, o hace falta un
   entorno remoto con GPU más potente expuesto como app web? Como referencia de piso: en
   la máquina sin GPU de la sesión anterior, este mismo modelo (mismo checkpoint, misma
   ventana de contexto, 25 pasos de MaskGIT, CPU pura de 16 hilos) tardó **~40,000–43,000
   ms por frame** (~0.02–0.025 FPS) en un smoke test de 3 frames — un piso extremadamente
   bajo contra el cual comparar cuánto acelera realmente la GPU.

---

## Archivos incluidos en este runbook

- `download_checkpoints.py` — descarga corregida (solo tokenizer + guided).
- `benchmark_gpu.py` — benchmark de latencia GPU, genera `benchmark_report.json`.
- `interactive_demo.py` — demo interactiva con teclado (pygame).

Copia los tres a la raíz del repo clonado (`GenieRedux/`) antes de ejecutarlos, ya que
todos hacen `sys.path.insert(0, REPO_ROOT)` asumiendo que están junto a `models/`.
