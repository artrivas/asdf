# Runbook: GenieRedux-G remoto por WebSocket en Lightning AI

Este runbook separa la inferencia GenieRedux-G en la GPU de Lightning de la
ventana Pygame y el teclado de la laptop. Todos los comandos de modelo conservan
la configuración base; la T4 sirve primero para validar el sistema y la A100 se
mide después con los mismos pesos, commit, contexto y parámetros.

## Estado verificado y límites de esta entrega

El 15 de julio de 2026 se ejecutaron localmente las pruebas CPU/mock:

```text
138 passed, 2 warnings
```

Los warnings son la deprecación de `httpx`/`starlette.testclient` y la futura
retirada de `torch.TypedStorage`. Estas pruebas validan protocolo, helpers del
cliente, preparación del prime context, comparación de reportes,
autenticación, `/health`, `/config`, hello/ping/reset, frame RGB exacto de
12.288 bytes, latest-action-wins, cola acotada, cliente único y carga única del
runtime. El grupo de benchmark añade tres pruebas de estadísticas, URLs y red;
una recorre el stack loopback real con
Uvicorn+`websockets`+`benchmark_remote.py`. La prueba de red usa `MockRuntime`:
**no ejecuta GenieRedux, CUDA, T4 ni A100 y no constituye un benchmark**. El
servidor mock publica
`runtime="mock"` y `benchmark_valid=false` precisamente para impedir esa
confusión.

No se tuvo acceso a un Studio Lightning del usuario desde este entorno. Por
tanto, no se afirma que exista una URL pública, que el proxy acepte WebSocket
Upgrade, ni que haya resultados T4/A100. Copie
`connection_info.example.md` a `connection_info.md` y llénelo solo con valores
obtenidos de la sesión real.

## Contrato de calidad inmutable

| Parámetro | Valor obligatorio |
|---|---:|
| Modelo | GenieRedux-G guided, Dynamics only |
| Tokenizer checkpoint | `GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt` |
| Guided checkpoint | `GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt` |
| Inference steps | 25, fijados al construir `Dynamics` |
| Context frames | 8 |
| Resolución / canales | 64 × 64 RGB |
| Mask schedule | cosine |
| Sample temperature | 1.0 |
| Precisión | FP32 |
| TF32 | desactivado para matmul y cuDNN |
| `torch.compile` / mixed precision | desactivados |

No reduzca pasos, contexto o resolución; no habilite FP16/BF16/INT8, TF32,
TensorRT, cuantización, `torch.compile`, caché aproximada ni JPEG. La API
WebSocket transporta `uint8` RGB sin base64 ni compresión con pérdida.

## 1. Preparar el checkout y los entornos

Los scripts del servidor deben estar en la raíz del checkout real de
GenieRedux rama `neurips`, junto a `models/` y `configs/`. Desde cualquier
directorio dentro de ese checkout, en Lightning:

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate genie_redux

test "$(git branch --show-current)" = "neurips"
git status --short
python --version
python -m pip install -r requirements_server.txt
mkdir -p logs reports
```

No use el `requirements_server.txt` para sustituir una instalación CUDA de
PyTorch que ya funciona. El entorno GenieRedux debe proporcionar el build CUDA
correcto antes de instalar los paquetes del servidor.

Descargue solo los dos checkpoints necesarios si aún faltan:

```bash
if [[ ! -f checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
   || ! -f checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt ]]; then
  python download_checkpoints.py
fi

test -f checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt
test -f checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt
```

En la laptop Windows, copie al menos `client_pygame.py`, `protocol.py`,
`benchmark_remote.py`, `compare_benchmarks.py` y `requirements_client.txt`, y
ejecute en PowerShell:

```powershell
py -3 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements_client.txt
New-Item -ItemType Directory -Force reports | Out-Null
```

En Linux/macOS local:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_client.txt
mkdir -p reports
```

Mantenga el token solo en `GENIE_WS_TOKEN`. No lo escriba en el runbook,
`connection_info.md`, capturas, commits ni logs. Genere uno fuerte en una
terminal que no esté siendo grabada y transfiéralo a la laptop por un canal
seguro:

```bash
export GENIE_WS_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
test -n "$GENIE_WS_TOKEN"
```

En PowerShell, cargue el mismo valor sin guardarlo en archivo:

```powershell
$env:GENIE_WS_TOKEN = Read-Host "Pegue GENIE_WS_TOKEN"
if ([string]::IsNullOrWhiteSpace($env:GENIE_WS_TOKEN)) { throw "Token vacío" }
```

## 2. Preparar exactamente ocho frames reales

Una demo CoinRun válida necesita ocho frames reales y las ocho acciones que los
acompañan. `prepare_prime_context.py` acepta `.pt`/`.pth`, `.npz`, un video o
una carpeta de PNG; también detecta acciones embebidas o un sidecar
`actions.*`. Revise primero la CLI instalada:

```bash
python prepare_prime_context.py --help
```

Con un origen que ya contiene las acciones:

```bash
python prepare_prime_context.py \
  "/RUTA/REAL/AL/ORIGEN" \
  --start-frame 0 \
  --stride 1 \
  --resize-mode bilinear \
  --out prime_context.pt
```

Si las acciones no están embebidas, pase los ocho IDs reales observados. El
siguiente comando muestra la sintaxis; sustituya la secuencia por la real, sin
inventarla:

```bash
python prepare_prime_context.py \
  "/RUTA/REAL/AL/ORIGEN" \
  --actions 0 1 1 4 1 0 2 3 \
  --start-frame 0 \
  --stride 1 \
  --resize-mode bilinear \
  --out prime_context.pt
```

También se admite `--input SOURCE` en lugar del argumento posicional y
`--default-action ID` cuando un único ID sea genuinamente correcto para todos
los frames. No use una acción por defecto solo para hacer pasar la validación.

Valide el artefacto antes de arrancar el modelo:

```bash
python - <<'PY'
import torch

p = torch.load("prime_context.pt", map_location="cpu")
frames = p["frames"]
actions = p["actions"]
metadata = p.get("metadata", {})
print("frames", tuple(frames.shape), frames.dtype,
      float(frames.min()), float(frames.max()))
print("actions", tuple(actions.shape), actions.dtype, actions.tolist())
print("metadata", metadata)
assert tuple(frames.shape) == (1, 3, 8, 64, 64)
assert frames.dtype == torch.float32
assert float(frames.min()) >= 0.0 and float(frames.max()) <= 1.0
assert tuple(actions.shape) == (1, 8)
assert actions.dtype == torch.long
assert bool(((actions >= 0) & (actions <= 6)).all())
assert not bool(metadata.get("synthetic", False))
PY

sha256sum prime_context.pt | tee reports/prime_context.sha256
```

### Contexto sintético: solo prueba técnica

Si todavía no existe un contexto real, el servidor exige consentimiento
explícito:

```bash
export GENIE_ALLOW_SYNTHETIC_PRIME=1
```

o, al usar la CLI directa, `--allow-synthetic-prime`. Ese modo parte de ruido
determinista, debe quedar rotulado como prueba de transporte y **no puede usarse
como demo CoinRun ni benchmark T4/A100**. Para volver al modo real:

```bash
unset GENIE_ALLOW_SYNTHETIC_PRIME
export GENIE_PRIME_CONTEXT=prime_context.pt
```

## 3. Registrar hardware y arrancar un único servidor

Antes de arrancar en la T4:

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate genie_redux
mkdir -p logs reports

git rev-parse HEAD | tee reports/git_commit_T4.txt
sha256sum \
  checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
  checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
  | tee reports/checkpoints_T4.sha256
python -m pip freeze > reports/environment_T4.txt
{
  nvidia-smi
  nvidia-smi -L
  nvidia-smi -q
} > reports/nvidia_smi_T4.txt
```

No confíe solo en la etiqueta “A100” o “T4”: `nvidia-smi -L` y
`nvidia-smi -q` determinan si se recibió una partición MIG y cuál.

El launcher valida token, CUDA, checkpoints y contexto; registra los tres
comandos `nvidia-smi`, hashes y commit; fija 25 pasos/8 frames; y ejecuta un
solo proceso. Para la URL pública:

```bash
export PYTHON_BIN="$(command -v python)"
export GENIE_TOKENIZER_CKPT=checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt
export GENIE_GUIDED_CKPT=checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt
export GENIE_PRIME_CONTEXT=prime_context.pt
export GENIE_HOST=0.0.0.0
export GENIE_PORT=8000
unset GENIE_ALLOW_SYNTHETIC_PRIME
chmod +x launch_server.sh

tmux new -s genie-server
bash launch_server.sh
```

Dentro de `tmux`, sepárese con `Ctrl+B` y después `D`. Para volver:

```bash
tmux attach -t genie-server
```

Para seguir el log desde otra terminal:

```bash
tail -F logs/server.log
```

No use `--reload` ni más de un worker: cada worker cargaría otra copia del
modelo. `remote_server.py` fija `workers=1` y desactiva el access log de
Uvicorn para impedir que el token de `?token=` termine en logs.

La invocación directa equivalente con contexto real es:

```bash
python remote_server.py \
  --tokenizer-ckpt checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
  --guided-ckpt checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
  --inference-steps 25 \
  --context-frames 8 \
  --prime-context prime_context.pt \
  --host 0.0.0.0 \
  --port 8000
```

Si se invoca Uvicorn directamente, configure todo por variables de entorno y
mantenga tanto un worker como `--no-access-log`:

```bash
uvicorn remote_server:app \
  --host 0.0.0.0 \
  --port 8000 \
  --workers 1 \
  --no-access-log
```

## 4. Verificación dentro de Lightning

Ejecute desde una segunda terminal del Studio:

```bash
curl --fail-with-body --silent --show-error \
  http://127.0.0.1:8000/health \
  | tee reports/health_T4.json \
  | python -m json.tool

curl --fail-with-body --silent --show-error \
  http://127.0.0.1:8000/config \
  | tee reports/config_T4.json \
  | python -m json.tool
```

Bloquee el benchmark si falla cualquier aserción:

```bash
python - <<'PY'
import json

health = json.load(open("reports/health_T4.json", encoding="utf-8"))
config = json.load(open("reports/config_T4.json", encoding="utf-8"))
assert health["status"] == "ok"
assert health["model_loaded"] is True
assert health["model_load_count"] == 1
assert health["runtime"] == "genie_redux"
assert health["benchmark_valid"] is True
assert health["inference_steps"] == 25
assert health["context_frames"] == 8
assert health["precision"] == "fp32"
assert health["tf32_enabled"] is False
assert health["prime_context_synthetic"] is False
assert config["mask_schedule"] == "cosine"
assert config["sample_temperature"] == 1.0
assert config["mixed_precision"] is False
assert config["torch_compile"] is False
assert config["git_commit"] not in {"", "unavailable", None}
hashes = config["checkpoint_hashes"]
assert len(hashes["tokenizer_sha256"]) == 64
assert len(hashes["guided_sha256"]) == 64
assert len(config["prime_context_sha256"]) == 64
print("QUALITY_GATE_OK", health["gpu_model"], "MIG=", health["mig_detected"])
PY
```

Si el modelo no carga, revise el traceback completo en `logs/server.log`. No
continúe con una respuesta mock o con `benchmark_valid=false`.

## 5. Opción A: URL pública real de Lightning

La interfaz de Lightning cambia y puede insertar un prefijo. Use el panel vivo
del Studio equivalente a **Ports / Open ports / Expose port / Preview / App**,
exponga el puerto HTTP 8000 y copie la URL exacta. La documentación oficial
vigente describe el [Port viewer para exponer aplicaciones](https://lightning.ai/docs/overview/host-web-apps/expose-web-apps).
Como alternativa automatizada, el SDK documenta
`Studio().add_ports(8000)` y `get_port_url(8000)` en
[Studio SDK](https://lightning.ai/docs/overview/sdk/studio); use únicamente la
URL devuelta por su Studio autenticado.

No construya un host de memoria, no reutilice la URL de otra sesión y no asuma
que una URL HTTPS implica soporte para Upgrade. Cree el registro:

```bash
cp connection_info.example.md connection_info.md
```

Desde PowerShell en la laptop, pegue las URLs exactas visibles en Lightning:

```powershell
$env:GENIE_HEALTH_URL = Read-Host "URL HTTPS exacta que termina en /health"
$env:GENIE_CONFIG_URL = Read-Host "URL HTTPS exacta que termina en /config"
$env:GENIE_WS_URL = Read-Host "URL WSS exacta que termina en /ws"

curl.exe --fail-with-body --silent --show-error `
  $env:GENIE_HEALTH_URL `
  --output reports\health_public_T4.json
Get-Content reports\health_public_T4.json | python -m json.tool

curl.exe --fail-with-body --silent --show-error `
  $env:GENIE_CONFIG_URL `
  --output reports\config_public_T4.json
Get-Content reports\config_public_T4.json | python -m json.tool
```

### Probar explícitamente WebSocket Upgrade

Este probe añade el token sin imprimir la URL autenticada, registra el status y
headers disponibles y exige recibir el `hello`. Un handshake exitoso equivale a
HTTP 101. En PowerShell:

```powershell
@'
import asyncio
import json
import os
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import websockets

base = os.environ["GENIE_WS_URL"]
token = os.environ["GENIE_WS_TOKEN"]
parts = urlsplit(base)
query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
         if k.lower() != "token"]
query.append(("token", token))
authenticated = urlunsplit((parts.scheme, parts.netloc, parts.path,
                            urlencode(query), ""))

def show_response(owner, default_status):
    response = getattr(owner, "response", None)
    status = getattr(response, "status_code",
                     getattr(owner, "status_code", default_status))
    headers = getattr(response, "headers",
                      getattr(owner, "response_headers",
                              getattr(owner, "headers", None)))
    print("UPGRADE_HTTP_STATUS", status)
    print("UPGRADE_RESPONSE_HEADERS")
    if headers is None:
        print("<not exposed by this websockets version>")
    else:
        iterator = headers.raw_items() if hasattr(headers, "raw_items") else headers.items()
        for key, value in iterator:
            print(f"{key}: {value}")

async def main():
    try:
        async with websockets.connect(authenticated, open_timeout=15,
                                      compression=None, max_queue=1) as ws:
            show_response(ws, 101)
            hello_raw = await asyncio.wait_for(ws.recv(), timeout=10)
            hello = json.loads(hello_raw)
            assert hello["type"] == "hello"
            assert hello["protocol_version"] == 1
            print("HELLO", json.dumps(hello, sort_keys=True))
            print("WEBSOCKET_UPGRADE_OK")
    except Exception as exc:
        show_response(exc, "<not exposed>")
        safe = (str(exc) or type(exc).__name__).replace(token, "<redacted>")
        print("WEBSOCKET_ERROR", type(exc).__name__, safe)
        raise

asyncio.run(main())
'@ | python - 2>&1 | Tee-Object reports\public_ws_probe_T4.txt
if ($LASTEXITCODE -ne 0) { throw "WebSocket Upgrade falló; revise el reporte" }
```

Si `/health` funciona pero el probe no recibe 101/hello, guarde sin editar:

- status HTTP y headers del probe;
- clase y mensaje del error del cliente;
- `reports/public_ws_probe_T4.txt`;
- las últimas líneas de `logs/server.log`;
- URL exacta sin el token y cualquier prefijo de ruta.

No habilite el access log para diagnosticarlo: el query string contiene el
token. Si el proxy no acepta Upgrade, use el túnel SSH.

## 6. Opción B: túnel SSH

Reinicie el servidor enlazándolo solo a loopback:

```bash
export GENIE_HOST=127.0.0.1
export GENIE_PORT=8000
tmux new-session -A -s genie-server
bash launch_server.sh
```

`tmux new-session -A` adjunta la sesión existente o crea una nueva; ejecute
`bash launch_server.sh` ya dentro de ella.

En el Studio abra **Connect / SSH / Remote connection** y copie el comando real.
Lightning también documenta `lightning studio ssh --teamspace ... --name ...` y
la opción **Connect locally via SSH** en su
[documentación de CLI/SSH](https://lightning.ai/docs/platform/build/ai-studio/cli).
No invente usuario, host, puerto, identidad ni ProxyCommand.

Inserte inmediatamente después de `ssh` las opciones de forwarding. El patrón
general —no lo ejecute hasta reemplazarlo con el comando real— es:

```bash
ssh -N -L 8000:127.0.0.1:8000 <ARGUMENTOS_SSH_PROPORCIONADOS_POR_LIGHTNING>
```

En PowerShell se usa el mismo cliente OpenSSH:

```powershell
ssh -N -L 8000:127.0.0.1:8000 <ARGUMENTOS_SSH_PROPORCIONADOS_POR_LIGHTNING>
```

Mantenga esa terminal abierta. En otra terminal local:

```powershell
curl.exe --fail-with-body --silent --show-error `
  http://127.0.0.1:8000/health
$env:GENIE_WS_URL = "ws://127.0.0.1:8000/ws"
```

Si 8000 está ocupado, verifíquelo y use 8765:

```powershell
Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue
ssh -N -L 8765:127.0.0.1:8000 <ARGUMENTOS_SSH_PROPORCIONADOS_POR_LIGHTNING>
```

Entonces:

```powershell
curl.exe --fail-with-body --silent --show-error `
  http://127.0.0.1:8765/health
$env:GENIE_WS_URL = "ws://127.0.0.1:8765/ws"
```

Registre el comando exacto y el puerto en `connection_info.md`. Si el túnel se
cae, el cliente seguirá abierto y reintentará; restablezca SSH y confirme que al
reconectar el cliente envía `reset` antes de continuar.

## 7. Ejecutar la interfaz local

Con la URL pública exacta o la URL loopback del túnel ya cargada en
`GENIE_WS_URL`:

```powershell
python client_pygame.py `
  --url $env:GENIE_WS_URL
```

En Linux/macOS:

```bash
python client_pygame.py \
  --url "$GENIE_WS_URL"
```

Pygame permanece en el hilo principal a 60 Hz y la red usa otro hilo. Controles:

| Tecla mantenida | Acción |
|---|---:|
| ninguna | 0, no-op |
| derecha | 1, RIGHT |
| izquierda | 2, LEFT |
| arriba o espacio | 3, JUMP |
| derecha + salto | 4, RIGHT + JUMP |
| izquierda + salto | 5, LEFT + JUMP |
| abajo | 6, DOWN |
| R | reset |
| ESC | cerrar |

El HUD muestra GPU, acción, secuencia, inferencia, FPS, action-to-frame,
conexión, acciones sustituidas y frames descartados. La escala 64→512 usa
nearest-neighbor solo para visualización. Un segundo controlador recibe cierre
4409; cierre el GUI antes de ejecutar el benchmark.

Valide la reconexión fuera de la medición base: con el GUI abierto, interrumpa y
restablezca el túnel o la conexión de red, confirme que la ventana sigue
respondiendo, que el contador de reconexiones aumenta y que llega un
`reset_ack` antes de nuevos frames. Durante inferencia lenta, cambie de tecla
varias veces y confirme que “Acciones sustituidas” aumenta y se aplica la más
reciente. No use esta ejecución perturbada como reporte de rendimiento.

## 8. Benchmark remoto T4

Confirme primero que `/health` indica runtime real, contexto no sintético, 25/8,
FP32 y TF32 false. El benchmark usa internamente la secuencia fija
`[1,1,1,4,1,0,2,3,0,1]`. Desde la laptop, sin Pygame conectado:

```powershell
python benchmark_remote.py `
  --url $env:GENIE_WS_URL `
  --frames 100 `
  --out reports\benchmark_remote_T4.json
```

Equivalente Bash:

```bash
python benchmark_remote.py \
  --url "$GENIE_WS_URL" \
  --frames 100 \
  --out reports/benchmark_remote_T4.json
```

Ambas CLIs leen el token de `GENIE_WS_TOKEN`; omitir `--token` evita exponerlo
en el historial y la lista de procesos. Opciones de diagnóstico disponibles:
`--frame-timeout`, `--reset-timeout`, `--http-timeout`, `--max-reconnects`,
`--reconnect-backoff` y `--progress-every`. El benchmark siempre solicita reset
al conectar y después de una reconexión.

`action_to_frame_ms` usa exclusivamente `client_receive_ns - client_sent_ns`
del reloj monotónico de la laptop. No calcula latencia unidireccional mezclando
relojes de dos máquinas. `approximate_overhead_ms` resta la inferencia reportada
por el servidor, pero todavía incluye red, espera de cola, scheduling y
serialización.

La T4 pasa la fase 1 solo si el reporte base recibe 100 frames consecutivos con
cero reconexiones y cero errores WebSocket, no crece una cola,
latest-action-wins funciona en la prueba interactiva, reset/reconexión pasan la
prueba separada, `benchmark_valid=true`, `audit_completeness_issues=[]`, el JSON
se escribe y la configuración sigue intacta. No altere calidad para mejorar sus
cifras.

Guarde también el estado final:

```bash
curl --fail-with-body --silent --show-error \
  http://127.0.0.1:8000/health > reports/health_T4_after.json
```

Antes de abandonar la T4, detenga el servidor para no cargar dos copias del
modelo, archive el log completo y ejecute la comparación de calidad in-process:

```bash
cp logs/server.log reports/server_T4.log
```

Esta herramienta usa un solo `GenieRuntime`: reinicia la misma semilla, hace un
rollout directo, hace otro a través de
`remote_server`/WebSocket/MessagePack y captura además los bytes inmediatamente
antes del envío:

```bash
python compare_quality.py \
  --tokenizer-ckpt checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
  --guided-ckpt checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
  --prime-context prime_context.pt \
  --inference-steps 25 \
  --context-frames 8 \
  --seed 0 \
  --frames 10 \
  --actions 1,1,1,4,1,0,2,3,0,1 \
  --out reports/quality_direct_vs_websocket_T4.json \
  --save-rgb reports/quality_rgb_T4.npz
```

Exija `status: pass`, `exact_bytes: true`, error máximo/medio cero y cero
píxeles diferentes tanto en `direct_vs_server_before_transport` como en
`server_before_send_vs_websocket_received`. Conserve el `.npz` lossless para la
comparación informativa con A100. Si el disco del Studio no es persistente,
descargue ahora los reportes T4 y el `.npz` a la laptop o a almacenamiento
persistente.

## 9. Cambiar de T4 a A100

Antes del cambio confirme que existen:

```bash
test -s reports/git_commit_T4.txt
test -s reports/checkpoints_T4.sha256
test -s reports/environment_T4.txt
test -s reports/nvidia_smi_T4.txt
test -s reports/quality_direct_vs_websocket_T4.json
test -s reports/quality_rgb_T4.npz
```

El JSON del benchmark remoto se creó en la laptop, no en Lightning. Verifíquelo
allí por separado y cópielo a almacenamiento persistente si va a cambiar de
laptop o Studio:

```powershell
if (-not (Test-Path reports\benchmark_remote_T4.json)) {
  throw "Falta reports\benchmark_remote_T4.json"
}
```

Confirme que el servidor quedó detenido después de `compare_quality.py`; si aún
sigue activo, use `tmux attach -t genie-server` y `Ctrl+C`. Cambie el hardware
en el Studio. Tras arrancar la A100, no reutilice por defecto la URL pública ni
el túnel anterior: vuelva a obtenerlos y verificarlos.

En A100:

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate genie_redux
mkdir -p logs reports

# El log T4 ya debe estar archivado en reports/server_T4.log.
test -s reports/server_T4.log
: > logs/server.log

git rev-parse HEAD | tee reports/git_commit_A100.txt
sha256sum \
  checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
  checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
  | tee reports/checkpoints_A100.sha256
sha256sum prime_context.pt | tee reports/prime_context_A100.sha256
python -m pip freeze > reports/environment_A100.txt
{
  nvidia-smi
  nvidia-smi -L
  nvidia-smi -q
} > reports/nvidia_smi_A100.txt

diff -u reports/git_commit_T4.txt reports/git_commit_A100.txt
diff -u reports/checkpoints_T4.sha256 reports/checkpoints_A100.sha256
diff -u reports/prime_context.sha256 reports/prime_context_A100.sha256
sha256sum -c reports/checkpoints_T4.sha256
```

Si faltan checkpoints, vuelva a descargar exactamente los mismos y exija que
sus hashes coincidan. Si aparece MIG, registre el perfil exacto; no describa una
partición como una A100 completa.

Arranque de nuevo con `launch_server.sh`, guarde `/health` y `/config` como
`health_A100.json` y `config_A100.json`, y repita el quality gate. Desde la
laptop con la nueva URL/túnel verificado:

```powershell
python benchmark_remote.py `
  --url $env:GENIE_WS_URL `
  --frames 300 `
  --out reports\benchmark_remote_A100.json
```

No afirme 10 FPS ni interacción aceptable antes de leer el reporte.

En Lightning, antes de detener el servidor A100:

```bash
curl --fail-with-body --silent --show-error \
  http://127.0.0.1:8000/health > reports/health_A100_after.json
```

Después de guardar el estado A100 final, detenga el servidor, archive el log y
ejecute la misma comparación de calidad, usando el `.npz` T4 persistente solo
como baseline cross-GPU:

```bash
cp logs/server.log reports/server_A100.log
```

```bash
python compare_quality.py \
  --tokenizer-ckpt checkpoints/GenieRedux_Tokenizer_CoinRun_100mln_v1.0/model.pt \
  --guided-ckpt checkpoints/GenieRedux_Guided_CoinRun_80mln_v1.0/model.pt \
  --prime-context prime_context.pt \
  --inference-steps 25 \
  --context-frames 8 \
  --seed 0 \
  --frames 10 \
  --actions 1,1,1,4,1,0,2,3,0,1 \
  --out reports/quality_direct_vs_websocket_A100.json \
  --save-rgb reports/quality_rgb_A100.npz \
  --compare-rgb reports/quality_rgb_T4.npz
```

La identidad exacta se exige dentro de cada GPU para directo vs servidor y
pre-send vs recibido. `cross_gpu_received_vs_baseline` se reporta con sus
diferencias, sin exigir identidad T4/A100.

## 10. Generar las comparaciones

Compare T4 y A100 únicamente si commit, hashes, prime context y configuración
coinciden. El resumen debe incluir p50/p95/p99 de inferencia y action-to-frame,
FPS del servidor y cliente, acciones sustituidas, frames descartados,
reconexiones, errores WebSocket, VRAM pico, GPU exacta y estado MIG. Guarde el
resultado en:

```text
reports/comparison_T4_vs_A100.md
```

Genérelo en la laptop con la herramienta incluida:

```powershell
python compare_benchmarks.py `
  --t4 reports\benchmark_remote_T4.json `
  --a100 reports\benchmark_remote_A100.json `
  --out reports\comparison_T4_vs_A100.md
```

Equivalente Bash:

```bash
python compare_benchmarks.py \
  --t4 reports/benchmark_remote_T4.json \
  --a100 reports/benchmark_remote_A100.json \
  --out reports/comparison_T4_vs_A100.md
```

Abra el Markdown y no acepte `Comparación válida: no`: la herramienta comprueba
configuración, hashes de ambos checkpoints, SHA-256 del prime context, commit,
validez y finalización de ambos benchmarks. Los dos JSON individuales y los dos
reportes de `compare_quality.py` siguen siendo la evidencia primaria. No hay
resultados T4/A100 disponibles en este entorno local; los archivos deben
generarse en las GPUs reales.

## 11. Prueba local mock, claramente no GPU

Para repetir únicamente las pruebas automatizadas:

```bash
conda activate genie_redux
python -m pytest -q
```

Para una prueba manual CPU del transporte, nunca de rendimiento:

```bash
export GENIE_WS_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python remote_server.py \
  --mock-model \
  --mock-inference-ms 5 \
  --host 127.0.0.1 \
  --port 8000
```

Compruebe en otra terminal:

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/health \
  | python -m json.tool
```

La respuesta debe decir `runtime: mock`, `benchmark_valid: false`, GPU
`MockModel CPU (NOT A BENCHMARK)` y VRAM 0. No copie cifras mock a los reportes
T4/A100.

## 12. Diagnóstico

| Síntoma | Evidencia y acción |
|---|---|
| CUDA no disponible | `python -c 'import torch; print(torch.cuda.is_available(), torch.version.cuda)'`; confirme entorno y GPU. El launcher aborta. |
| Checkpoint ausente | Revise rutas y `sha256sum`; ejecute `download_checkpoints.py` solo si hace falta. |
| Checkpoint incompatible | Conserve el traceback de `logs/server.log`; confirme rama/commit y estructura `model` del checkpoint. |
| OOM | Guarde traceback y `nvidia-smi`; confirme GPU/MIG y que existe un único proceso. No reduzca calidad. |
| Contexto inválido | Verifique shapes `(1,3,8,64,64)` y `(1,8)`, dtype/rango/acciones y metadata `synthetic`. |
| `/health` local falla | `ss -ltnp | grep ':8000'`, `curl -v http://127.0.0.1:8000/health`, `tail -n 200 logs/server.log`. |
| `/health` público da 404 | Copie de nuevo la URL/prefijo exactos del Port viewer; no adivine `/api/...`. |
| HTTPS funciona, WSS falla | Ejecute el probe, guarde status/headers/error y logs; si no hay 101, use SSH. |
| Token incorrecto | El WS cierra 4401. Cargue el mismo `GENIE_WS_TOKEN`; no lo imprima ni habilite access logs. |
| Segundo cliente | Cierre 4409. Termine Pygame antes del benchmark. |
| Acción fuera de 0–6 | El servidor devuelve `invalid_message`; corrija el emisor, no ignore el error. |
| Timeout/desconexión | Revise latency, proxy, servidor y túnel. El GUI reintenta con backoff y solicita reset al volver. |
| Túnel perdido | Mantenga `ssh -N -L` abierto; reinícielo y repita `/health` antes de continuar. |
| URL equivocada | Debe usar `ws://`/`wss://` y terminar en el `/ws` real, con cualquier prefijo de Lightning. |
| Pygame no abre | Ejecute en la laptop con escritorio, no en Lightning; reinstale `requirements_client.txt`. |
| MIG inesperado | Conserve `nvidia-smi -L/-q` y reporte el perfil exacto; no asuma GPU completa. |
| Calidad cambió | Compare `/config`, commit y hashes. Exija 25/8, FP32, TF32 false, cosine, 1.0 y no compile/mixed precision. |
| Diferencias T4/A100 | Repórtelas; no imponga igualdad bit a bit entre arquitecturas distintas. |

El servidor registra traceback completo; el cliente muestra un error breve y
redacta el token. Nunca sustituya una excepción por `except: pass` ni oculte el
fallo de un benchmark parcial.

## 13. Checklist de cierre

- [ ] `connection_info.md` contiene solo URLs/comandos reales y ningún token.
- [ ] `/health` y `/config` están guardados para cada GPU.
- [ ] `model_load_count=1`, runtime real y contexto no sintético.
- [ ] 25 pasos, 8 frames, FP32, TF32 false, cosine y temperatura 1.0.
- [ ] Commit y hashes T4/A100 coinciden.
- [ ] Se registraron `nvidia-smi`, `-L`, `-q` y el estado/perfil MIG.
- [ ] El proxy público recibió 101/hello o se documentó el túnel SSH real.
- [ ] T4 recibió 100 frames; A100 recibió 300 si estuvo disponible.
- [ ] Reportes contienen latencias, FPS, VRAM, reemplazos, descartes y errores.
- [ ] La comparación directa-vs-servidor se ejecutó en cada GPU y el transporte fue byte-exacto.
- [ ] La recomendación sobre A100 se basa en medición, no en expectativa.
