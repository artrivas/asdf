# Lightning connection record — copy, fill, and rename

Copy this file to `connection_info.md` only after Lightning has assigned the
actual Studio, hardware, port URL, and/or SSH command. Never guess any value in
this record. Do not store `GENIE_WS_TOKEN` here, in screenshots, or in command
output.

## Run identity

- Recorded at (UTC): `<YYYY-MM-DDTHH:MM:SSZ>`
- Operator: `<NAME>`
- Lightning Studio/workspace: `<EXACT DISPLAYED NAME OR ID>`
- Requested accelerator: `<T4 OR A100>`
- Exact `nvidia-smi --query-gpu=name --format=csv,noheader` output: `<COPY OUTPUT>`
- Exact `nvidia-smi -L` output: `<COPY OUTPUT>`
- MIG detected: `<true|false>`
- MIG profile, if present: `<COPY EXACT PROFILE; OTHERWISE n/a>`
- Git commit: `<git rev-parse HEAD>`
- Tokenizer SHA-256: `<SHA256>`
- Guided SHA-256: `<SHA256>`
- Prime-context SHA-256: `<SHA256>`
- Prime context is real CoinRun data: `<true|false>`
- Authentication token: `<NOT RECORDED; HELD ONLY IN GENIE_WS_TOKEN>`

## Connection selected

- Method used: `<Lightning public URL | SSH tunnel>`
- Remote bind address: `<0.0.0.0:8000 FOR PUBLIC | 127.0.0.1:8000 FOR SSH>`
- Server log: `logs/server.log`

## Lightning public URL

Fill this section by copying the values shown by the live Lightning Studio port
panel. A URL from another Studio, hardware session, or previous run is not valid.

- Port exposed: `8000`
- Visibility/auth mode shown by Lightning: `<COPY EXACT VALUE>`
- Exact HTTPS base/port URL displayed by Lightning: `<COPY EXACT URL>`
- Exact health URL that was tested: `<COPY EXACT URL ENDING IN /health>`
- Exact config URL that was tested: `<COPY EXACT URL ENDING IN /config>`
- Exact WebSocket URL that was tested, without token: `<COPY EXACT wss:// URL ENDING IN /ws, INCLUDING ANY REQUIRED PREFIX>`
- Path prefix inserted by Lightning, if any: `<COPY PREFIX OR n/a>`
- `/health` HTTP status: `<STATUS>`
- `/health` response saved at: `<REPORT PATH>`
- WebSocket Upgrade status: `<101 OR FAILURE STATUS>`
- WebSocket response headers saved at: `<REPORT PATH>`
- WebSocket probe result/error saved at: `<REPORT PATH>`
- Relevant Uvicorn log excerpt saved at: `<REPORT PATH>`
- Public URL verified from the presentation laptop: `<yes|no>`

If this route was not used, write `not used` for every result rather than
inventing a host or assuming the usual Lightning URL format.

## SSH tunnel fallback

Copy the SSH command from the live Studio's **Connect / SSH / Remote
connection** control. Keep any user, host, port, identity, proxy, and Lightning
options exactly as supplied. Do not paste private-key contents.

- Exact Lightning SSH command supplied by Studio: `<PASTE COMMAND>`
- Forwarding options inserted immediately after `ssh`: `-N -L <LOCAL_PORT>:127.0.0.1:8000`
- Exact tunnel command executed: `<PASTE FINAL COMMAND>`
- Local port: `<8000 OR 8765>`
- Local health URL: `<http://127.0.0.1:LOCAL_PORT/health>`
- Local WebSocket URL without token: `<ws://127.0.0.1:LOCAL_PORT/ws>`
- Tunnel test result: `<SUCCESS OR EXACT ERROR>`
- Tunnel terminal/log saved at: `<REPORT PATH>`

If this route was not used, mark the section `not used`.

## Verified server configuration

Copy values from the saved `/health` and `/config` responses, not from the
requested hardware label.

- `status`: `<VALUE>`
- `model_loaded`: `<VALUE>`
- `model_load_count`: `<VALUE>`
- `runtime`: `<genie_redux|mock>`
- `benchmark_valid`: `<true|false>`
- `gpu_model`: `<VALUE>`
- `gpu_vram_gb`: `<VALUE>`
- `peak_vram_used_gb`: `<VALUE>`
- `inference_steps`: `<MUST BE 25>`
- `context_frames`: `<MUST BE 8>`
- `precision`: `<MUST BE fp32>`
- `tf32_enabled`: `<MUST BE false>`
- `mask_schedule`: `<MUST BE cosine>`
- `sample_temperature`: `<MUST BE 1.0>`
- `mixed_precision`: `<MUST BE false>`
- `torch_compile`: `<MUST BE false>`
- `prime_context_synthetic`: `<MUST BE false FOR A VALID DEMO/BENCHMARK>`
- `prime_context_sha256`: `<MUST BE 64 HEX AND MATCH T4/A100>`
- `mig_detected`: `<VALUE>`

## Benchmark evidence

- Report file: `<reports/benchmark_remote_T4.json OR reports/benchmark_remote_A100.json>`
- Frames requested/received: `<N/N>`
- `benchmark_valid`: `<MUST BE true FOR REAL T4/A100 RESULTS>`
- `audit_completeness_issues`: `<MUST BE []>`
- Server inference p50/p95/p99 ms: `<VALUES>`
- Client action-to-frame p50/p95/p99 ms: `<VALUES>`
- Sustained server inference FPS: `<VALUE>`
- Observed client FPS: `<VALUE>`
- Actions replaced: `<VALUE>`
- Frames discarded: `<VALUE>`
- Reconnections: `<VALUE>`
- WebSocket errors: `<VALUE>`
- Peak VRAM GiB: `<VALUE>`
- Errors/warnings: `<COPY OR none>`
- Same-GPU direct-vs-server quality report: `<REPORT PATH>`
- Direct-vs-server exact bytes: `<true|false>`
- Pre-send-vs-received exact bytes: `<true|false>`
- Cross-GPU RGB comparison report: `<REPORT PATH OR not run>`
- T4-vs-A100 Markdown: `<reports/comparison_T4_vs_A100.md OR not run>`

## Outcome

- Connection method that worked: `<PUBLIC URL | SSH TUNNEL | NEITHER>`
- T4 transport acceptance passed: `<yes|no|not run>`
- A100 benchmark completed: `<yes|no|not run>`
- A100 interaction judged acceptable after measurement: `<yes|no|not measured>`
- Notes and unresolved errors: `<FACTUAL NOTES>`
