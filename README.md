# Qwen3 TTS Agent Core

The Python core owns the Qwen model, voice profiles, settings, and synthesis queue. It exposes a public API for speech and a management API over HTTP or HTTPS. The Docker image runs this core.

The [desktop client](https://github.com/Tor-del/Qwen3-TTS-Agent-UI) ships separately. Tagged releases publish a source ZIP to [GitHub Releases](../../releases) and a versioned Linux AMD64 CUDA image to `ghcr.io/tor-del/qwen3-tts-agent-core`.

## Start on Windows

Install CPython 3.13 x64, `uv`, FFmpeg, and an NVIDIA driver. Run these commands from this directory.

```powershell
.\install.ps1
.\start-core.cmd
```

The launcher exposes management on `http://127.0.0.1:8881`. It creates `data/management-key.txt` on first launch and prints its path. To supply another key, set `QWEN3_TTS_ADMIN_KEY` or `QWEN3_TTS_ADMIN_KEY_FILE`. The management and public APIs use different keys. `.\start-core.cmd --model-size 0.6B` selects the smaller official Base model. The default is `Qwen/Qwen3-TTS-12Hz-1.7B-Base`.

For native HTTPS, start the core with a management key and a PEM certificate and private key:

```powershell
$env:QWEN3_TTS_ADMIN_KEY_FILE = 'C:\path\to\admin-key.txt'
.\start-core.cmd --admin-host 0.0.0.0 --admin-tls-cert C:\tls\fullchain.pem --admin-tls-key C:\tls\key.pem
```

In the UI, use the HTTPS URL with the hostname on the certificate. For a private CA, select its PEM certificate under **Trusted CA certificate**. You can also use an HTTPS reverse proxy that forwards the management routes to the core. Use the final URL because management requests do not follow redirects.

On Windows, the core stores settings, the local management key, voices, and logs in `data/` beside the application. `--data-dir` overrides the directory. The saved public API key is protected with Windows DPAPI.

## Public API and management API

| Listener | Routes | Authentication |
| --- | --- | --- |
| Public API, port 8880 by default | `GET /health`, `GET /v1/models`, `GET /v1/audio/voices`, `POST /v1/audio/speech` | Public Bearer key for `/v1/*` |
| Management API, separate listener | `GET /admin/v1/state`, `POST /admin/v1/speech`, voice import and edits, public settings | Separate management Bearer key on every route |

Enable or disable the public listener from the **API** tab. **Copy base URL** supplies the address ending in `/v1` for the OpenAI SDK. **Copy speech URL** supplies the complete endpoint, such as `http://127.0.0.1:8880/v1/audio/speech`. The public model catalog returns `qwen3-tts`. Choose a voice ID from `GET /v1/audio/voices` and pass it with `model: "qwen3-tts"`. The server chooses the model for that voice, using its saved `Compact` setting to select 0.6B for Clone and CustomVoice profiles. The public API accepts `Content-Length` and chunked JSON up to 64 KiB. Errors include a machine-readable `error.code` when available.

`Play preview` sends a request to the management listener. Both listeners submit to the same FIFO synthesis queue. The **Queue** tab shows `Preview` and `API` entries. The default limit is one active request and three waiting. Overflow returns HTTP 429. A disconnected client leaves the queue or stops its current generation at a chunk boundary. Preview works while the public listener is off and can use local voices marked `ApiAvailable=false`.

Select a row in **Queue** and click **Cancel selected** or press **Delete**. Waiting jobs release their slot immediately. Active jobs show **Cancelling** until synthesis stops at a chunk boundary. Requests cancelled before audio headers receive HTTP 409 with `request_cancelled`. An already-started PCM stream ends as interrupted.

Raw `pcm` streams as 24 kHz mono signed 16-bit little-endian at `speed=1`. The `wav` and `mp3` formats return encoded audio after synthesis and allow `speed` from 0.5 to 2.

Existing speech requests can still pass explicit model IDs, including the full Base model ID and these aliases.

| Model ID | Voice and model files |
| --- | --- |
| `qwen3-tts-clone` | Saved clone voice ID. Requires the 1.7B Base snapshot. |
| `qwen3-tts-clone-0.6b` | Saved clone voice ID with Compact enabled. Requires the 0.6B Base snapshot. |
| `qwen3-tts-custom-voice` or `qwen3-tts-custom-voice-0.6b` | Preset such as `Ryan` or saved CustomVoice ID. Requires the corresponding CustomVoice snapshot. |
| `qwen3-tts-voice-design` | Saved VoiceDesign ID, or `voice: "voice-design"` with a description in `instruct`. Requires the 1.7B VoiceDesign snapshot. |

Requests with an explicit Base model may also set `base_model` to either clone ID. A Russian Forge request can pass `language: "Russian"`. Additional snapshots are read from the same local Hugging Face cache on Windows or from the mounted cache in Docker. The core retains its startup Base model and loads one additional model when its first request reaches the queue. Switching additional models may add loading time and requires enough VRAM for both models.

### Language parameter

Use `language: "en"` or `language: "ru"` in API requests. The supported codes are `auto`, `en`, `ru`, `zh`, `ja`, `ko`, `de`, `fr`, `pt`, `es`, and `it`. Missing `language` defaults to `auto`. Existing names such as `English`, `Russian`, and `Auto` still work. Locale variants such as `en-GB`, `ru-RU`, or `zh-Hans-CN` map to their primary language. The locale suffix carries no accent selection. The engine converts codes to the language names accepted by Qwen3-TTS. [Qwen3-TTS documentation](https://github.com/QwenLM/Qwen3-TTS)

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8880/v1", api_key=os.environ["QWEN3_TTS_API_KEY"])
with client.audio.speech.with_streaming_response.create(
    model="qwen3-tts",
    voice="studio-<ID>",
    input="Today is a good day for a walk.",
    response_format="pcm",
    extra_body={"language": "en"},
) as response:
    response.stream_to_file("speech.pcm")
```

Play the file with `ffplay -f s16le -ar 24000 -ac 1 speech.pcm`. For live playback, pipe chunks from the HTTP response into a PCM player or use `measure.py --play`.

Use **Preview output** in the **Voices** tab to choose where **Play preview** plays. **System default** is the initial choice. On Windows it tries the default shared WASAPI output, then the default MME and DirectSound outputs. A device selected by name is saved in the desktop client's preferences. If that device is unavailable when you next preview audio, choose another device or **System default**.

### Management API for other frontends

The core binds management to loopback by default. A future web frontend can use these routes through a trusted same-origin backend. Keep the management key on that backend. The public listener exposes only the public routes.

| Method and path | Request or response |
| --- | --- |
| `GET /admin/v1/state` | Per-model loading status, listener status, voice metadata, settings, public key, queue and core resource metrics |
| `POST /admin/v1/models/download` | Start a download with JSON `{"model":"qwen3-tts-voice-design"}`. Returns HTTP 202. Progress is in `model_statuses`. |
| `GET /admin/v1/logs/{channel}` | Latest entries from `public` or `management`, returned as JSON with a `text` field |
| `DELETE /admin/v1/queue/{number}` | Cancel a waiting or active synthesis request |
| `POST /admin/v1/speech` | Same body as public speech, uses the shared queue |
| `PUT /admin/v1/settings` | JSON with `enabled`, `host`, `port`, and `key` |
| `GET /admin/v1/voices` | Current loaded voice catalog, including private voices and preparation state |
| `POST /admin/v1/voices` | Binary `.q3fv` upload |
| `POST /admin/v1/voices/refresh` | Rescan the voice library and prepare new or changed voices |
| `DELETE /admin/v1/voices/{id}` | Remove the voice from the managed library |
| `PUT /admin/v1/voices/{id}/transcript` | JSON with `transcript` |
| `PUT /admin/v1/voices/{id}/reference` | Binary audio in the voice's existing format |
| `POST /admin/v1/voices/{id}/reload` | Re-read the stored voice |
| `POST /admin/v1/shutdown` | Stop the core |

## Voice library and models

The desktop imports Forge `.q3fv` archives and voice folders with a version 2 `voice.json`. Clone voices also use `sample<Extension>` in a folder or the `audio` ZIP entry. CustomVoice manifests can specify `"Type": "CustomVoice", "Speaker": "Ryan"`. VoiceDesign manifests can specify `"Type": "VoiceDesign", "Instruct": "A calm, low-pitched voice"`. These two types can use an empty `audio` ZIP entry. Audio and manifest limits are 20 MiB and 64 KiB.

Forge v1.9.9 voice synthesis settings are saved as `Language`, `Compact`, and `Speed`, with defaults of `"Auto"`, `false`, and `1`. The API request supplies its own target language and speed. Preview uses the selected language and streams at speed 1.

**Refresh voices** rereads the core's library. **Delete voice** removes the core's imported copy after confirmation. The original source archive or folder is independent from that copy. The public `GET /v1/audio/voices` lists ready voices marked for public use. Use the management catalog to see private voices and voices still being prepared.

The **Voices** tab groups import and refresh in **Voice library**, editing controls in **Selected voice**, and text, language and playback controls in **Preview**.

On Windows, all model families use the current user's local Hugging Face cache by default, usually `%USERPROFILE%\.cache\huggingface\hub`. Set `HF_HUB_CACHE` or `HF_HOME` before starting the core to use another cache. `--model-dir` (or `QWEN3_TTS_MODEL_DIR`) can explicitly point the startup Base model at a complete snapshot including `speech_tokenizer/`. Model loading and probing use offline lookup. In **Monitoring → Models**, select a missing model and click **Download** to fetch its required files from Hugging Face. The core processes one download at a time and shows progress in bytes. If the startup Base model was missing, the core initializes it after the download. Other models load on their first synthesis request.

## Docker

The core runs in a Linux CUDA image. For Docker Desktop on Windows, use the WSL 2 backend with GPU support. Linux hosts use the NVIDIA Container Toolkit. Compose requests one GPU. [Docker Desktop GPU support](https://docs.docker.com/desktop/features/gpu/) · [Compose GPU support](https://docs.docker.com/compose/how-tos/gpu-support/)

Set the host cache and voice directory in PowerShell. This example mounts the local core's voice library.

```powershell
$env:HF_CACHE_DIR = ( .\.venv\Scripts\python.exe -c 'from huggingface_hub.constants import HF_HUB_CACHE; print(HF_HUB_CACHE)' )
$env:VOICES_DIR = Join-Path $PWD 'data\voices'
New-Item -ItemType Directory -Force -Path $env:HF_CACHE_DIR, $env:VOICES_DIR | Out-Null
if (!(Test-Path -LiteralPath 'api-key.txt')) {
    .\.venv\Scripts\python.exe -c "from pathlib import Path; import secrets; Path('api-key.txt').write_text(secrets.token_urlsafe(32), encoding='ascii')"
}
docker compose up --build -d
```

`VOICES_DIR` and `HF_CACHE_DIR` are read-only bind mounts. The core checks the mounted Hugging Face cache at `/models/hub` first, then the writable cache at `/models/downloads`. Compose persists downloads in the `tts-model-downloads` volume. Set `QWEN3_TTS_DOWNLOAD_CACHE` to choose another writable cache. The container scans `.q3fv` files and Forge voice folders at startup. The public HTTP port defaults to host `127.0.0.1:8880`. `API_BIND`, `API_PORT`, `API_KEY_FILE`, and `MODEL_SIZE` configure the deployment. If you override `TTS_UID` and `TTS_GID`, ensure that user can read the host files and write to the log and download volumes. If a Windows cache's NTFS symlinks are unreadable in the container, generate a file-level override with `.\.venv\Scripts\python.exe docker_model_mounts.py --model-size 1.7B`.

To enable Docker management and use **Download** from the desktop, create a separate management key file and add the Compose override when starting the container:

```powershell
if (!(Test-Path -LiteralPath 'management-key.txt')) {
    .\.venv\Scripts\python.exe -c "from pathlib import Path; import secrets; Path('management-key.txt').write_text(secrets.token_urlsafe(32), encoding='ascii')"
}
docker compose -f compose.yaml -f compose.management.yaml up --build -d
```

Connect the desktop to `http://127.0.0.1:8881` with that management key. `ADMIN_KEY_FILE`, `ADMIN_BIND`, and `ADMIN_PORT` override the file and published endpoint. With management enabled, the core remains accessible even if its startup model is missing. Update mounted voice files on the host and use **Refresh voices** to rescan them.

If you also generated `compose.models.local.json` for NTFS cache links, place it before `compose.management.yaml` in the Compose command.

## Monitoring and logs

The desktop **Monitoring** tab shows model status, core process CPU, resident memory (RSS) and thread count alongside system CPU and RAM visible to the core. **Loaded** means the model is resident. **Cached** means its files are available for loading. The core process CPU can exceed 100% when it uses more than one logical CPU. If available, the tab shows NVIDIA GPU utilization and total device VRAM usage. PyTorch allocated and reserved VRAM are shown separately for the core process once CUDA initializes.

`public-api.log` and `management-api.log` each record requests with timestamps, routes, HTTP status, duration, and response size. Speech requests also include the queue number and time to first PCM when available. The access logs omit Bearer keys, query strings, and request bodies. Successful recurring management state polls are omitted at the default logging level. Each file rotates at 5 MiB and retains three backups. Startup and model messages go to `app.log`. Use the log selector in **Monitoring** for the latest entries.

On Windows the logs default to the core data directory. Use `--log-dir` or `QWEN3_TTS_LOG_DIR` to set another location. Compose persists logs in the `tts-logs` volume mounted at `/logs`. When overriding the container UID and GID, make the selected log location writable by that user.

## Checks and measurements

Run `.\.venv\Scripts\python.exe -m unittest -v`. For a model and HTTP probe, use `python app.py --probe --archive path/to/voice.q3fv --data-dir .local-test --language en`. Use `--probe-runs`, `--probe-parallel` and `--compare-chunks` to compare latency. The desktop project provides playback benchmarking with `measure.py --play`. DAC timing estimates device delivery and requires a separate acoustic measurement for time to actual audible sound.

The Windows desktop integration check launched a separate 0.6B CUDA core with the public listener off, imported a reference voice, and received PCM from a Tkinter preview that appeared in the Queue tab. The FIFO regression test holds a preview active while an external request waits behind it. A Linux container smoke test covered both HTTP listeners and independent credentials using a test generator.

Earlier Windows RTX 5080 tests with the official models gave a first complete 15,360-byte PCM chunk in 299 ms with 1.7B Base and in 216 ms with 0.6B Base, each in a single request. A Russian request submitted behind the English 1.7B request took 5.9 s including queue wait. These are sample measurements from the public HTTP listener.

The earlier fine-tuned checkpoint comparison below is historical. It used the same Windows machine with a Ryzen 9 5900X, RTX 5080, Python 3.13, Torch 2.10.0+cu128, and FFmpeg 9.1.

| Frames per chunk | Parallel requests | Samples | First full chunk p50 / p95, ms | Device delivery p50 / p95, ms |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 3 | 382 / 401 | 465 / 487 |
| 4 | 3 | 6 | 14,948 / 20,378 | — |
| 8 | 1 | 3 | 346 / 369 | — |
| 8 | 3 | 6 | 15,238 / 16,326 | — |

Prior Docker checks verified Compose, GPU visibility and read-only mounts from Linux, and the HTTP service with a test PCM generator. The full CUDA image build was stopped while downloading PyTorch dependencies at a low CDN transfer rate. Native Windows provided the real streaming synthesis verification.
