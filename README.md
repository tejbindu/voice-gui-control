# Voice-driven GUI grounding on a Jetson

This project evaluates a local voice-to-coordinate system for desktop interfaces. A workstation records a short spoken command and transcribes it with faster-whisper tiny.en running on the central processing unit (CPU) in INT8 arithmetic. The client captures one screenshot and sends that image with the transcript in one HTTP `POST /ground` request. A Jetson runs the full-depth, half-precision (FP16) GUI-Actor 2B model, using a fixed 25% visual-token budget and an adapted checkpoint. The service returns a normalized click coordinate. On the workstation, the client previews the proposed point by default; the optional `--apply` flag allows one guarded local click.

The scope is grounding accuracy and response time, not verified task completion. The click guard checks the active X11 window and screen geometry again before injection, can constrain a click to an allowed pixel box, and supports dry-run and timing-only modes. A successful click acknowledgment only means that the input tool issued the click; it does not show that the application performed the intended action.

## System design

The client entry point is [`voice_control.voice_app`](voice_control/voice_app.py). It accepts a microphone recording, a local 16 kHz mono PCM16 WAV file, or text for a diagnostic request. In the publication configuration, recognition happens on the workstation and only the transcript and screenshot are sent to the grounding service. The service entry point is [`voice_control.service`](voice_control/service.py); it validates one image-plus-command request, invokes the selected model adapter, and returns a normalized coordinate. The active deployment settings are in [`configs/grounding-service.json`](configs/grounding-service.json). The Jetson service binds to loopback in the example below, so the workstation reaches it through an SSH port forward.

The model begins with the pinned, uncompressed GUI-Actor 2B Qwen2-VL checkpoint. At the native 1280 × 720 input size, its patch grid forms 1,196 merge groups. The fixed selector retains 299 groups (about 25%). It scores screenshot texture without using the command, assigns deterministic quotas across an 8 × 5 grid of sectors, and uses a stable tie-break. It gathers selected image embeddings before the first vision transformer block while gathering their original rotary positions. The language-side positions also retain the selected groups' original grid indices. Thus the selector removes visual computation without renumbering retained image positions. The point decoder expands scores onto the original grid before mapping the result to normalized screen coordinates. See [`grounding/token_pruning_forward.py`](grounding/token_pruning_forward.py) and [`voice_control/token_pruned_actor.py`](voice_control/token_pruned_actor.py).

The adapted checkpoint updates the final vision block and native pointer head using target-box labels. The matched supervision comparison held the student architecture fixed and compared labels, teacher-final-click supervision, and teacher spatial-score supervision. Labels improved the 25% student by eight hits over the unadapted student on the 94-case Ubuntu development set. Adding teacher clicks made no difference to that score; adding teacher spatial scores reduced it by eight hits. The teacher remained frozen. This result does not support a claim that spatial distillation recovered accuracy in this experiment.

## Reported results

The table summarizes the final paper's results. Grounding latency, prepared-input voice-to-coordinate latency, and application effects have different boundaries and are reported separately.

| Evaluation | Result | Interpretation |
| --- | --- | --- |
| Ubuntu Desktop v2 development accuracy, 94 requests | Dense GUI-Actor: 91/94. At 25% retention: 90/94 total and 87/91 of dense-correct targets. | Development comparison; the target was to retain at least 90% of dense-correct clicks. |
| Fixed-budget Jetson grounding, 55 requests per budget | Warm p95: 20% = 1,087.1 ms; 25% = 1,247.8 ms; 30% = 1,444.5 ms. | The 25% budget was the fastest tested point meeting the dense-correct retention target. This is grounding-only latency. |
| Matched supervision, same 94 development requests | Unadapted 25% student: 82/94. Labels only: 90/94. Labels plus teacher click: 90/94. Teacher click plus spatial scores: 82/94. | Matched training comparison; the three trained arms used the same student setup and were evaluated at 25%. |
| ScreenSpot-v2 Desktop external comparison, 334 requests | Released dense GUI-Actor: 283/334 (84.7%); adapted 25% GUI-Actor: 162/334 (48.5%). | External transfer evaluation; the Ubuntu adaptation did not transfer well to this public benchmark. |
| Prepared-input voice-to-coordinate replay, 24 requests per arm | PC Whisper: p50 1,722.0 ms, p95 1,918.6 ms, 23/24 below 2 s. Jetson Whisper: p50 2,355.2 ms, p95 2,455.9 ms, 0/24 below 2 s. | Three prerecorded Firefox commands, nine warmups, and 24 timed dry runs. Timing starts when WAV and screenshot bytes are ready and ends at the validated coordinate response. It excludes microphone capture, screenshot capture, and click execution. |
| Earlier quantization provenance | FP16 p95 4.991 s and four-bit NormalFloat (NF4) p95 5.182 s over 120 requests; a separate eight-request INT8 pilot measured 5.862 s p95. | Historical comparison under earlier protocols. The INT8 pilot is not matched to the 120-request comparison. |

The accuracy data are development evidence, not a locked test result. Grounding p95 includes the Jetson request path through point decoding and output validation. Voice-to-coordinate p95 includes local transcription, request construction and transport, and response validation for already prepared inputs. Neither timing measures whether a click caused the desired application effect. The paper source and detailed run artifacts are maintained locally with the course submission; they are not part of this public code checkout.

## Repository layout

- [`voice_control/`](voice_control/) contains the HTTP client and service, local Whisper integration, model loading, fixed-budget adapter, and guarded GNOME click execution.
- [`grounding/`](grounding/) contains the GUI-Actor adapter, position-preserving token-pruned forward path, spatial-distillation implementation, and retained final evaluation code.
- [`student_models/`](student_models/) contains the student training and evaluation components used by retained reproduction tools.
- [`scripts/replay_jetson_voice_benchmark.py`](scripts/replay_jetson_voice_benchmark.py) replays prepared audio and screenshot pairs for latency evaluation. It does not capture a desktop or click.
- [`tests/`](tests/) contains CPU tests for the client, service, click guards, deployment configuration, and replay runner.
- [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) define the workstation package and locked speech dependencies.

## Requirements and setup

### Workstation

Use Linux with an active Ubuntu GNOME Xorg session. The local click client requires `DISPLAY`, `XDG_SESSION_TYPE=x11`, and `xdotool`; microphone capture requires ALSA's `arecord` command. Install the desktop tools on Ubuntu with:

~~~sh
sudo apt install xdotool alsa-utils
~~~

Python 3.10 or newer is supported. The locked workstation speech packages are faster-whisper 1.2.1, CTranslate2 4.9.2, tokenizers 0.21.4, PyAV 17.1.0, and sentencepiece 0.2.3. Create the project environment from the repository root with [uv](https://docs.astral.sh/uv/):

~~~sh
uv sync --extra speech
~~~

The speech model is an external asset. Download the pinned Systran tiny.en snapshot during setup, then run the application with network access disabled as shown below. The model snapshot revision is `0d3d19a32d3338f10357c0889762bd8d64bbdeba`; its `model.bin` SHA-256 is `1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a`.

~~~sh
uv run python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="Systran/faster-whisper-tiny.en", revision="0d3d19a32d3338f10357c0889762bd8d64bbdeba", cache_dir="~/models/whisper-cache")'
~~~

Set the local snapshot path for later commands:

~~~sh
export WHISPER_MODEL_DIR="$HOME/models/whisper-cache/models--Systran--faster-whisper-tiny.en/snapshots/0d3d19a32d3338f10357c0889762bd8d64bbdeba"
~~~

The client requires a 1280 × 720 desktop for results comparable to the paper. It records microphone input as mono 16 kHz PCM16. Recorded audio and screenshots remain local to the client except for the single request sent to the configured grounding endpoint.

### Jetson grounding host

The service requires an NVIDIA Jetson runtime compatible with the pinned PyTorch and CUDA stack. The final deployment was checked with Python 3.10.12, PyTorch 2.3.0, CUDA 12.2, Transformers 4.51.3, qwen-vl-utils 0.0.8, and Pillow 12.3.0. These are runtime observations, not a portable JetPack installer: JetPack and NVIDIA's platform-specific PyTorch build must be selected for the target Jetson release. This repository does not provision the Jetson operating system or GPU runtime.

The base model, GUI-Actor source checkout, and adapted checkpoint are not shipped. The configuration pins GUI-Actor model revision `8f87b366d004425a9823502553e2097c71116ece`, source revision `23f27214d5043bc79dce3523af030364aadc4a0e`, and expected base-weight and config hashes. Obtain assets from the [GUI-Actor model repository](https://huggingface.co/microsoft/GUI-Actor-2B-Qwen2-VL/tree/8f87b366d004425a9823502553e2097c71116ece) and [upstream source at the pinned revision](https://github.com/microsoft/GUI-Actor/tree/23f27214d5043bc79dce3523af030364aadc4a0e), and stage them under the host-local paths shown below. Generate and use the private config described there instead of relying on the checked-in machine-specific path values. The service is deliberately configured for local files only; download and verify assets before starting it.

Prepare a target-compatible Jetson Python environment that includes the service dependencies and huggingface_hub. Set the interpreter explicitly to that environment and choose a host-local asset directory. The example below stores private assets under the current user's home directory; change the root if needed.

~~~sh
export VOICE_ASSETS_DIR="$HOME/voice-grounding-assets"
export ACTOR_PYTHON="/absolute/path/to/target-compatible/python"
export GUI_ACTOR_SOURCE="$VOICE_ASSETS_DIR/source/GUI-Actor"
export MODEL_CACHE="$VOICE_ASSETS_DIR/model-cache"
export ADAPTER_PATH="$VOICE_ASSETS_DIR/checkpoints/gui-actor-fixed25-adapted-epoch-3.pt"
export SERVICE_CONFIG="$VOICE_ASSETS_DIR/config/grounding-service.json"
mkdir -p "$VOICE_ASSETS_DIR/source" "$VOICE_ASSETS_DIR/checkpoints" "$VOICE_ASSETS_DIR/config"
git clone https://github.com/microsoft/GUI-Actor.git "$GUI_ACTOR_SOURCE"
git -C "$GUI_ACTOR_SOURCE" checkout --detach 23f27214d5043bc79dce3523af030364aadc4a0e
"$ACTOR_PYTHON" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id="microsoft/GUI-Actor-2B-Qwen2-VL", revision="8f87b366d004425a9823502553e2097c71116ece", cache_dir=sys.argv[1])' "$MODEL_CACHE"
~~~

Supply the adapted checkpoint from an authorized project copy. Set ADAPTED_CHECKPOINT_SOURCE to that local input path, then install and verify the canonical bytes:

~~~sh
if [ -z "$ADAPTED_CHECKPOINT_SOURCE" ]; then
  echo "Set ADAPTED_CHECKPOINT_SOURCE to the authorized local adapter file" >&2
  exit 2
fi
install -D -- "$ADAPTED_CHECKPOINT_SOURCE" "$ADAPTER_PATH"
printf '%s  %s\n' \
  '98ab7474a275b40809edcb027a1aa3ed7bfadad6e70fedbbb6a03a997400175a' \
  "$ADAPTER_PATH" | sha256sum -c -
~~~

Create a private runtime config by copying the checked-in config and changing only its three host-local path values. This standard-library command leaves pinned revisions, checksums, selector, precision, and model behavior unchanged. It writes the config outside the repository:

~~~sh
python3 - configs/grounding-service.json "$SERVICE_CONFIG" "$MODEL_CACHE" "$GUI_ACTOR_SOURCE" "$ADAPTER_PATH" <<'PY'
import json
import sys
from pathlib import Path

source, destination, cache, checkout, checkpoint = sys.argv[1:]
config = json.loads(Path(source).read_text())
config["model_cache"] = str(Path(cache).expanduser().resolve())
config["gui_actor_source"]["checkout_path"] = str(Path(checkout).expanduser().resolve())
config["models"]["actor-fixed25-adapted"]["adaptation_checkpoint"] = str(
    Path(checkpoint).expanduser().resolve()
)
Path(destination).expanduser().resolve().write_text(json.dumps(config, indent=2) + "\n")
PY
~~~

The adapted checkpoint is not shipped with this repository. The adapted variant requires the exact file whose SHA-256 is shown above; do not replace it with another adapter. The actor-fixed25-original variant can be used after staging the pinned base assets without an adapter, but it is an unadapted comparison and does not reproduce the reported adapted results.

Before starting the service, confirm the source checkout is clean at the pinned revision and the cached model weight and config files match the SHA-256 values in the generated config. Normal service startup uses local files only and does not download model assets.

The adapted checkpoint identity is independent of its host-local filename. After generating the private config, start the adapted service from the repository root on the Jetson:

~~~sh
export PYTHONPATH="$PWD"
"$ACTOR_PYTHON" -m voice_control.service \
  --config "$SERVICE_CONFIG" \
  --variant actor-fixed25-adapted \
  --bind 127.0.0.1 --port 8123 --single-worker
~~~

For an unadapted fixed-budget service, change only the variant to `actor-fixed25-original` after ensuring the path values and pinned base assets are valid. A healthy service responds to `GET /healthz` on its loopback interface.

## Run the workstation client

Create an SSH tunnel from the workstation to the Jetson. Replace the example account and host with the site's authorized SSH destination; this README contains no lab host or credentials.

~~~sh
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18123:127.0.0.1:8123 USER@JETSON_HOST
~~~

In another terminal on the workstation, record four seconds and preview the coordinate. Without `--apply`, the client does not issue a click.

~~~sh
uv run python -m voice_control.voice_app \
  --record-seconds 4 \
  --speech-backend local-whisper \
  --speech-model-dir "$WHISPER_MODEL_DIR" \
  --speech-threads 2 \
  --ground-url http://127.0.0.1:18123
~~~

To explicitly allow one guarded click, append `--apply`. To record timings without click planning or injection, append `--timing-only`. A text-only diagnostic uses `--text "open settings"`; a prerecorded WAV uses `--audio /path/to/command.wav` and the same local Whisper flags. The application checks the screenshot, returned request identity, and coordinate before presenting a click plan. `--allowed-box X0 Y0 X1 Y1` can further constrain the point to a half-open pixel region. The client only injects a left click; it does not execute arbitrary shell commands or keyboard input.

## Tests and reproduction limits

Run the retained CPU suite from the repository root:

~~~sh
PYTHONPATH=. uv run python -m unittest discover -s tests -v
~~~

The tests use synthetic inputs and stubs; they do not require model weights, a microphone, an X11 desktop, or a Jetson. For command-line help, run `uv run python -m voice_control.voice_app --help`, `uv run python -m voice_control.service --help`, and `uv run python scripts/replay_jetson_voice_benchmark.py --help`.

The replay runner accepts explicit `--pair TASK_ID WAV PNG` arguments and can reproduce the timing protocol when the exact external audio, screenshot, model, and runtime assets are available. For the published PC Whisper arm, it uses `--mode pc-whisper`, three warmups, and eight repeats for each of three prerecorded commands. The runner records completed request latency independently of click accuracy and does not execute clicks. The 94-case development accuracy comparison, 55-request Jetson budget replay, and 334-case ScreenSpot-v2 Desktop evaluation likewise require their original input manifests and model assets, which are not included in this code checkout. The official benchmark is available at [ScreenSpot-v2, pinned dataset revision](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c). Reproduction also requires observing the paper's preprocessing, split, and timing boundaries; running a similarly named command on different inputs is not a reproduction.

Once the prepared inputs are available locally, the PC Whisper timing arm can be run with a new output directory. Replace the three example input paths with the exact WAV and PNG pairs, and choose a unique run identifier:

~~~sh
export RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
uv run python scripts/replay_jetson_voice_benchmark.py \
  --mode pc-whisper \
  --speech-model-dir "$WHISPER_MODEL_DIR" --speech-threads 2 \
  --ground-url http://127.0.0.1:18123 \
  --arm-id pc-whisper-int8 \
  --output-dir "runs/reproduction/$RUN_ID/pc-whisper-int8" \
  --warmups 3 --repeats 8 \
  --pair FF-01 /data/FF-01.wav /data/FF-01.png \
  --pair FF-02 /data/FF-02.wav /data/FF-02.png \
  --pair FF-03 /data/FF-03.wav /data/FF-03.png
~~~

The output directory must be empty or not yet exist. The three audio/screenshot pairs should follow the paper's frozen order and identities; substitute arbitrary local files only for a smoke check, not to claim reproduction of the reported result. Use `--prepare-only` to write input identities without making requests. The HTTP service must already be reachable through the forwarded port for a timed replay.

This checkout intentionally contains maintained code and package metadata only. The publication paper, generated figures, raw media, benchmark manifests, run records, and model weights are kept outside the tracked tree. The adapted-checkpoint SHA above identifies the exact result asset, but the asset must be obtained from the project owners through an authorized channel before the adapted run can be reproduced.
