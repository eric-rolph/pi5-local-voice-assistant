# Local Voice Assistant for Raspberry Pi 5

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Raspberry Pi 5](https://img.shields.io/badge/Raspberry%20Pi-5-red.svg)](https://www.raspberrypi.com/)

Offline voice assistant for Raspberry Pi 5 and the Adafruit Voice Bonnet. Speech recognition, LLM inference, and speech synthesis all run on the Pi with no cloud API calls.

## Demo

[![Voice Assistant Demo](https://img.youtube.com/vi/ga9IAmZrm20/maxresdefault.jpg)](https://www.youtube.com/shorts/ga9IAmZrm20)

Watch on [YouTube Shorts](https://www.youtube.com/shorts/ga9IAmZrm20) to see button-triggered queries, spoken responses, and RGB LED feedback on hardware.

## Pipeline and Features

### Speech and Language Pipeline
- **STT**: `onnx-asr` running INT8 quantized `nemo-parakeet-tdt-0.6b-v2` on CPU (7.77x realtime on ARM SBCs, sub-second transcription for short queries).
- **LLM**: Local Ollama inference (`gemma2:2b-instruct-q4_0` by default, with optional `gemma3-fixed:latest` model swapping).
- **TTS**: Piper TTS (default) or KittenTTS, with pre-configured voice mappings for `glados`, `libritts_r`, and `lessac`.
- **Startup greetings**: Time-aware, GLaDOS-style, and randomized greeting pools (`src/greeting_phrases.py`).

### LED Feedback (Adafruit Voice Bonnet)
Drives the 3 RGB DotStar LEDs (`CLK=D6`, `DATA=D5`):
- **Purple wave**: Startup sequence
- **Orange spinner**: Loading models
- **Green flash**: Ready
- **Blue breathing**: Idle (waiting for button press)
- **Cyan**: Listening
- **Blue spinner**: Thinking / generating response
- **Audio waveform**: Real-time amplitude feedback during speech playback

## Hardware Requirements

### Required
- **Raspberry Pi 5** (4 GB RAM minimum, 8 GB recommended)
- **Adafruit Voice Bonnet** (stereo microphones, 3 W stereo amp, 3x RGB DotStar LEDs, push button on `D17`)
- **MicroSD card** 64 GB+ (Class 10 or better)
- **Power supply**: Official Raspberry Pi 5 USB-C (27 W recommended)

### Optional
- **Speaker(s)**: 4-8 ohm speaker connected to the Voice Bonnet
- **Cooling**: Active cooling recommended to avoid thermal throttling during sustained inference

## Installation

### Automated Install

```bash
git clone https://github.com/eric-rolph/pi5-local-voice-assistant.git
cd pi5-local-voice-assistant

chmod +x install.sh
./install.sh
```

`install.sh` installs apt dependencies, creates `voice_ai_env`, installs `requirements.txt`, sets up Ollama and pulls `gemma2:2b-instruct-q4_0`, downloads the GLaDOS Piper voice model, copies `config/secrets.py.example` to `config/secrets.py`, and generates `start_assistant.sh`.

### Manual Installation

<details>
<summary>Expand manual installation steps</summary>

#### 1. System Dependencies

```bash
sudo apt update && sudo apt upgrade -y

sudo apt install -y python3-pip python3-venv python3-dev git portaudio19-dev \
    build-essential cmake libopenblas-dev libasound2-dev libsndfile1 ffmpeg
```

#### 2. Python Environment

```bash
python3 -m venv voice_ai_env
source voice_ai_env/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

#### 3. Ollama LLM Setup

```bash
curl -fsSL https://ollama.com/install.sh | sh

# Default model for Pi 5
ollama pull gemma2:2b-instruct-q4_0

# Optional larger model for model-swap commands
ollama pull gemma3-fixed:latest
```

#### 4. Piper TTS Voice Models

```bash
mkdir -p models/piper
cd models/piper

# Option 1: LibriTTS-R (neutral English voice; set tts.voice: "libritts_r" in config/voice_ai_config.yaml)
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx.json

# Option 2: Lessac (female English voice; set tts.voice: "lessac" in config/voice_ai_config.yaml)
# wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
# wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json

cd ../..
```

> **Note:** `glados.onnx` and `glados.onnx.json` (the default `tts.voice: "glados"` in `config/voice_ai_config.yaml`) are not hosted in `rhasspy/piper-voices` and must be placed in `models/piper/` separately, or switch `tts.voice` in `config/voice_ai_config.yaml` to `libritts_r` or `lessac`.

#### 5. Configuration

```bash
cp config/secrets.py.example config/secrets.py
nano config/secrets.py          # Optional: Wi-Fi or timezone settings
nano config/voice_ai_config.yaml
```

</details>

## Usage

### Running Manually

```bash
source voice_ai_env/bin/activate
python src/voice_ai_assistant.py
```

Or use the launcher created by `install.sh`:

```bash
./start_assistant.sh
```

On startup, the LEDs run a purple wave while initializing, flash green when ready, speak a startup greeting, and switch to blue breathing in idle mode.

### Voice Interaction

1. **Press the button** (`D17`): LEDs turn cyan (listening).
2. **Speak your query**: Records up to `max_record_duration` (default 10 seconds) or until silence/release.
3. **Wait for processing**: STT transcribes the audio, then LEDs show a blue spinner while Ollama generates a response.
4. **Listen**: Speech plays through ALSA (`plughw:0,0`) with live LED waveform output.

### Built-in Voice Commands

- **"Swap model"** / **"Switch model"** / **"Change model"**: Cycle between configured Ollama models.
- **"Check temperature"**: Speak current Raspberry Pi CPU temperature.
- **"Check memory"**: Speak memory usage percentage and available megabytes.

### Running as a systemd Service (Optional)

<details>
<summary>Expand systemd service setup</summary>

Create `/etc/systemd/system/voice-assistant.service`:

```bash
sudo nano /etc/systemd/system/voice-assistant.service
```

```ini
[Unit]
Description=Local Voice Assistant
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/pi5-local-voice-assistant
ExecStart=/home/pi/pi5-local-voice-assistant/voice_ai_env/bin/python /home/pi/pi5-local-voice-assistant/src/voice_ai_assistant.py
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable voice-assistant
sudo systemctl start voice-assistant

sudo systemctl status voice-assistant
journalctl -u voice-assistant -f
```

</details>

## Configuration

### Main Configuration (`config/voice_ai_config.yaml`)

```yaml
llm:
  default_model: "gemma2:2b-instruct-q4_0"
  large_model: "gemma3-fixed:latest"
  system_prompt: "You are a helpful voice assistant. Give very brief answers in 1-2 sentences."
  max_tokens: 500
  temperature: 0.1

tts_engine: "piper"
tts:
  voice: "glados"  # Options: glados, libritts_r, lessac
  speed: 1.0
  volume: 0.8

audio:
  sample_rate: 22050
  max_record_duration: 10

hardware:
  voice_bonnet:
    button_pin: "D17"
    audio_device: "plughw:0,0"
```

### Secrets (`config/secrets.py`)

Copy `config/secrets.py.example` to `config/secrets.py` if you need local credentials or timezone settings. `config/secrets.py` is gitignored and not required for offline operation.

```python
secrets = {
    "ssid": "",        # Optional Wi-Fi
    "password": "",    # Optional Wi-Fi password
    "timezone": "UTC",
}
```

## Measured Latency

Typical response times on a Raspberry Pi 5 (8 GB):

| Stage | Time | Notes |
|---|---|---|
| STT | 0.3-0.8s | INT8 Parakeet-TDT (`onnx-asr`) |
| LLM | 2-5s | Gemma 2 2B Q4_0 via Ollama |
| TTS | 1-2s | Piper TTS |
| **Total** | **3.5-7.5s** | Button release to audio playback |

## Project Structure

```text
pi5-local-voice-assistant/
├── src/
│   ├── voice_ai_assistant.py   # Main loop and Voice Bonnet integration
│   ├── audio_pipeline.py       # Microphone capture, VAD, and ONNX ASR
│   ├── audio_playback.py       # PCM16 normalization, WAV output, ALSA playback
│   ├── llm_pipeline.py         # Prompt formatting, Ollama streaming, model routing
│   ├── tts_manager.py          # Piper and KittenTTS engines
│   ├── led_manager_enhanced.py # DotStar RGB LED animations and waveform
│   ├── voice_commands.py       # Built-in command matching and greeting selection
│   ├── greeting_phrases.py     # Startup greeting pools
│   └── config_loader.py        # YAML config, logging, CPU affinity and thermals
├── config/
│   ├── voice_ai_config.yaml    # Runtime configuration
│   └── secrets.py.example      # Optional credentials template
├── models/
│   └── piper/                  # Downloaded Piper .onnx and .onnx.json files
├── tests/                      # Unit tests (pytest)
├── install.sh                  # Automated Pi setup script
├── requirements.txt
├── SECURITY.md
└── LICENSE
```

## Troubleshooting

<details>
<summary><b>LEDs not working</b></summary>

- Verify DotStar pin mapping (`CLK=D6`, `DATA=D5`).
- Check GPIO/SPI permissions or test with `sudo`.
- Inspect `sudo dmesg | grep spi` for SPI errors.
</details>

<details>
<summary><b>Button not responding</b></summary>

- Confirm the Voice Bonnet button is on `GPIO17` (`D17`) with internal pull-up enabled.
- Inspect pin state with `gpio readall`.
</details>

<details>
<summary><b>No audio output</b></summary>

- Verify speaker wiring on the Voice Bonnet.
- Test ALSA playback directly: `aplay -D plughw:0,0 /usr/share/sounds/alsa/Front_Center.wav`.
- Check device indices with `aplay -l` and mixer levels with `alsamixer`.
</details>

<details>
<summary><b>Slow STT processing</b></summary>

- Confirm `stt.quantization: int8` in `config/voice_ai_config.yaml`.
- Check CPU temperature (`vcgencmd measure_temp`) for thermal throttling.
- Check `pipeline.cpu_affinity` settings in `config/voice_ai_config.yaml`.
</details>

<details>
<summary><b>Ollama connection failed</b></summary>

- Check service state: `systemctl status ollama` (or start with `sudo systemctl start ollama`).
- Verify pulled models: `ollama list`.
- Inspect logs: `journalctl -u ollama -f`.
</details>

## Tests and Security

Run the unit test suite (hardware dependencies are mocked in `tests/`):

```bash
pytest tests/
```

All inference runs on-device with no telemetry or external API calls. See [SECURITY.md](SECURITY.md) for vulnerability reporting.

## License

MIT License. See [LICENSE](LICENSE).
