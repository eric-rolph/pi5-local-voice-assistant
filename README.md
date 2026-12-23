# Local Voice Assistant for Raspberry Pi 5

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11, 3.12 or 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![Raspberry Pi 5](https://img.shields.io/badge/Raspberry%20Pi-5-red.svg)](https://www.raspberrypi.com/)

An offline voice assistant for the Raspberry Pi 5 and the Adafruit Voice Bonnet. Hold the button, ask a question, and it answers out loud. Speech recognition, the language model and speech synthesis all run on the Pi, with no cloud API calls and no API key.

## Demo

[![Voice Assistant Demo](https://img.youtube.com/vi/ga9IAmZrm20/maxresdefault.jpg)](https://www.youtube.com/shorts/ga9IAmZrm20)

Watch it on [YouTube Shorts](https://www.youtube.com/shorts/ga9IAmZrm20) to see button-triggered questions, spoken answers and the RGB lights on real hardware.

> [!NOTE]
> **You need internet to install it and for the first start,** which downloads the speech model (about 650 MB). After that it works offline. When the Pi is online, the model library still checks Hugging Face for a newer model at each start.
>
> **Your questions are saved as text on the Pi,** in `logs/voice_ai.log`. The audio recording is deleted once it has been turned into text.

## Hardware requirements

| Part | Details |
| --- | --- |
| **Raspberry Pi 5** | 4 GB RAM minimum, 8 GB recommended |
| **Adafruit Voice Bonnet** | Two microphones, two 1 W speaker outputs, three RGB lights and a push button |
| **Speaker** | 4-8 ohm, plugged into the bonnet. Optional, because the bonnet also has a headphone jack |
| **MicroSD card** | 64 GB or more, Class 10 or better |
| **Power supply** | The official Raspberry Pi 5 USB-C supply, 27 W recommended |
| **Cooling** | Optional. Active cooling is recommended, so that long answers don't overheat and slow the Pi |

### Wiring

With the Pi unplugged, press the bonnet onto the Pi's GPIO header. There is nothing else to wire except the speaker. The program uses these pins:

| Part of the bonnet | Pin |
| --- | --- |
| **Button** | `D17` (GPIO17) |
| **Lights, clock** | `D6` (GPIO6) |
| **Lights, data** | `D5` (GPIO5) |

## Installation

> [!NOTE]
> Last checked on 23 December 2026 with a full install on a 16 GB Pi 5, 64-bit Raspberry Pi OS (Debian 12) and Python 3.11. If the installer stops, the reason is in `install.log`.

### Before you start

1. Turn on the bonnet's sound driver, which current Raspberry Pi OS already includes: add `dtoverlay=wm8960-soundcard` to `/boot/firmware/config.txt` and restart. If the card doesn't appear, follow Adafruit's [audio setup guide](https://learn.adafruit.com/adafruit-voice-bonnet/audio-setup).
2. Run `aplay -l` and note the bonnet's card number. If it isn't 0, change `plughw:0,0` in `config/voice_ai_config.yaml` to match. Card 3 is `plughw:3,0`.
3. Check that `python3 --version` shows 3.11, 3.12 or 3.13. The pinned packages were checked for those versions only.

### Automated install

```bash
git clone https://github.com/eric-rolph/pi5-local-voice-assistant.git
cd pi5-local-voice-assistant

chmod +x install.sh
./install.sh
```

`install.sh` installs the system packages, creates `voice_ai_env`, installs `requirements.txt`, sets up Ollama (which runs the language model) and pulls `gemma2:2b-instruct-q4_0`, downloads the LibriTTS-R voice for Piper (which does the speaking), copies `config/secrets.py.example` to `config/secrets.py`, and generates `start_assistant.sh`.

### Manual installation

<details>
<summary>Expand manual installation steps</summary>

#### 1. System packages

```bash
sudo apt update && sudo apt upgrade -y

sudo apt install -y python3-pip python3-venv python3-dev git portaudio19-dev \
    build-essential cmake libopenblas-dev libasound2-dev libsndfile1 ffmpeg \
    swig liblgpio-dev
```

#### 2. Python environment

```bash
python3 -m venv voice_ai_env
source voice_ai_env/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

#### 3. Ollama and the language model

```bash
curl -fsSL https://ollama.com/install.sh | sh

# Default model for Pi 5
ollama pull gemma2:2b-instruct-q4_0
```

To use the "swap model" voice command, pull a second model from the [Ollama library](https://ollama.com/library). The `gemma3-fixed` name in the config file is not in that library.

#### 4. A Piper voice

```bash
mkdir -p models/piper
cd models/piper

# Option 1: LibriTTS-R (neutral English voice, the default)
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx.json

# Option 2: Lessac (female English voice; set tts.voice: "lessac" in config/voice_ai_config.yaml)
# wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
# wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json

cd ../..
```

There is no official download for a GLaDOS voice, so the installer skips it. The [voice guide](models/piper/README.md) explains how to add your own files.

#### 5. Settings

```bash
nano config/voice_ai_config.yaml
```

</details>

## Usage

### Start it

```bash
source voice_ai_env/bin/activate
python src/voice_ai_assistant.py
```

If `install.sh` finished, you can use its launcher instead:

```bash
./start_assistant.sh
```

The lights run a purple wave while it starts and flash green when it is ready. It speaks a greeting, then the lights breathe blue while it waits.

### Ask a question

1. **Hold the button.** The lights turn cyan.
2. **Speak, then let go.** It also stops recording after about 2 seconds of silence, or after 10 seconds.
3. **Wait.** The lights show a blue spinner while it works out an answer.
4. **Listen.** The lights follow the sound. Press the button to interrupt.

| Lights | What it is doing |
| --- | --- |
| **Purple wave** | Starting |
| **Orange spinner** | Loading models |
| **Green flash** | Ready |
| **Blue breathing** | Waiting for the button |
| **Cyan** | Listening |
| **Blue spinner** | Thinking |
| **Moving with the sound** | Speaking |

### Built-in voice commands

- **"Swap model"**, **"switch model"** or **"change model"**: moves to the next model installed in Ollama
- **"Check temperature"**: says the Pi's CPU temperature
- **"Check memory"**: says how much memory is used and how many megabytes are free

### Start it automatically with systemd (optional)

<details>
<summary>Expand systemd service setup</summary>

Create the service file. Change `pi` and the paths if your username or folder is different.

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

## Troubleshooting

| Problem | What to try |
| --- | --- |
| **The installer stops** | Read the end of `install.log` for the reason |
| **`Voice model not found`** | Put that voice's two files in `models/piper/`, or change `tts.voice` to a voice you have |
| **The first start fails** | Check the internet connection. It has to download the speech model once |
| **No sound** | Check the speaker plug, the volume in `alsamixer`, and the card number with `aplay -l`. Then switch on the outputs and try the sound test, both below |
| **It doesn't hear you** | Check the bonnet's on/off switch, which turns its audio off. The program records from the system's default microphone |
| **The button does nothing** | Check that the bonnet is pressed fully onto the header. `pinctrl get 17` shows the button's pin |
| **The lights stay off** | Check that your user is allowed to use GPIO, or test once with `sudo` |
| **Slow answers** | Say "check temperature", or run `vcgencmd measure_temp`. A hot Pi slows down |
| **Ollama connection failed** | Start it with the commands below |

The outputs of the bonnet's sound chip can start switched off. Turn them on with your own card number in place of the 2, then save the setting:

```bash
amixer -c 2 sset 'Left Output Mixer PCM' on
amixer -c 2 sset 'Right Output Mixer PCM' on
sudo alsactl store
```

Test the sound. Use your own card number in place of the first 0:

```bash
aplay -D plughw:0,0 /usr/share/sounds/alsa/Front_Center.wav
```

Check Ollama, start it, list its models and follow its log:

```bash
systemctl status ollama
sudo systemctl start ollama
ollama list
journalctl -u ollama -f
```

## Configuration

Settings are in `config/voice_ai_config.yaml`. These are the ones you are most likely to change:

```yaml
llm:
  default_model: "gemma2:2b-instruct-q4_0"
  system_prompt: "You are a helpful voice assistant. Give very brief answers in 1-2 sentences."
  max_tokens: 500
  temperature: 0.1

tts_engine: "piper"  # Or kittentts, which needs an extra install (see below)
tts:
  voice: "libritts_r"  # Options: libritts_r, lessac, glados (your own files)

audio:
  sample_rate: 22050
  max_record_duration: 10

hardware:
  voice_bonnet:
    button_pin: "D17"
    audio_device: "plughw:0,0"
```

The program doesn't read every key in that file yet. Changing `tts.speed`, `tts.volume`, `stt.quantization`, `pipeline.cpu_affinity` or `llm.large_model` has no effect.

### Use KittenTTS instead of Piper

KittenTTS is optional and needs Python 3.11 or 3.12. It brings in PyTorch, so it is a much larger install. In the project folder:

```bash
source voice_ai_env/bin/activate
pip install -r requirements-kittentts.txt
```

Then set `tts_engine: "kittentts"` in `config/voice_ai_config.yaml`.

### Passwords and keys

You don't need any. Set up Wi-Fi in Raspberry Pi OS, not here. The template `config/secrets.py.example` has places for Wi-Fi and timezone details, but the program doesn't read them. If you make a `config/secrets.py`, Git ignores it. Never commit it.

## Measured latency

Typical response times on a Raspberry Pi 5 (8 GB):

| Stage | Time | Notes |
|---|---|---|
| STT | 0.3-0.8s | INT8 Parakeet-TDT (`onnx-asr`) |
| LLM | 2-5s | Gemma 2 2B Q4_0 via Ollama |
| TTS | 1-2s | Piper TTS |
| **Total** | **3.5-7.5s** | Button release to audio playback |

## How it works

- **Speech to text:** `onnx-asr` runs the INT8 (compressed) `nemo-parakeet-tdt-0.6b-v2` model on the CPU. It runs at 7.77x realtime on ARM SBCs, with sub-second transcription for short questions.
- **Language model:** Ollama runs `gemma2:2b-instruct-q4_0` by default.
- **Text to speech:** Piper by default, or [KittenTTS](#use-kittentts-instead-of-piper). Three Piper voices are set up by name: `libritts_r` (the default), `lessac` and `glados`, which needs your own files.
- **Greetings:** picked from time-aware, GLaDOS-style and random lists in `src/greeting_phrases.py`.

## Project structure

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
├── requirements.in             # Packages the program imports (edit this one)
├── requirements.txt            # Full pinned list, generated from requirements.in
├── requirements-kittentts.txt  # Optional KittenTTS engine
├── requirements-dev.txt        # For the unit tests
├── SECURITY.md
├── NOTICE.md
└── LICENSE
```

## Tests and security

Run the unit tests (hardware is mocked, so you don't need a Pi):

```bash
pip install -r requirements-dev.txt
pytest tests/
```

See [SECURITY.md](SECURITY.md) for security advice, and [NOTICE.md](NOTICE.md) for third-party licenses.

## License

MIT License. See [LICENSE](LICENSE).
