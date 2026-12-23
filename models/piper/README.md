# Piper TTS Voice Models

This directory contains ONNX voice models for the Piper TTS engine.

## Default Voice: LibriTTS-R

`install.sh` downloads this voice. To get it by hand:

```bash
# Navigate to this directory
cd models/piper

wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx.json
```

### Alternative Voices

#### Lessac (Professional female voice)
```bash
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
```

#### GLaDOS (bring your own files)

`install.sh` does not download a GLaDOS voice. The official Piper collection has none, and the ones that fans publish were trained on voice lines from Valve's Portal games, so their licence is unclear.

If you have a GLaDOS voice made for Piper, put both files in this directory under these names, then set `tts.voice` to `glados`:

- `glados.onnx`
- `glados.onnx.json`

## Model Information

- **Format**: ONNX (Open Neural Network Exchange)
- **Size**: ~60MB per voice model
- **Quality**: Medium quality (optimal for Raspberry Pi 5)
- **License**: Differs per voice. LibriTTS-R is trained on CC BY 4.0 data; check the `MODEL_CARD` next to each model

## Using Different Voices

To change the voice, edit `config/voice_ai_config.yaml`:

```yaml
tts:
  voice: "libritts_r"  # Options: libritts_r, lessac, glados
```

## Note

These models are **NOT included in the git repository** due to their size. They must be downloaded separately during installation.

The `.gitignore` file excludes `*.onnx` files from version control.
