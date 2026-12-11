# AI Music Generation with LSTM

A beginner-friendly Python project that learns note and duration patterns from MIDI files and generates a new piano melody as a MIDI file.

## 1. Project structure

```text
ai_music_generation/
├── data/
│   └── midi/             # Put training .mid/.midi files here
├── outputs/              # Model and generated MIDI are saved here
├── midi_utils.py         # MIDI reading and writing
├── train.py              # Dataset preprocessing and LSTM training
├── generate.py           # Music generation
└── requirements.txt
```

## 2. Requirements

- Python 3.10 or 3.11 recommended
- MIDI training files
- Internet connection for installing packages

## 3. Setup on Windows

Open PowerShell in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Add MIDI dataset

Place `.mid` or `.midi` files inside `data/midi/`. Subfolders are also searched.

You can use your own MIDI files or a public research dataset such as MAESTRO:
https://magenta.tensorflow.org/datasets/maestro

Use files you have permission to use. Start with a small collection to test the project. More varied, clean MIDI files generally give the model more patterns to learn.

## 5. Train the model

```powershell
python train.py
```

The script:
1. Reads MIDI files and extracts notes.
2. Sorts notes by start time.
3. Converts each note into a pitch-duration token.
4. Creates training sequences of 50 notes.
5. Trains an LSTM next-token prediction model.
6. Saves the trained model and vocabulary in `outputs/`.

The default training setting is 30 epochs. You can change `EPOCHS` in `train.py`.

## 6. Generate new music

```powershell
python generate.py
```

Generate a longer melody:

```powershell
python generate.py --notes 250
```

Adjust creativity:

```powershell
python generate.py --notes 200 --temperature 0.7
```

The generated file is:

`outputs/generated_music.mid`

Open it with a MIDI-compatible player or music editor such as MuseScore. MIDI contains note instructions, not recorded audio. To create an MP3 or WAV, open the MIDI in a music program and export/render it using a soundfont or synthesizer.

## 7. Important notes

- This starter model generates a single monophonic piano melody.
- It learns from the MIDI files you provide; it does not download a dataset automatically.
- Training quality depends on dataset size, consistency, and compute resources.
- A GPU can make training faster. On CPU, training may take longer.
- If you have very few MIDI files, the model may repeat patterns or produce weak melodies.

## 8. Troubleshooting

**No MIDI files found:** Check that files are inside `data/midi/` and have `.mid` or `.midi` extensions.

**TensorFlow installation fails:** Use a supported Python version (Python 3.10 or 3.11 is a practical choice) and follow the current TensorFlow installation guidance.

**Generated music sounds repetitive:** Add more varied MIDI training files and try a slightly higher temperature, such as `1.0`. Very high temperatures can make output less coherent.

## 9. Model summary

The network uses:
- Embedding layer to represent MIDI note-duration tokens
- Two LSTM layers to learn sequential patterns
- Dropout to help reduce overfitting
- Dense softmax output to predict the next token

This is a next-token sequence-generation model using an LSTM recurrent neural network.
