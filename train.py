import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

from midi_utils import midi_to_tokens

DATA_DIR = Path("data/midi")
OUTPUT_DIR = Path("outputs")
MODEL_PATH = OUTPUT_DIR / "music_lstm.keras"
VOCAB_PATH = OUTPUT_DIR / "vocab.json"
SEED_PATH = OUTPUT_DIR / "seed.json"

SEQUENCE_LENGTH = 50
EPOCHS = 30
BATCH_SIZE = 64


def load_dataset():
    midi_files = list(DATA_DIR.rglob("*.mid")) + list(DATA_DIR.rglob("*.midi"))
    if not midi_files:
        raise FileNotFoundError(
            "No MIDI files found. Add .mid or .midi files inside data/midi/"
        )

    all_tokens = []
    for midi_file in midi_files:
        try:
            tokens = midi_to_tokens(midi_file)
            if len(tokens) > SEQUENCE_LENGTH:
                all_tokens.extend(tokens)
                print(f"Loaded {midi_file}: {len(tokens)} notes")
        except Exception as error:
            print(f"Skipping {midi_file}: {error}")

    if len(all_tokens) <= SEQUENCE_LENGTH:
        raise ValueError(
            "Not enough usable notes. Add more valid MIDI files to data/midi/."
        )
    return all_tokens


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    tokens = load_dataset()
    vocabulary = sorted(set(tokens))
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    encoded = np.array([token_to_id[token] for token in tokens], dtype=np.int32)

    X, y = [], []
    for start in range(len(encoded) - SEQUENCE_LENGTH):
        X.append(encoded[start:start + SEQUENCE_LENGTH])
        y.append(encoded[start + SEQUENCE_LENGTH])

    X = np.array(X, dtype=np.int32)
    y = np.array(y, dtype=np.int32)

    model = Sequential([
        Embedding(input_dim=len(vocabulary), output_dim=128,
                  input_length=SEQUENCE_LENGTH),
        LSTM(256, return_sequences=True),
        Dropout(0.2),
        LSTM(256),
        Dense(128, activation="relu"),
        Dense(len(vocabulary), activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        shuffle=True
    )

    model.save(MODEL_PATH)
    VOCAB_PATH.write_text(json.dumps(vocabulary, indent=2), encoding="utf-8")
    SEED_PATH.write_text(
        json.dumps(encoded[:SEQUENCE_LENGTH].tolist()), encoding="utf-8"
    )

    print(f"\nTraining complete. Model saved to: {MODEL_PATH}")
    print(f"Vocabulary saved to: {VOCAB_PATH}")


if __name__ == "__main__":
    main()
