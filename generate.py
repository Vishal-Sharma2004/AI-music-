import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from midi_utils import tokens_to_midi

OUTPUT_DIR = Path("outputs")
MODEL_PATH = OUTPUT_DIR / "music_lstm.keras"
VOCAB_PATH = OUTPUT_DIR / "vocab.json"
SEED_PATH = OUTPUT_DIR / "seed.json"
SEQUENCE_LENGTH = 50


def sample_with_temperature(probabilities, temperature=1.0):
    probabilities = np.asarray(probabilities).astype("float64")
    probabilities = np.log(np.maximum(probabilities, 1e-9)) / temperature
    probabilities = np.exp(probabilities - np.max(probabilities))
    probabilities /= np.sum(probabilities)
    return int(np.random.choice(len(probabilities), p=probabilities))


def generate_music(number_of_notes=150, temperature=0.9):
    if not all(path.exists() for path in [MODEL_PATH, VOCAB_PATH, SEED_PATH]):
        raise FileNotFoundError("Train the model first by running: python train.py")

    model = tf.keras.models.load_model(MODEL_PATH)
    vocabulary = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    generated = list(seed)

    for _ in range(number_of_notes):
        model_input = np.array([generated[-SEQUENCE_LENGTH:]], dtype=np.int32)
        probabilities = model.predict(model_input, verbose=0)[0]
        next_id = sample_with_temperature(probabilities, temperature)
        generated.append(next_id)

    generated_tokens = [vocabulary[index] for index in generated[SEQUENCE_LENGTH:]]
    output_path = OUTPUT_DIR / "generated_music.mid"
    tokens_to_midi(generated_tokens, output_path)
    print(f"Generated {len(generated_tokens)} notes.")
    print(f"MIDI file saved to: {output_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate AI-created MIDI music.")
    parser.add_argument("--notes", type=int, default=150,
                        help="Number of notes to generate (default: 150)")
    parser.add_argument("--temperature", type=float, default=0.9,
                        help="Creativity: lower is safer, higher is more varied")
    args = parser.parse_args()

    if args.notes < 1:
        parser.error("--notes must be at least 1")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than 0")

    generate_music(args.notes, args.temperature)
