import pretty_midi

# Durations are quantized into bins so the model can learn a manageable vocabulary.
DURATION_BINS = [0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0]


def duration_to_bin(duration):
    return min(range(len(DURATION_BINS)),
               key=lambda i: abs(DURATION_BINS[i] - duration))


def midi_to_tokens(path):
    """Read a MIDI file and return a sequence of pitch-duration tokens."""
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = []
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        notes.extend(instrument.notes)

    notes.sort(key=lambda note: (note.start, note.pitch))
    tokens = []
    for note in notes:
        duration_bin = duration_to_bin(max(0.05, note.end - note.start))
        tokens.append(f"{note.pitch}_{duration_bin}")
    return tokens


def tokens_to_midi(tokens, output_path, tempo=120):
    """Write generated pitch-duration tokens as a single-track MIDI melody."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    instrument = pretty_midi.Instrument(program=0)  # Acoustic Grand Piano
    seconds_per_beat = 60.0 / tempo
    current_time = 0.0

    for token in tokens:
        pitch_text, duration_text = token.split("_")
        pitch = int(pitch_text)
        duration_bin = int(duration_text)
        duration = DURATION_BINS[duration_bin] * seconds_per_beat
        note = pretty_midi.Note(
            velocity=90,
            pitch=pitch,
            start=current_time,
            end=current_time + duration
        )
        instrument.notes.append(note)
        current_time += duration

    midi.instruments.append(instrument)
    midi.write(str(output_path))
