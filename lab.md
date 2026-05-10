# CS 108 Lab — Sound Programming II: Seeing and Composing Music

**Name:** _______________________________ **Date:** _____________

---

## Overview

In the first sound lab you built sound from math — sine waves, envelopes, effects.
This lab goes in two new directions: **seeing** sound (visualizing frequency in real time)
and **composing** sound algorithmically (writing rules that generate music).

You will work with five models:

1. **FFT Audio Visualizer** — see the frequency content of any audio file
2. **Algorithmic MIDI** — compose by writing rules, play back through a synth
3. **Euclidean Rhythms** — distribute beats mathematically, the way West African and electronic music does
4. **Spectral Painting** — draw a frequency spectrum, convert it to sound
5. **Cellular Automaton Music** — let Conway's Game of Life compose a melody

**Install once:**

```bash
uv add numpy scipy matplotlib pygame mido
```

---

## Part 1: FFT Audio Visualizer

### Background

Any sound — a voice, a chord, a drum hit — is a mixture of many frequencies playing
simultaneously. The **Fast Fourier Transform (FFT)** decomposes a chunk of audio into
its component frequencies. It answers: *right now, how much of each frequency is present?*

A visualizer runs the FFT on a sliding window of audio, hundreds of times per second,
and draws the result as bars. The bars bounce because the frequency content changes
as the music changes.

We will load an audio file, chunk it into frames, and animate the FFT of each frame.

### The Code

Save this as `visualizer.py`. You will need any `.wav` file — find one or export one
from your music app.

```python
import numpy as np
import pygame
import sys
from scipy.io.wavfile import read
from scipy.fft import rfft

# ── Load audio ────────────────────────────────────────────────────────────────
if len(sys.argv) < 2:
    print("Usage: python visualizer.py path/to/file.wav")
    sys.exit(1)

sr, data = read(sys.argv[1])

# Flatten to mono if stereo
if data.ndim == 2:
    data = data.mean(axis=1)
data = data.astype(np.float32)
data /= np.max(np.abs(data))

# ── Settings ──────────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 900, 500
NUM_BARS      = 64          # number of frequency bars
FRAME_SIZE    = 2048        # samples per FFT frame
HOP           = 512         # samples to advance per frame
FPS           = 60
BAR_COLOR     = (137, 180, 250)
BG_COLOR      = (30, 30, 46)
PEAK_COLOR    = (243, 139, 168)

# ── Pygame setup ──────────────────────────────────────────────────────────────
pygame.init()
pygame.mixer.init(frequency=sr, size=-16, channels=1, buffer=512)
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("FFT Visualizer")
clock  = pygame.time.Clock()
font   = pygame.font.SysFont("monospace", 13)

# Convert to 16-bit PCM for pygame mixer
pcm = (data * 32767).astype(np.int16)
sound = pygame.sndarray.make_sound(pcm)
sound.play()
start_tick = pygame.time.get_ticks()

# ── Peak hold ─────────────────────────────────────────────────────────────────
peaks      = np.zeros(NUM_BARS)
peak_decay = 0.97

def get_spectrum(sample_pos):
    chunk = data[sample_pos : sample_pos + FRAME_SIZE]
    if len(chunk) < FRAME_SIZE:
        chunk = np.pad(chunk, (0, FRAME_SIZE - len(chunk)))
    window  = chunk * np.hanning(FRAME_SIZE)
    fft_out = np.abs(rfft(window))
    # Group FFT bins into NUM_BARS using log spacing
    freqs     = np.logspace(np.log10(20), np.log10(sr / 2), NUM_BARS + 1)
    bin_freqs = np.linspace(0, sr / 2, len(fft_out))
    bars = np.zeros(NUM_BARS)
    for i in range(NUM_BARS):
        lo = np.searchsorted(bin_freqs, freqs[i])
        hi = np.searchsorted(bin_freqs, freqs[i + 1])
        if hi > lo:
            bars[i] = np.mean(fft_out[lo:hi])
    # Normalize
    bars = np.log1p(bars)
    if bars.max() > 0:
        bars /= bars.max()
    return bars

# ── Main loop ─────────────────────────────────────────────────────────────────
while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit(); sys.exit()
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                pygame.quit(); sys.exit()

    elapsed_ms  = pygame.time.get_ticks() - start_tick
    sample_pos  = int((elapsed_ms / 1000) * sr)
    if sample_pos >= len(data):
        pygame.quit(); sys.exit()

    bars = get_spectrum(sample_pos)

    # Update peaks
    peaks = np.where(bars > peaks, bars, peaks * peak_decay)

    screen.fill(BG_COLOR)

    bar_w   = WIDTH // NUM_BARS
    padding = 2
    for i, (bar, peak) in enumerate(zip(bars, peaks)):
        x      = i * bar_w
        bh     = int(bar  * (HEIGHT - 60))
        ph     = int(peak * (HEIGHT - 60))

        # Bar fill — color shifts with height
        r = int(137 + (243 - 137) * bar)
        g = int(180 - 100 * bar)
        b = int(250 - 100 * bar)
        pygame.draw.rect(screen, (r, g, b),
                         (x + padding, HEIGHT - bh - 30,
                          bar_w - padding * 2, bh))
        # Peak dot
        pygame.draw.rect(screen, PEAK_COLOR,
                         (x + padding, HEIGHT - ph - 34,
                          bar_w - padding * 2, 4))

    # Time display
    secs = elapsed_ms // 1000
    txt  = font.render(f"{secs//60:02d}:{secs%60:02d}  |  {NUM_BARS} bands  "
                       f"|  ESC to quit", True, (108, 112, 134))
    screen.blit(txt, (10, 10))

    pygame.display.flip()
    clock.tick(FPS)
```

Run it:

```bash
python visualizer.py my_song.wav
```

**[OBSERVE]** Watch the bars during a quiet section versus a loud section. Which bars
move the most? Are they on the left (low frequencies) or the right (high frequencies)?

&nbsp;

&nbsp;

**[OBSERVE]** The bars use **logarithmic** frequency spacing — the same spacing your ear
uses. Change `np.logspace` to `np.linspace` on the `freqs` line. How does the visualizer
look different? Which version looks more like the visualizers you've seen in music apps?

&nbsp;

&nbsp;

**[OBSERVE]** The pink dots above the bars are **peak hold** indicators — they stay at the
highest recent value and decay slowly. Change `peak_decay = 0.97` to `0.5`. What changes?
What does peak hold tell you that the bars alone don't?

&nbsp;

&nbsp;

**[REFLECT]** The FFT doesn't know anything about music — it just counts frequencies.
Yet the visualizer clearly reacts to beats, bass drops, and melody lines. What does that
tell you about the relationship between music and math?

&nbsp;

&nbsp;

---

## Part 2: Algorithmic MIDI with `mido` and `pygame`

### Background

MIDI is not audio. It contains no sound — only **instructions**: play note 60 at velocity
80 for 0.5 seconds. A synthesizer reads those instructions and produces sound.

`mido` lets you build MIDI files in Python. `pygame` plays them using its built-in
synthesizer and a **soundfont** (a library of sampled instruments). Together they give
you a full composition pipeline: *rules → MIDI → sound*.

### Setup — Soundfont

pygame's MIDI playback needs a `.sf2` soundfont file. Download the free GeneralUser GS
soundfont (~30 MB):

```
https://schristiancollins.com/generaluser.php
```

Save it as `soundfont.sf2` in the same folder as your scripts.

### The Code

```python
import mido
from mido import MidiFile, MidiTrack, Message
import pygame
import time
import random
import os

SR      = 44100
TEMPO   = 500000          # microseconds per beat = 120 BPM
TICKS   = 480             # ticks per beat

def play_midi(path):
    pygame.mixer.init()
    pygame.mixer.music.load(path)
    pygame.mixer.music.play()
    # Wait for playback to finish
    clock = pygame.time.Clock()
    while pygame.mixer.music.get_busy():
        clock.tick(10)
    pygame.mixer.quit()

def note_on(track, note, velocity, time=0):
    track.append(Message('note_on',  note=note, velocity=velocity, time=time))

def note_off(track, note, time):
    track.append(Message('note_off', note=note, velocity=0,        time=time))

def add_note(track, note, duration_ticks, velocity=80, gap=10):
    """Add a note_on then note_off with a small gap."""
    note_on(track,  note, velocity, time=0)
    note_off(track, note, time=duration_ticks - gap)

# ── Compose ───────────────────────────────────────────────────────────────────
def compose_scale_melody(scale_notes, length=32, bpm=120):
    """Walk randomly through a scale."""
    tempo   = int(60_000_000 / bpm)
    quarter = TICKS

    mid   = MidiFile(ticks_per_beat=TICKS)
    track = MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=tempo, time=0))

    note = random.choice(scale_notes)
    for _ in range(length):
        duration = random.choice([quarter // 2, quarter, quarter * 2])
        velocity = random.randint(60, 100)
        add_note(track, note, duration, velocity)
        # Step up, down, or jump in the scale
        step = random.choice([-2, -1, -1, 0, 1, 1, 2])
        idx  = scale_notes.index(note)
        note = scale_notes[max(0, min(len(scale_notes)-1, idx + step))]

    mid.save("melody.mid")
    return "melody.mid"

# A minor pentatonic starting at A3
A_MINOR_PENTATONIC = [57, 60, 62, 64, 67, 69, 72, 74, 76]

path = compose_scale_melody(A_MINOR_PENTATONIC, length=48, bpm=130)

pygame.mixer.init()
pygame.mixer.music.load(path)
pygame.mixer.music.play()
while pygame.mixer.music.get_busy():
    pygame.time.Clock().tick(10)
```

**[OBSERVE]** Run the script several times without changing anything. Does it sound the
same each time? What part of the code introduces variation?

&nbsp;

&nbsp;

**[OBSERVE]** Change `bpm=130` to `bpm=60`. Then try `bpm=220`. How does the character
of the melody change beyond just speed?

&nbsp;

&nbsp;

### Exploration: Fractal Melody

Add this function below `compose_scale_melody` and call it instead:

```python
def compose_fractal(base_notes, depth=3, bpm=100):
    """Recursively repeat a motif at different scales."""
    tempo   = int(60_000_000 / bpm)
    quarter = TICKS

    mid   = MidiFile(ticks_per_beat=TICKS)
    track = MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=tempo, time=0))

    def motif(notes, dur, level):
        if level == 0:
            for n in notes:
                add_note(track, n, dur)
        else:
            for n in notes:
                motif([n, n+2, n+4], dur // 3, level - 1)

    motif(base_notes, quarter * 4, depth)
    mid.save("fractal.mid")
    return "fractal.mid"

path = compose_fractal([60, 64, 67, 72], depth=3, bpm=80)
pygame.mixer.init()
pygame.mixer.music.load(path)
pygame.mixer.music.play()
while pygame.mixer.music.get_busy():
    pygame.time.Clock().tick(10)
```

**[OBSERVE]** Try `depth=1`, `depth=2`, `depth=3`. How does the structure change?
At depth 3, can you hear the repeating motif at different time scales?

&nbsp;

&nbsp;

**[REFLECT]** The fractal melody is generated by a recursive function — the same pattern
at `depth=3` contains the pattern from `depth=2` which contains `depth=1`. What other
things in nature or art have this self-similar, nested structure?

&nbsp;

&nbsp;

---

## Part 3: Euclidean Rhythms

### Background

In 2005, computer scientist Godfried Toussaint discovered that many traditional rhythms
from West Africa, the Middle East, and Latin America can be described by a single
mathematical idea: **distributing k beats as evenly as possible across n slots**.

For example: 3 beats in 8 slots → `[1,0,0,1,0,0,1,0]` → the Cuban tresillo.
5 beats in 8 slots → `[1,0,1,1,0,1,1,0]` → the West African standard pattern.

The algorithm that does this is called **Bjorklund's algorithm**, and it produces
these rhythms automatically. The result sounds like world music — not because the
algorithm knows about culture, but because even distribution *sounds good*.

### The Code

```python
import numpy as np
import pygame
import time

SR = 44100

def bjorklund(beats, slots):
    """Return a Euclidean rhythm as a list of 0s and 1s."""
    if beats == 0:
        return [0] * slots
    if beats == slots:
        return [1] * slots

    pattern    = [[1]] * beats + [[0]] * (slots - beats)
    remainder  = slots - beats

    while remainder > 1:
        times = min(len(pattern) - remainder, remainder)
        for i in range(times):
            pattern[i] = pattern[i] + pattern[-(i+1)]
        pattern = pattern[:len(pattern)-times]
        remainder = len(pattern) - times
        if remainder <= 0:
            break

    return [x for group in pattern for x in group]

def make_click(freq, duration=0.05, sr=SR):
    """Simple sine burst for a drum sound."""
    t    = np.linspace(0, duration, int(sr * duration))
    wave = np.sin(2 * np.pi * freq * t) * np.exp(-t * 40)
    return (wave * 32767).astype(np.int16)

def play_euclidean(beats, slots, bpm=120, bars=4, freq=200):
    """Play a Euclidean rhythm."""
    pattern  = bjorklund(beats, slots)
    step_dur = 60 / (bpm * slots / 4)   # duration of one slot in seconds

    pygame.mixer.init(frequency=SR, size=-16, channels=1, buffer=512)
    click = make_click(freq)
    sound = pygame.sndarray.make_sound(click)

    print(f"E({beats},{slots}): {pattern}")

    for _ in range(bars):
        for hit in pattern:
            if hit:
                sound.play()
            time.sleep(step_dur)

    pygame.mixer.quit()

# ── Try these classic Euclidean rhythms ───────────────────────────────────────
print("Tresillo (3,8) — Cuban son")
play_euclidean(3, 8, bpm=120, freq=180)

print("Cinquillo (5,8) — Cuban/African")
play_euclidean(5, 8, bpm=120, freq=220)

print("Bossa nova (3,16) — Brazilian")
play_euclidean(3, 16, bpm=100, freq=160)
```

**[OBSERVE]** Look at the printed patterns. For E(3,8) the pattern is `[1,0,0,1,0,0,1,0]`.
Are the 1s distributed as evenly as possible? Count the gaps between them.

&nbsp;

&nbsp;

**[OBSERVE]** Play E(4,4) — four beats in four slots. What do you hear? Play E(1,8).
What do you hear? What do these two extremes tell you about what the algorithm is doing?

&nbsp;

&nbsp;

### Layered Polyrhythm

Run multiple Euclidean rhythms simultaneously at different pitches:

```python
import threading

def play_layer(beats, slots, bpm, bars, freq):
    play_euclidean(beats, slots, bpm=bpm, bars=bars, freq=freq)

threads = [
    threading.Thread(target=play_layer, args=(3, 8,  120, 8, 80)),   # kick
    threading.Thread(target=play_layer, args=(5, 8,  120, 8, 300)),  # snare
    threading.Thread(target=play_layer, args=(7, 16, 120, 8, 800)),  # hihat
]
for t in threads:
    t.start()
for t in threads:
    t.join()
```

**[OBSERVE]** Each layer has a different Euclidean pattern. Does the combination sound
like a drumbeat you might hear in real music? What happens if you change the middle layer
to E(4,8)?

&nbsp;

&nbsp;

**[REFLECT]** The algorithm knows nothing about music, culture, or rhythm — it just
distributes dots evenly. Why do you think evenly distributed rhythms tend to sound
musical?

&nbsp;

&nbsp;

---

## Part 4: Spectral Painting

### Background

The FFT visualizer from Part 1 went **audio → frequency spectrum**. This model goes the
other direction: **frequency spectrum → audio**.

You will draw a target spectrum by hand (as a numpy array of amplitudes), then use the
**inverse FFT** to synthesize the sound that would produce exactly that spectrum.
This is how many synthesizers work internally.

### The Code

```python
import numpy as np
import pygame
import matplotlib.pyplot as plt
from scipy.fft import irfft

SR = 44100

def spectrum_to_sound(spectrum_fn, duration=2.0, sr=SR):
    """
    spectrum_fn: a function f(freqs) -> amplitudes
    freqs is an array of frequencies from 0 to sr/2
    """
    n_samples = int(sr * duration)
    n_bins    = n_samples // 2 + 1
    freqs     = np.linspace(0, sr / 2, n_bins)

    # Build complex spectrum with random phases
    amplitudes = spectrum_fn(freqs)
    phases     = np.random.uniform(0, 2 * np.pi, n_bins)
    spectrum   = amplitudes * np.exp(1j * phases)

    # Inverse FFT → time domain
    wave = irfft(spectrum, n=n_samples)
    wave /= np.max(np.abs(wave))
    return wave.astype(np.float32)

def play_wave(wave, sr=SR):
    pygame.mixer.init(frequency=sr, size=-16, channels=1, buffer=512)
    pcm   = (wave * 32767).astype(np.int16)
    sound = pygame.sndarray.make_sound(pcm)
    sound.play()
    while pygame.mixer.get_busy():
        pygame.time.Clock().tick(10)
    pygame.mixer.quit()

def show_spectrum(spectrum_fn, sr=SR):
    freqs = np.linspace(0, sr / 2, 1000)
    plt.figure(figsize=(10, 3))
    plt.plot(freqs, spectrum_fn(freqs))
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")
    plt.title("Spectrum shape")
    plt.tight_layout()
    plt.show()

# ── Spectrum shapes ───────────────────────────────────────────────────────────

def white_noise(freqs):
    """All frequencies equal."""
    return np.ones_like(freqs)

def pink_noise(freqs):
    """Power falls off at 1/f — sounds warmer."""
    return 1.0 / (freqs + 1)

def bass_heavy(freqs):
    """Strong below 300 Hz, nothing above."""
    return np.exp(-freqs / 150)

def telephone(freqs):
    """Only 300–3400 Hz — like a phone call."""
    return ((freqs > 300) & (freqs < 3400)).astype(float)

def harmonic_series(freqs, root=220, n=12):
    """Spikes at integer multiples of root — a musical tone."""
    spectrum = np.zeros_like(freqs)
    for i in range(1, n + 1):
        target = root * i
        idx = np.argmin(np.abs(freqs - target))
        if idx < len(spectrum):
            spectrum[idx] = 1.0 / i
    return spectrum

for name, fn in [
    ("White noise",      white_noise),
    ("Pink noise",       pink_noise),
    ("Bass heavy",       bass_heavy),
    ("Telephone",        telephone),
    ("Harmonic series",  harmonic_series),
]:
    print(f"Playing: {name}")
    show_spectrum(fn)
    play_wave(spectrum_to_sound(fn, duration=2.0))
```

**[OBSERVE]** White noise and pink noise look completely different as spectra. Do they
sound completely different? How would you describe the difference?

&nbsp;

&nbsp;

**[OBSERVE]** The `harmonic_series` spectrum has sharp spikes at 220, 440, 660 Hz, etc.
Look at the spectrum plot — then listen. What pitch do you hear? Is it 220 Hz, or
something else? Compare this to the harmonics section in Lab 1.

&nbsp;

&nbsp;

**[OBSERVE]** The `telephone` spectrum passes only 300–3400 Hz — the range of a phone
call. Play it. Does it actually sound like a phone? What frequencies did we remove?

&nbsp;

&nbsp;

**[REFLECT]** You drew the spectrum and the computer produced the sound. Nobody wrote
a synthesis equation for "telephone" or "bass heavy" — just a shape. What does that
tell you about the relationship between a sound's identity and its frequency content?

&nbsp;

&nbsp;

---

## Part 5: Cellular Automaton Music

### Background

Conway's Game of Life is a grid where cells are alive or dead, and each step updates
every cell based on its neighbors. From two simple rules, complex structure emerges.

We can **map the grid to music**: each column is a time step, each row is a pitch.
A living cell at row `r`, column `t` means: play note `r` at time `t`.

The music composes itself. You set the initial state and press play.

### The Code

```python
import numpy as np
import pygame
import mido
from mido import MidiFile, MidiTrack, Message
import time

def life_step(grid):
    """One step of Conway's Game of Life."""
    neighbors = sum(
        np.roll(np.roll(grid, i, 0), j, 1)
        for i in (-1, 0, 1) for j in (-1, 0, 1)
        if (i, j) != (0, 0)
    )
    return ((neighbors == 3) | (grid & (neighbors == 2))).astype(np.uint8)

def life_to_midi(rows=16, cols=64, bpm=120, seed=42):
    """
    Run Game of Life for `cols` steps.
    Map living cells to MIDI notes in a pentatonic scale.
    """
    np.random.seed(seed)
    grid = (np.random.random((rows, cols)) > 0.7).astype(np.uint8)

    # Run the automaton
    frames = [grid.copy()]
    for _ in range(cols - 1):
        grid = life_step(grid)
        frames.append(grid.copy())

    # Pentatonic scale — maps row index to MIDI note
    pentatonic = [60, 62, 64, 67, 69,
                  72, 74, 76, 79, 81,
                  84, 86, 88, 91, 93, 96]
    scale = pentatonic[:rows]

    tempo   = int(60_000_000 / bpm)
    quarter = 480
    step_t  = quarter // 2    # eighth note per column

    mid   = MidiFile(ticks_per_beat=quarter)
    track = MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=tempo, time=0))

    prev = np.zeros((rows, cols), dtype=np.uint8)

    for col, frame in enumerate(frames):
        for row in range(rows):
            note = scale[row]
            vel  = np.random.randint(50, 90)
            if frame[row, col % cols] and not prev[row, col % cols]:
                track.append(Message('note_on',  note=note,
                                     velocity=vel, time=0))
                track.append(Message('note_off', note=note,
                                     velocity=0,  time=step_t))
        prev = frame.copy()

    mid.save("life_music.mid")

    # Visualize the grid evolution
    import matplotlib.pyplot as plt
    arr = np.array(frames).T
    plt.figure(figsize=(14, 4))
    plt.imshow(arr[:, :, 0] if arr.ndim == 3 else
               np.array([f[:,0] for f in frames]).T,
               cmap='plasma', aspect='auto', origin='lower')
    plt.xlabel("Time step (column)")
    plt.ylabel("Pitch (row)")
    plt.title("Game of Life → Music  |  bright = alive = note plays")
    plt.colorbar(label="alive")
    plt.tight_layout()
    plt.show()

    return "life_music.mid"

path = life_to_midi(rows=16, cols=64, bpm=110, seed=42)

pygame.mixer.init()
pygame.mixer.music.load(path)
pygame.mixer.music.play()
while pygame.mixer.music.get_busy():
    pygame.time.Clock().tick(10)
```

**[OBSERVE]** Look at the grid visualization. Identify a region where many cells are
alive (bright). What does the music sound like at that moment in the playback?

&nbsp;

&nbsp;

**[OBSERVE]** Change `seed=42` to `seed=0`, `seed=1`, `seed=7`. Each produces a
completely different piece. Run the same seed twice — do you get the same music?

&nbsp;

&nbsp;

**[OBSERVE]** Change the density threshold from `> 0.7` to `> 0.5` (denser start) and
`> 0.9` (sparse start). How does starting density affect the music after 64 steps?

&nbsp;

&nbsp;

**[REFLECT]** Nobody told the Game of Life to make music. Nobody told it what notes to
play or when. The music emerged from a grid of alive/dead cells following two rules.
How does this connect to the other emergent systems you've built this quarter?

&nbsp;

&nbsp;

---

## Portfolio Submission

Choose **one** model from this lab. Tune it until you produce something you find genuinely
interesting — a beat, a melody, a texture, or a visualization screenshot.

**Save your output:**
- Visualizer → screenshot (`pygame.image.save(screen, "piece.png")`)
- MIDI models → the `.mid` file is already saved
- Spectral painting → `plt.savefig("spectrum.png")`

**Which model did you choose?**

&nbsp;

**What parameters or changes produced your best result?**

&nbsp;

**Artist statement — what does it sound or look like, and what surprised you?**

&nbsp;

&nbsp;

&nbsp;

---

*CS 108 — The Art and Practice of Computer Science | Walla Walla University*