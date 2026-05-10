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