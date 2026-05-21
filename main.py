import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import butter, filtfilt, firwin, lfilter
from scipy import signal
import soundfile as sf
import os

# ============================================
# LOAD INPUT AUDIO
# ============================================

audio_path = os.path.join("input_audio", "input.wav")

sample_rate, audio = wavfile.read(audio_path)

print("Sample Rate:", sample_rate)
print("Audio Shape:", audio.shape)

# ============================================
# CONVERT AUDIO TO FLOAT
# ============================================

audio = audio.astype(np.float32)

# ============================================
# CONVERT STEREO TO MONO
# ============================================

if len(audio.shape) > 1:
    audio = np.mean(audio, axis=1)

print("Stereo to mono conversion completed!")

# ============================================
# ADD RANDOM NOISE
# ============================================

noise = np.random.normal(0, 500, audio.shape)

noisy_audio = audio + noise

print("Noise added successfully!")

# ============================================
# IIR BUTTERWORTH FILTER
# ============================================

def butter_lowpass_filter(data, cutoff, fs, order=5):

    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist

    b, a = butter(
        order,
        normal_cutoff,
        btype='low',
        analog=False
    )

    filtered_data = filtfilt(b, a, data)

    return filtered_data

# ============================================
# FIR FILTER
# ============================================

def fir_lowpass_filter(data, cutoff, fs, numtaps=101):

    nyquist = 0.5 * fs
    fir_coeff = firwin(
        numtaps,
        cutoff / nyquist
    )

    filtered_data = lfilter(
        fir_coeff,
        1.0,
        data
    )

    return filtered_data

# ============================================
# APPLY FILTERS
# ============================================

cutoff_frequency = 4000

# IIR Output
iir_filtered_audio = butter_lowpass_filter(
    noisy_audio,
    cutoff_frequency,
    sample_rate
)

# FIR Output
fir_filtered_audio = fir_lowpass_filter(
    noisy_audio,
    cutoff_frequency,
    sample_rate
)

print("Filtering completed!")

# ============================================
# CREATE OUTPUT FOLDERS
# ============================================

os.makedirs("output_audio", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

# ============================================
# SAVE OUTPUT AUDIO
# ============================================

sf.write(
    'output_audio/iir_filtered_output.wav',
    iir_filtered_audio,
    sample_rate
)

sf.write(
    'output_audio/fir_filtered_output.wav',
    fir_filtered_audio,
    sample_rate
)

print("Filtered audio saved!")

# ============================================
# SNR CALCULATION
# ============================================

def calculate_snr(original, processed):

    noise_component = original - processed

    signal_power = np.mean(original ** 2)

    noise_power = np.mean(noise_component ** 2)

    snr = 10 * np.log10(signal_power / noise_power)

    return snr

iir_snr = calculate_snr(audio, iir_filtered_audio)
fir_snr = calculate_snr(audio, fir_filtered_audio)

print("-----------------------------------")
print(f"IIR Filter SNR: {iir_snr:.2f} dB")
print(f"FIR Filter SNR: {fir_snr:.2f} dB")
print("-----------------------------------")

# ============================================
# SIGNAL VISUALIZATION
# ============================================

plt.figure(figsize=(15,12))

# Original
plt.subplot(4,1,1)
plt.plot(audio)
plt.title("Original Audio Signal")

# Noisy
plt.subplot(4,1,2)
plt.plot(noisy_audio)
plt.title("Noisy Audio Signal")

# IIR
plt.subplot(4,1,3)
plt.plot(iir_filtered_audio)
plt.title("IIR Filtered Audio Signal")

# FIR
plt.subplot(4,1,4)
plt.plot(fir_filtered_audio)
plt.title("FIR Filtered Audio Signal")

plt.tight_layout()

plt.savefig("graphs/signal_comparison.png")

plt.show()

# ============================================
# FFT ANALYSIS
# ============================================

fft_signal = np.fft.fft(noisy_audio)

frequency = np.fft.fftfreq(
    len(fft_signal),
    d=1/sample_rate
)

plt.figure(figsize=(12,6))

plt.plot(
    frequency,
    np.abs(fft_signal)
)

plt.title("Frequency Spectrum")
plt.xlabel("Frequency")
plt.ylabel("Magnitude")

plt.savefig("graphs/frequency_spectrum.png")

plt.show()

print("FFT analysis completed!")

# ============================================
# SPECTROGRAM VISUALIZATION
# ============================================

plt.figure(figsize=(15,10))

# Original Spectrogram
plt.subplot(3,1,1)

frequencies, times, Sxx = signal.spectrogram(
    audio,
    sample_rate
)

plt.pcolormesh(
    times,
    frequencies,
    10 * np.log10(Sxx + 1e-10),
    shading='gouraud'
)

plt.title("Original Audio Spectrogram")
plt.ylabel("Frequency [Hz]")
plt.xlabel("Time [sec]")

# Noisy Spectrogram
plt.subplot(3,1,2)

frequencies, times, Sxx = signal.spectrogram(
    noisy_audio,
    sample_rate
)

plt.pcolormesh(
    times,
    frequencies,
    10 * np.log10(Sxx + 1e-10),
    shading='gouraud'
)

plt.title("Noisy Audio Spectrogram")
plt.ylabel("Frequency [Hz]")
plt.xlabel("Time [sec]")

# Filtered Spectrogram
plt.subplot(3,1,3)

frequencies, times, Sxx = signal.spectrogram(
    iir_filtered_audio,
    sample_rate
)

plt.pcolormesh(
    times,
    frequencies,
    10 * np.log10(Sxx + 1e-10),
    shading='gouraud'
)

plt.title("Filtered Audio Spectrogram")
plt.ylabel("Frequency [Hz]")
plt.xlabel("Time [sec]")

plt.tight_layout()

plt.savefig("graphs/spectrogram_analysis.png")

plt.show()

print("Spectrogram generated successfully!")

# ============================================
# PROJECT COMPLETED
# ============================================

print("====================================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("====================================")
print("IIR and FIR filtered audio saved!")
print("Graphs saved in: graphs")