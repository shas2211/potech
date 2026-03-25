# POTECH BCI - Mathematical & Signal Processing Explanation

This document explains the mathematical theory and signal processing pipeline used in the POTECH BCI Dashboard to turn raw voltage values from the ESP8266 into usable Brain-Computer Interface (BCI) features (Delta, Theta, Alpha, Beta, Gamma band powers).

---

## 1. The Core Problem
The electrodes on the forehead measure microvolts (µV) of electricity. But they don't just pick up brainwaves. They pick up:
1. **Brain activity** (0.5 Hz to 45 Hz)
2. **AC Mains Noise** (50 Hz or 60 Hz hum from the power lines in your walls)
3. **Muscle movements & blinks** (High frequency spikes)
4. **DC Drift / Baseline wander** (Slow, sweeping changes below 0.5 Hz caused by sweat or electrode movement)

To get clean Alpha, Beta, etc., we must mathematically strip out everything except #1.

---

## 2. Step One: FFT-Based Noise Removal
The raw signal is a list of numbers over time (the "Time Domain"). We use the **Fast Fourier Transform (FFT)** to clean it.

### The Mathematics of FFT
The Fourier Transform is based on the mathematical principle that *any* complex wave can be recreated by adding together multiple simple Sine waves of different frequencies and amplitudes.

When we run `np.fft.rfft(arr)`:
1. The mathematics break our raw squiggly EEG line down into its component sine waves.
2. It gives us a list of Frequencies (Hz) and exactly how much "power" (Amplitude) each frequency has in our signal. (This is the "Frequency Domain").

### The Cleaning Process (`compute_fft_filtered`)
Once we have the data broken down by frequency, cleaning it is mathematically trivial:
1. **The Mask:** We look at our list of frequencies and say: "If the frequency is less than 0.5 Hz or greater than 45.0 Hz, multiply its power by 0."
   - *Result: The 50Hz wall-power noise is instantly destroyed.*
   - *Result: The slow 0.1Hz sweat-drift is instantly destroyed.*
2. **Inverse FFT (iFFT):** We take our newly cleaned list of sine waves and run `np.fft.irfft(fft_vals)`. This mathematically adds the remaining sine waves (the brainwaves) back together.

**Output:** A clean time-domain waveform containing *only* pure brain frequencies.

---

## 3. Step Two: Extracting the Brain Bands
Now we have a clean signal containing all brainwaves mixed together. How do we isolate just the Alpha waves (8-13 Hz)? 

We use a **Butterworth Bandpass Filter**.

### The Mathematics of the Butterworth Filter
A bandpass filter is an algorithm that allows a specific "band" of frequencies to pass through unchanged, while heavily attenuating (shrinking) frequencies outside that band.

The Butterworth filter is chosen for EEG because it is mathematically designed to have a "maximally flat" frequency response. This means it doesn't accidentally distort the Alpha waves while it's busy filtering out the Beta waves.

In `butter_bandpass(lowcut, highcut, fs, order=4)`:
- We use a 4th-order filter. In differential equations, a higher "order" creates a steeper rolloff. A steeper rolloff means frequencies of 13.5 Hz are heavily suppressed, ensuring our 8-13 Hz Alpha reading is pure and not contaminated by early Beta waves.

---

## 4. Step Three: Calculating Band Power
Once we run the Butterworth filter, we have a waveform that *only* contains Alpha waves (or Beta, or Gamma, etc.). But we can't feed a wavy line into a Machine Learning model. The ML model expects a single number representing "How strong is the Alpha right now?"

We compute the **Band Power** (`compute_band_power`).

### The Mathematics of Power
In physics and signal processing, the instantaneous "power" of a signal is proportional to the square of its amplitude:
`Power = Voltage²`

The function does the following:
1. `filtered = lfilter(b, a, data)`: Get the isolated Alpha wave array.
2. `np.mean(filtered ** 2)`: 
   - First, it squares every single value in the Alpha array. (Squaring does two things: it turns negative voltage dips into positive numbers, and it heavily penalizes noise while rewarding strong genuine waves).
   - Second, it calculates the Mean (Average) of those squared values over the current time window.

**Output:** A single floating-point number (e.g., `0.045`). This is the "Alpha Band Power". 

---

## 5. Summary of the Transformation Pipeline

1. **Input:** `[512.4, 513.1, 511.9, ...]` (Raw ADC numbers at 100 Hz containing everything)
2. **Mean Subtraction:** `arr = arr - np.mean(arr)` (Centers the wave on 0)
3. **FFT:** `complex_array = rfft(arr)` (Converts to frequencies)
4. **Range Masking:** `complex_array[>45Hz or <0.5Hz] = 0` (Kills non-brain noise)
5. **iFFT:** `clean_arr = irfft(complex_array)` (Converts back to a wavy line)
6. **Parallel Bandpass:** `clean_arr -> Alpha Filter -> pure_alpha_arr`
7. **Power Calculation:** `Power = Mean(pure_alpha_arr²)`
8. **Output:** `Alpha Power = 0.045`

This pipeline runs continuously, slicing the incoming data into overlapping chunks, so that every 30 milliseconds you get a fresh, mathematically sound measurement of all five brain frequency bands.
