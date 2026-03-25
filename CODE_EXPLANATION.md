# POTECH BCI Dashboard - Code Explanation

This document provides a step-by-step explanation of how `potech_dashboard.py` works. The code is structured into several main sections, each handling a specific part of the Brain-Computer Interface (BCI) pipeline.

---

## 1. Imports and Setup (Lines 1-62)
The script starts by importing standard Python libraries for concurrency (`threading`, `queue`), mathematics (`numpy`, `math`, `scipy.signal`), UI (`tkinter`), and plotting (`matplotlib`). 

**Key robust imports:**
- It tries to import `serial` for the ESP8266 connection. If it fails, it sets `SERIAL_AVAILABLE = False` and falls back to simulation mode.
- It tries to import Scikit-Learn (`sklearn`) for machine learning. If it fails, `ML_AVAILABLE = False` and the ML features are disabled.

## 2. User Configuration & Constants (Lines 63-91)
This section contains constants you can tweak:
- `PORT` and `BAUD`: Tell the script where to find the ESP8266 and how fast to talk to it.
- `SAMPLE_RATE` (100 Hz) and `BUFFER_SIZE` (512): Dictate how much data is collected before processing. A 512-sample buffer at 100 Hz means it looks at ~5 seconds of data at a time.
- `BANDS`: Defines the frequency ranges for the brainwaves:
  - **Delta** (0.5 - 4 Hz): Deep sleep
  - **Theta** (4 - 8 Hz): Drowsiness/meditation
  - **Alpha** (8 - 13 Hz): Relaxed/awake with closed eyes
  - **Beta**  (13 - 30 Hz): Active thinking/focus
  - **Gamma** (30 - 45 Hz): High-level cognitive processing

## 3. Shared State Variables (Lines 93-149)
Because the app uses multiple "threads" (one thread reading serial data, one processing it, and the main thread drawing the GUI), they need a way to share data safely.
- `queue.Queue`: Used to pass raw numbers from the Serial reader to the Processing loop.
- `deque` (Double-Ended Queues): Fast scrolling lists used to hold the recent history of raw signals, filtered signals, and band powers so they can be plotted.
- `_ml_label_0_features` / `_ml_label_1_features`: Lists holding the training data you record for the OFF (0) and ON (1) states.

## 4. CSV Logging (Lines 117-149)
When logging is enabled, `_open_log()` creates a file named `eeg_log_YYYYMMDD_HHMMSS.csv`.
- Every time new data is processed, `log_row` writes the timestamp, raw value, filtered value, the 5 band powers, and the current ML prediction to this file.

## 5. Signal Processing - DSP (Lines 151-240)
This is where the raw numbers from the ESP8266 get turned into brainwave data.

### `butter_bandpass_filter(data, lowcut, highcut, fs, order)`
Uses Scipy to create a digital filter that only lets frequencies between `lowcut` and `highcut` pass through, blocking everything else.

### `compute_band_power(data, band_lo, band_hi, fs)`
1. Takes the raw signal array.
2. Applies the `butter_bandpass_filter` for a specific brain band (e.g., Alpha: 8-13 Hz).
3. Squares the filtered values and averages them to calculate the "power" (energy) of that specific frequency band.

### `compute_fft_filtered(raw_buf, fs)`
This removes noise (like 50/60Hz AC mains hum or DC drift).
1. `np.fft.rfft`: Converts the signal from the "time domain" into the "frequency domain" using the Fast Fourier Transform (FFT).
2. `mask`: Finds all frequencies outside the 0.5 to 45 Hz range (which is where brain activity lives).
3. It forces the energy of those outside frequencies to 0.0.
4. `np.fft.irfft`: Converts the cleaned frequencies back into a normal waveform.

## 6. Serial & Simulation Data Sources (Lines 242-289)
These functions run in the background reading data endlessly.
- `serial_reader`: Reads a line from `COM3`, converts it to a float, and shoves it into the queue.
- `simulation_reader`: Used when the ESP is unplugged. It uses `math.sin` to mathematically generate a fake brainwave made of a 10Hz Alpha wave mixed with a 20Hz Beta wave, plus random noise. 

## 7. Machine Learning (Lines 291-340)

### `extract_features(raw_buf, fs)`
To teach the AI, we don't give it the raw squiggly lines. We give it simplified "features". It calculates the power of Delta, Theta, Alpha, Beta, and Gamma, and returns them as a 5-number list `[p_delta, p_theta, p_alpha, p_beta, p_gamma]`.

### `train_model(label0_feats, label1_feats, model_type)`
When you click Train:
1. It combines your OFF (`label0`) and ON (`label1`) recordings.
2. It looks at the dropdown to see which algorithm you picked (SVM, Random Forest, KNN, Logistic Regression).
3. `StandardScaler`: Normalizes the data so larger brainwaves (like Delta) don't overpower smaller ones (like Gamma).
4. `cross_val_score`: Tests the model against itself to estimate an accuracy %.
5. `pipeline.fit`: Trains the final algorithm to tell the difference between ON and OFF thoughts.

### `predict(features)`
Takes real-time feature arrays and asks the trained model "Is this a 0 or a 1?". 

## 8. Background Processing Loop (Lines 342-402)
This is the heart of the engine, running constantly in the background:
1. Drains the `queue` to get the latest raw samples.
2. Once it has enough samples, it calculates the `compute_fft_filtered` waveform.
3. It loops over the 5 `BANDS` and updates their current powers.
4. If you are recording ML data, it extracts the features and saves them.
5. Finally, it writes all this to the CSV file.

## 9. The Bulb UI Widget (Lines 404-453)
A custom Tkinter Canvas class `BulbWidget`. It draws a circle and lines (rays) around it.
- **OFF**: Dark circle, dark gray rays.
- **ON**: Bright yellow circle, bright yellow rays simulating a glowing light.
It also updates the text inside the bulb to say "OFF" or "ON".

## 10. The Main Dashboard App GUI (Lines 455-end)
The `PotechApp` class builds the window and tabs.

### Init (`__init__`)
Builds the Notebook (tabs system) containing:
1. **Live Signal Tab**: Raw signal plot, Filtered signal plot, and the live FFT frequency spectrum.
2. **EEG Bands Tab**: Five separate scrolling graphs for the power history of Delta, Theta, Alpha, Beta, and Gamma.
3. **ML Control Tab**: The Bulb, Training buttons, and ML model selector.

### The GUI Update Loop (`_update_gui`)
Runs every 30 milliseconds (controlled by `root.after(POLL_MS, self._update_gui)`).
Instead of doing heavy math (which would freeze the app), this loop simply reads the latest values computed by the background thread (`_current_raw`, `_current_bands`, etc.) and updates the labels, progress bars, and matplotlib graphs.

If the ML model is trained, it calls `predict()` on the current brainwaves and passes the result to `self.bulb.set_state()`.

---
**Summary:** Hardware → Serial Reader → Processing Thread (FFT/DSP) → Main Thread (GUI Graphics & File Logging).
