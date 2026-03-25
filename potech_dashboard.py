"""
POTECH - BCI EEG Dashboard
===========================
Final Year Project — Brain-Computer Interface
Single-channel EEG from ESP8266 via serial.

Features:
  • Live raw + FFT-filtered waveform
  • Live FFT spectrum
  • Live EEG band power (Delta, Theta, Alpha, Beta, Gamma)
  • Bandpass FFT noise removal
  • ML binary classifier (ON / OFF thought detection)
  • Digital bulb controlled by ML prediction
  • Simulation mode when ESP is not connected

Requirements:
  pip install pyserial numpy scipy matplotlib scikit-learn

Usage:
  python potech_dashboard.py
"""

# ─── stdlib ──────────────────────────────────────────────────────────────────
import threading
import time
import queue
import atexit
import math
import csv
import datetime
import os
from collections import deque

# ─── third-party ─────────────────────────────────────────────────────────────
import numpy as np
from scipy import signal as sp_signal
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import tkinter as tk
from tkinter import ttk, messagebox, font as tkfont

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("[WARN] pyserial not installed — simulation mode only.")

try:
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import cross_val_score
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    print("[WARN] scikit-learn not installed — ML features disabled.")

# ═══════════════════════════════════════════════════════════════════════════════
#  USER CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
PORT          = "COM3"       # Serial port for ESP8266
BAUD          = 9600         # Match Serial.begin() in ESP sketch — change if your ESP uses 115200
SAMPLE_RATE   = 100          # Assumed effective sample rate in Hz (adjust after measuring)
BUFFER_SIZE   = 512          # Rolling sample buffer (power of 2 for FFT)
PLOT_WINDOW   = 300          # Number of samples shown in waveform plots
BAND_HISTORY  = 200          # Number of band power samples to show in band graphs
POLL_MS       = 30           # GUI update interval in ms (~33 Hz)
THRESHOLD     = 80.0         # Simple threshold for threshold-based bulb (fallback)
MAX_SIGNAL    = 500.0        # Signal value mapped to full brightness (threshold mode)

# EEG frequency bands (Hz)
BANDS = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta":  (13.0, 30.0),
    "Gamma": (30.0, 45.0),
}

BAND_COLORS = {
    "Delta": "#5e81f4",
    "Theta": "#a78bfa",
    "Alpha": "#34d399",
    "Beta":  "#fbbf24",
    "Gamma": "#f87171",
}

# ═══════════════════════════════════════════════════════════════════════════════
#  SHARED STATE
# ═══════════════════════════════════════════════════════════════════════════════
raw_queue   = queue.Queue()
stop_event  = threading.Event()

# Rolling signal buffer (numpy) — written from reader thread, read by GUI
_buf_lock   = threading.Lock()
_raw_buffer = deque(maxlen=BUFFER_SIZE)   # raw ADC values
_time_buffer = deque(maxlen=PLOT_WINDOW)  # time axis for plots
_filt_buffer = deque(maxlen=PLOT_WINDOW)  # filtered values
_raw_plot    = deque(maxlen=PLOT_WINDOW)  # raw for plotting

# Band power histories
_band_history = {b: deque(maxlen=BAND_HISTORY) for b in BANDS}

# ML state
_ml_label_0_features = []   # features labelled "OFF"
_ml_label_1_features = []   # features labelled "ON"
_ml_model            = None  # trained pipeline
_ml_recording        = None  # None | 0 | 1
_ml_prediction       = None  # None | 0 | 1
_ml_accuracy         = None

# Current values (for display)
_current_raw      = 0.0
_current_filtered = 0.0
_current_bands    = {b: 0.0 for b in BANDS}
_sample_count     = 0
_sim_mode         = False

# ── CSV Logging ──────────────────────────────────────────────────────────────
_log_enabled  = True          # start logging immediately
_log_file     = None
_log_writer   = None
_log_path     = ""
_log_lock     = threading.Lock()

def _open_log():
    global _log_file, _log_writer, _log_path
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_path = os.path.join(r"d:\SDP", f"eeg_log_{ts}.csv")
    _log_file = open(_log_path, "w", newline="", encoding="utf-8")
    _log_writer = csv.writer(_log_file)
    _log_writer.writerow(["timestamp", "raw", "filtered",
                          "delta", "theta", "alpha", "beta", "gamma",
                          "ml_prediction"])
    _log_file.flush()
    print(f"[LOG] Logging to {_log_path}")

def _close_log():
    global _log_file, _log_writer
    with _log_lock:
        if _log_file:
            try:
                _log_file.flush()
                _log_file.close()
            except Exception:
                pass
            _log_file   = None
            _log_writer = None

def log_row(raw, filtered, bands, prediction):
    """Write one row to the CSV if logging is enabled."""
    if not _log_enabled or _log_writer is None:
        return
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    row = [ts, f"{raw:.2f}", f"{filtered:.2f}"] + \
          [f"{bands.get(b, 0.0):.4f}" for b in BANDS] + \
          [str(prediction) if prediction is not None else ""]
    with _log_lock:
        try:
            _log_writer.writerow(row)
        except Exception:
            pass

# ═══════════════════════════════════════════════════════════════════════════════
#  SIGNAL PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low  = max(lowcut  / nyq, 1e-6)
    high = min(highcut / nyq, 1.0 - 1e-6)
    if low >= high:
        return None, None
    b, a = sp_signal.butter(order, [low, high], btype='band')
    return b, a


def bandpass_filter(data_array, lowcut, highcut, fs, order=4):
    """Apply zero-phase butterworth bandpass to 1-D numpy array."""
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    if b is None:
        return np.zeros_like(data_array)
    if len(data_array) < 3 * (order + 1):
        return np.zeros_like(data_array)
    try:
        return sp_signal.filtfilt(b, a, data_array)
    except Exception:
        return np.zeros_like(data_array)


def compute_band_power(data_array, lowcut, highcut, fs):
    """RMS power of a frequency band in the signal."""
    filtered = bandpass_filter(data_array, lowcut, highcut, fs)
    if len(filtered) == 0:
        return 0.0
    return float(np.sqrt(np.mean(filtered ** 2)))


def extract_features(raw_buf, fs):
    """Return 5-element feature vector (band powers) for ML."""
    arr = np.array(raw_buf, dtype=float)
    # Remove DC offset
    arr = arr - np.mean(arr)
    feats = []
    for band, (lo, hi) in BANDS.items():
        feats.append(compute_band_power(arr, lo, hi, fs))
    return feats


def compute_fft_filtered(raw_buf, fs):
    """
    Apply FFT-based denoising:
      1. FFT the buffer
      2. Zero out components outside 0.5–45 Hz (brain-relevant range)
      3. Inverse FFT → filtered signal
    Returns last `PLOT_WINDOW` samples of filtered signal.
    """
    arr = np.array(raw_buf, dtype=float)
    arr = arr - np.mean(arr)
    N = len(arr)
    if N < 4:
        return arr

    # Compute FFT
    fft_vals = np.fft.rfft(arr)
    freqs    = np.fft.rfftfreq(N, d=1.0 / fs)

    # Zero out outside brain band
    mask = (freqs >= 0.5) & (freqs <= 45.0)
    fft_vals[~mask] = 0.0

    # iFFT
    filtered = np.fft.irfft(fft_vals, n=N)
    return filtered


# ═══════════════════════════════════════════════════════════════════════════════
#  SERIAL / SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════

def open_serial(port, baud):
    if not SERIAL_AVAILABLE:
        return None
    try:
        ser = serial.Serial(port, baud, timeout=1)
        time.sleep(2.0)
        print(f"[OK] Connected to {ser.name}")
        return ser
    except Exception as e:
        print(f"[WARN] Could not open {port}: {e}")
        return None


def serial_reader(ser, q, stop_ev):
    """Read lines from ESP, push floats to queue."""
    while not stop_ev.is_set():
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line:
                continue
            try:
                q.put(float(line))
            except ValueError:
                pass
        except Exception as e:
            print(f"[ERR] Serial read: {e}")
            time.sleep(0.1)


def simulation_reader(q, stop_ev):
    """
    Generate synthetic EEG-like signal when ESP not available.
    Mixes Alpha (~10 Hz) + Beta (~20 Hz) + noise.
    """
    t = 0.0
    dt = 1.0 / SAMPLE_RATE
    while not stop_ev.is_set():
        # Synthetic EEG: alpha + beta + noise
        alpha = 40 * math.sin(2 * math.pi * 10 * t)
        beta  = 20 * math.sin(2 * math.pi * 20 * t)
        theta =  8 * math.sin(2 * math.pi * 6  * t)
        noise = np.random.normal(0, 15)
        # Occasional spike to simulate artifact
        if np.random.random() < 0.01:
            noise += np.random.choice([-200, 200])
        val = 512 + alpha + beta + theta + noise
        q.put(float(val))
        t += dt
        time.sleep(dt)


# ═══════════════════════════════════════════════════════════════════════════════
#  ML MODEL
# ═══════════════════════════════════════════════════════════════════════════════

def train_model(label0_feats, label1_feats, model_type="SVM"):
    """Train selected classifier on collected feature vectors."""
    global _ml_model, _ml_accuracy
    if not ML_AVAILABLE:
        return False, "scikit-learn not installed"
    if len(label0_feats) < 5 or len(label1_feats) < 5:
        return False, "Need at least 5 samples per class"

    X = np.array(label0_feats + label1_feats)
    y = np.array([0] * len(label0_feats) + [1] * len(label1_feats))

    if model_type == "Random Forest":
        clf = RandomForestClassifier(n_estimators=100)
    elif model_type == "KNN":
        clf = KNeighborsClassifier(n_neighbors=min(3, len(y)//2))
    elif model_type == "Logistic Regression":
        clf = LogisticRegression(max_iter=1000)
    else:  # Default to SVM
        clf = SVC(kernel="rbf", C=1.0, probability=True)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clf),
    ])

    # Cross-val accuracy estimate
    try:
        scores = cross_val_score(pipeline, X, y, cv=min(5, len(y)//2), scoring="accuracy")
        acc = float(np.mean(scores))
    except Exception:
        acc = 0.0

    pipeline.fit(X, y)
    _ml_model    = pipeline
    _ml_accuracy = acc
    return True, acc


def predict(features):
    global _ml_model, _ml_prediction
    if _ml_model is None:
        return None
    try:
        pred = _ml_model.predict([features])[0]
        _ml_prediction = int(pred)
        return _ml_prediction
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  SIGNAL PROCESSING LOOP (runs in background thread)
# ═══════════════════════════════════════════════════════════════════════════════

def processing_loop(q, stop_ev):
    """
    Drain raw_queue, update signal buffers and band histories.
    Runs as a daemon thread so GUI stays responsive.
    """
    global _current_raw, _current_filtered, _current_bands, _sample_count
    global _ml_label_0_features, _ml_label_1_features

    t_idx = 0
    while not stop_ev.is_set():
        got_any = False
        while not q.empty():
            try:
                val = q.get_nowait()
            except queue.Empty:
                break

            with _buf_lock:
                _raw_buffer.append(val)
                _raw_plot.append(val)
                _time_buffer.append(t_idx)
            t_idx += 1
            _current_raw = val
            _sample_count += 1
            got_any = True

        if got_any and len(_raw_buffer) >= 16:
            with _buf_lock:
                raw_arr = np.array(_raw_buffer, dtype=float)

            # FFT-filtered signal
            filtered_arr = compute_fft_filtered(raw_arr, SAMPLE_RATE)
            fval = float(filtered_arr[-1]) if len(filtered_arr) else 0.0
            _current_filtered = fval
            with _buf_lock:
                _filt_buffer.append(fval)

            # Band powers
            for band, (lo, hi) in BANDS.items():
                pwr = compute_band_power(raw_arr, lo, hi, SAMPLE_RATE)
                _current_bands[band] = pwr
                _band_history[band].append(pwr)

            # ML feature collection (if recording)
            if _ml_recording is not None:
                feats = extract_features(raw_arr, SAMPLE_RATE)
                if _ml_recording == 0:
                    _ml_label_0_features.append(feats)
                elif _ml_recording == 1:
                    _ml_label_1_features.append(feats)

            # CSV logging
            log_row(_current_raw, _current_filtered,
                    _current_bands, _ml_prediction)

        time.sleep(0.005)


# ═══════════════════════════════════════════════════════════════════════════════
#  BULB WIDGET
# ═══════════════════════════════════════════════════════════════════════════════

class BulbWidget:
    """Tkinter canvas-based animated light bulb."""

    def __init__(self, parent, size=220):
        self.size = size
        s = size
        self.canvas = tk.Canvas(parent, width=s, height=s + 80,
                                bg="#0d1117", highlightthickness=0)
        self.canvas.pack(pady=10)

        # Glow halo
        self.halo = self.canvas.create_oval(
            s * 0.05, s * 0.05, s * 0.95, s * 0.95,
            fill="", outline="")

        # Bulb circle
        pad = s * 0.12
        self.bulb = self.canvas.create_oval(
            pad, pad, s - pad, s - pad,
            fill="#1a1a2e", outline="#555", width=2)

        # Filament cross
        cx, cy = s / 2, s / 2
        self.fil1 = self.canvas.create_line(
            cx - 10, cy - 15, cx + 10, cy + 15, fill="#333", width=2)
        self.fil2 = self.canvas.create_line(
            cx + 10, cy - 15, cx - 10, cy + 15, fill="#333", width=2)

        # Base
        bx1, by1 = s * 0.37, s * 0.82
        bx2, by2 = s * 0.63, s * 0.95
        self.canvas.create_rectangle(bx1, by1, bx2, by2,
                                     fill="#444", outline="#888", width=1)
        # Threads on base
        for i in range(3):
            y = by1 + (by2 - by1) * (i + 1) / 4
            self.canvas.create_line(bx1, y, bx2, y, fill="#666", width=1)

        # State label
        self.label = self.canvas.create_text(
            s / 2, s + 40, text="● OFF",
            fill="#555", font=("Consolas", 16, "bold"))

        self._state = False

    def set_on(self, on: bool):
        if on == self._state:
            return
        self._state = on
        s = self.size
        if on:
            # Yellow-white glow
            self.canvas.itemconfig(self.bulb, fill="#ffe680", outline="#ffcc00", width=2)
            self.canvas.itemconfig(self.halo, fill="#fff5a0", outline="#ffe680")
            self.canvas.itemconfig(self.fil1, fill="#ff9900", width=2)
            self.canvas.itemconfig(self.fil2, fill="#ff9900", width=2)
            self.canvas.itemconfig(self.label, text="● ON", fill="#ffd700")
        else:
            self.canvas.itemconfig(self.bulb, fill="#1a1a2e", outline="#555", width=2)
            self.canvas.itemconfig(self.halo, fill="", outline="")
            self.canvas.itemconfig(self.fil1, fill="#333", width=2)
            self.canvas.itemconfig(self.fil2, fill="#333", width=2)
            self.canvas.itemconfig(self.label, text="● OFF", fill="#555")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ═══════════════════════════════════════════════════════════════════════════════

class PotechApp:

    def __init__(self, root, sim_mode=False):
        self.root = root
        self.sim_mode = sim_mode
        root.title("POTECH — BCI EEG Dashboard")
        root.configure(bg="#0d1117")
        root.resizable(True, True)

        self._build_styles()
        self._build_layout()
        self._build_tab1_signal()
        self._build_tab2_bands()
        self._build_tab3_ml()

        # kick off periodic GUI update
        self.root.after(POLL_MS, self._update_gui)

    # ── Styles ────────────────────────────────────────────────────────────────

    def _build_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook",
                        background="#0d1117",
                        borderwidth=0)
        style.configure("TNotebook.Tab",
                        background="#161b22",
                        foreground="#8b949e",
                        padding=[16, 8],
                        font=("Consolas", 10, "bold"))
        style.map("TNotebook.Tab",
                  background=[("selected", "#1f6feb")],
                  foreground=[("selected", "#ffffff")])
        style.configure("TFrame", background="#0d1117")

    # ── Top layout ────────────────────────────────────────────────────────────

    def _build_layout(self):
        # Top header bar
        header = tk.Frame(self.root, bg="#0d1117")
        header.pack(fill="x", padx=10, pady=(10, 0))

        tk.Label(header,
                 text="⚡ POTECH",
                 font=("Consolas", 22, "bold"),
                 fg="#1f6feb", bg="#0d1117").pack(side="left")

        tk.Label(header,
                 text="Brain-Computer Interface — Final Year Project",
                 font=("Consolas", 10),
                 fg="#8b949e", bg="#0d1117").pack(side="left", padx=16)

        mode_color = "#f0883e" if self.sim_mode else "#3fb950"
        mode_text  = "● SIMULATION MODE" if self.sim_mode else "● LIVE (ESP8266)"
        self.mode_label = tk.Label(header, text=mode_text,
                                   font=("Consolas", 10, "bold"),
                                   fg=mode_color, bg="#0d1117")
        self.mode_label.pack(side="right")

        # Notebook (tabs)
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab1 = ttk.Frame(self.nb)
        self.tab2 = ttk.Frame(self.nb)
        self.tab3 = ttk.Frame(self.nb)

        self.nb.add(self.tab1, text="  📈 Live Signal  ")
        self.nb.add(self.tab2, text="  🧠 EEG Bands   ")
        self.nb.add(self.tab3, text="  🤖 ML Control  ")

    # ── TAB 1: Live Signal ───────────────────────────────────────────────────

    def _build_tab1_signal(self):
        self.fig1 = plt.Figure(figsize=(12, 7), facecolor="#0d1117")
        gs = gridspec.GridSpec(3, 1, figure=self.fig1,
                               hspace=0.55,
                               top=0.93, bottom=0.08, left=0.07, right=0.97)

        ax_raw   = self.fig1.add_subplot(gs[0])
        ax_filt  = self.fig1.add_subplot(gs[1])
        ax_fft   = self.fig1.add_subplot(gs[2])

        self.ax_raw  = ax_raw
        self.ax_filt = ax_filt
        self.ax_fft  = ax_fft

        for ax, title, color in [
            (ax_raw,  "Raw EEG Signal (ADC)", "#58a6ff"),
            (ax_filt, "FFT-Filtered Signal (0.5–45 Hz)", "#3fb950"),
            (ax_fft,  "FFT Spectrum",          "#ffa657"),
        ]:
            ax.set_facecolor("#161b22")
            ax.set_title(title, color="#c9d1d9", fontsize=10, pad=4)
            ax.tick_params(colors="#8b949e", labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")
            ax.xaxis.label.set_color("#8b949e")
            ax.yaxis.label.set_color("#8b949e")

        ax_raw.set_ylabel("ADC Value")
        ax_filt.set_ylabel("μV (rel.)")
        ax_fft.set_ylabel("Magnitude")
        ax_fft.set_xlabel("Frequency (Hz)")

        # Initial empty lines
        self.line_raw,  = ax_raw.plot([], [], color="#58a6ff", lw=1.0)
        self.line_filt, = ax_filt.plot([], [], color="#3fb950", lw=1.0)
        self.line_fft,  = ax_fft.plot([], [], color="#ffa657", lw=1.2)

        # Band region shading on FFT plot
        band_alphas = {"Delta": 0.12, "Theta": 0.12, "Alpha": 0.15,
                       "Beta": 0.12, "Gamma": 0.10}
        for band, (lo, hi) in BANDS.items():
            ax_fft.axvspan(lo, hi, alpha=band_alphas[band],
                           color=BAND_COLORS[band], label=band)
        ax_fft.legend(loc="upper right", fontsize=7,
                      facecolor="#161b22", labelcolor="#c9d1d9",
                      edgecolor="#30363d")

        canvas = FigureCanvasTkAgg(self.fig1, master=self.tab1)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas1 = canvas

        # Quick stats bar
        stats_frame = tk.Frame(self.tab1, bg="#161b22")
        stats_frame.pack(fill="x", padx=4, pady=(0, 4))

        self.lbl_raw_val   = self._stat_label(stats_frame, "Raw:",      "#58a6ff")
        self.lbl_filt_val  = self._stat_label(stats_frame, "Filtered:", "#3fb950")
        self.lbl_sample_ct = self._stat_label(stats_frame, "Samples:",  "#8b949e")

    def _stat_label(self, parent, prefix, color):
        f = tk.Frame(parent, bg="#161b22")
        f.pack(side="left", padx=16, pady=4)
        tk.Label(f, text=prefix, fg="#8b949e", bg="#161b22",
                 font=("Consolas", 9)).pack(side="left")
        lbl = tk.Label(f, text="---", fg=color, bg="#161b22",
                       font=("Consolas", 9, "bold"))
        lbl.pack(side="left", padx=4)
        return lbl

    # ── TAB 2: EEG Bands ────────────────────────────────────────────────────

    def _build_tab2_bands(self):
        self.fig2  = plt.Figure(figsize=(12, 8), facecolor="#0d1117")
        self.axes2 = {}
        gs = gridspec.GridSpec(5, 1, figure=self.fig2,
                               hspace=0.75,
                               top=0.95, bottom=0.06, left=0.07, right=0.97)

        self.lines2 = {}
        for i, (band, (lo, hi)) in enumerate(BANDS.items()):
            ax = self.fig2.add_subplot(gs[i])
            ax.set_facecolor("#161b22")
            ax.set_title(f"{band} ({lo}–{hi} Hz)",
                         color=BAND_COLORS[band], fontsize=9, pad=3)
            ax.set_ylabel("Power", color="#8b949e", fontsize=8)
            ax.tick_params(colors="#8b949e", labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")
            line, = ax.plot([], [], color=BAND_COLORS[band], lw=1.2)
            self.axes2[band] = ax
            self.lines2[band] = line

        canvas = FigureCanvasTkAgg(self.fig2, master=self.tab2)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas2 = canvas

        # Band value labels
        bvals_frame = tk.Frame(self.tab2, bg="#161b22")
        bvals_frame.pack(fill="x", padx=4, pady=(0, 4))
        self.band_val_labels = {}
        for band in BANDS:
            f = tk.Frame(bvals_frame, bg="#161b22")
            f.pack(side="left", padx=14, pady=3)
            tk.Label(f, text=band, fg=BAND_COLORS[band], bg="#161b22",
                     font=("Consolas", 9, "bold")).pack()
            lbl = tk.Label(f, text="0.00", fg="#c9d1d9", bg="#161b22",
                           font=("Consolas", 9))
            lbl.pack()
            self.band_val_labels[band] = lbl

    # ── TAB 3: ML Control ───────────────────────────────────────────────────

    def _build_tab3_ml(self):
        # Split: left = controls, right = bulb
        pane = tk.Frame(self.tab3, bg="#0d1117")
        pane.pack(fill="both", expand=True)

        left  = tk.Frame(pane, bg="#0d1117")
        right = tk.Frame(pane, bg="#0d1117")
        left.pack(side="left",  fill="both", expand=True, padx=(10, 5), pady=10)
        right.pack(side="right", fill="both", expand=True, padx=(5, 10), pady=10)

        # ── Left: training controls ──────────────────────────────────────
        tk.Label(left, text="🧠 Binary Thought Classification",
                 font=("Consolas", 13, "bold"),
                 fg="#1f6feb", bg="#0d1117").pack(anchor="w", pady=(0, 10))

        # Instructions
        instr = (
            "Step 1 ›  Click 'Record ON' → focus / imagine turning bulb ON  (≥10 sec)\n"
            "Step 2 ›  Click 'Record OFF' → relax / imagine bulb OFF  (≥10 sec)\n"
            "Step 3 ›  Click 'Train Model' to fit the classifier\n"
            "Step 4 ›  Watch the bulb respond to your thoughts!"
        )
        tk.Label(left, text=instr, justify="left",
                 font=("Consolas", 9),
                 fg="#8b949e", bg="#0d1117",
                 wraplength=420).pack(anchor="w", pady=(0, 14))

        # Record ON
        self.btn_rec_on = tk.Button(
            left, text="🧠  Record ON  (0 samples)",
            command=self._toggle_record_on,
            bg="#0d4b2e", fg="#3fb950", activebackground="#196830",
            font=("Consolas", 11, "bold"), bd=0, padx=12, pady=8,
            cursor="hand2", relief="flat")
        self.btn_rec_on.pack(fill="x", pady=4)

        # Record OFF
        self.btn_rec_off = tk.Button(
            left, text="💤  Record OFF  (0 samples)",
            command=self._toggle_record_off,
            bg="#2d1b00", fg="#ffa657", activebackground="#5a3500",
            font=("Consolas", 11, "bold"), bd=0, padx=12, pady=8,
            cursor="hand2", relief="flat")
        self.btn_rec_off.pack(fill="x", pady=4)

        # Clear data
        tk.Button(
            left, text="🗑  Clear Training Data",
            command=self._clear_data,
            bg="#161b22", fg="#8b949e", activebackground="#21262d",
            font=("Consolas", 9), bd=0, padx=10, pady=6,
            cursor="hand2", relief="flat").pack(fill="x", pady=4)

        # ── Model Selector ──
        model_frame = tk.Frame(left, bg="#0d1117")
        model_frame.pack(fill="x", pady=(10, 2))
        tk.Label(model_frame, text="Model:", font=("Consolas", 9),
                 fg="#8b949e", bg="#0d1117").pack(side="left")

        self.combo_model = ttk.Combobox(
            model_frame, values=["SVM", "Random Forest", "KNN", "Logistic Regression"],
            state="readonly", width=18, font=("Consolas", 9))
        self.combo_model.current(0)  # Default SVM
        self.combo_model.pack(side="left", padx=5)

        # Train
        self.btn_train = tk.Button(
            left, text="🤖  Train Model",
            command=self._train_model,
            bg="#0d2045", fg="#79c0ff", activebackground="#1a3a7a",
            font=("Consolas", 12, "bold"), bd=0, padx=12, pady=10,
            cursor="hand2", relief="flat",
            state="disabled")
        self.btn_train.pack(fill="x", pady=(10, 4))

        # Status / accuracy
        self.lbl_train_status = tk.Label(
            left, text="No model trained yet.",
            font=("Consolas", 9), fg="#8b949e", bg="#0d1117")
        self.lbl_train_status.pack(anchor="w", pady=4)

        # Separator
        tk.Frame(left, bg="#30363d", height=1).pack(fill="x", pady=10)

        # Prediction label
        tk.Label(left, text="Current Prediction:",
                 font=("Consolas", 9), fg="#8b949e", bg="#0d1117").pack(anchor="w")
        self.lbl_prediction = tk.Label(
            left, text="—",
            font=("Consolas", 24, "bold"),
            fg="#555", bg="#0d1117")
        self.lbl_prediction.pack(anchor="w", pady=4)

        # Band power readout in ML tab
        tk.Label(left, text="Band Powers:",
                 font=("Consolas", 9), fg="#8b949e", bg="#0d1117").pack(anchor="w", pady=(10, 2))

        self.ml_band_labels = {}
        for band in BANDS:
            f = tk.Frame(left, bg="#0d1117")
            f.pack(fill="x", pady=1)
            tk.Label(f, text=f"{band:6s}", width=8, anchor="w",
                     font=("Consolas", 9, "bold"),
                     fg=BAND_COLORS[band], bg="#0d1117").pack(side="left")
            bar_frame = tk.Frame(f, bg="#161b22", height=10, width=200)
            bar_frame.pack(side="left", padx=(4, 8))
            bar_inner = tk.Frame(bar_frame, bg=BAND_COLORS[band], height=10, width=0)
            bar_inner.place(x=0, y=0)
            lbl = tk.Label(f, text="0.00", fg="#c9d1d9", bg="#0d1117",
                           font=("Consolas", 9), width=7)
            lbl.pack(side="left")
            self.ml_band_labels[band] = (lbl, bar_inner, bar_frame)

        # ── Right: bulb ───────────────────────────────────────────────────
        tk.Label(right, text="Digital Bulb",
                 font=("Consolas", 11, "bold"),
                 fg="#8b949e", bg="#0d1117").pack(pady=(0, 4))

        self.bulb = BulbWidget(right, size=200)

        self.lbl_control_mode = tk.Label(
            right, text="Mode: Threshold (train model to enable ML)",
            font=("Consolas", 8), fg="#8b949e", bg="#0d1117",
            wraplength=220, justify="center")
        self.lbl_control_mode.pack(pady=6)

        self.lbl_raw_ml = tk.Label(
            right, text="Raw: ---\nFiltered: ---",
            font=("Consolas", 9), fg="#58a6ff", bg="#0d1117",
            justify="center")
        self.lbl_raw_ml.pack(pady=4)

        # ── Logging toggle (below bulb) ──
        tk.Frame(right, bg="#30363d", height=1).pack(fill="x", pady=8)

        self.btn_log = tk.Button(
            right, text="⏺  Logging: ON",
            command=self._toggle_logging,
            bg="#0d3320", fg="#3fb950", activebackground="#0f4026",
            font=("Consolas", 9, "bold"), bd=0, padx=10, pady=6,
            cursor="hand2", relief="flat")
        self.btn_log.pack(fill="x", pady=2)

        self.lbl_log_path = tk.Label(
            right, text=f"File: {_log_path}",
            font=("Consolas", 7), fg="#484f58", bg="#0d1117",
            wraplength=220, justify="center")
        self.lbl_log_path.pack(pady=2)

    def _toggle_logging(self):
        global _log_enabled
        _log_enabled = not _log_enabled
        if _log_enabled:
            _open_log()
            self.btn_log.config(text="⏺  Logging: ON", bg="#0d3320", fg="#3fb950")
        else:
            _close_log()
            self.btn_log.config(text="⏺  Logging: OFF", bg="#1c1c1c", fg="#555")
        self.lbl_log_path.config(text=f"File: {_log_path}")

    def _toggle_record_on(self):
        global _ml_recording
        if _ml_recording == 1:
            # Stop
            _ml_recording = None
            self.btn_rec_on.config(
                text=f"🧠  Record ON  ({len(_ml_label_1_features)} samples)",
                bg="#0d4b2e")
            self._check_train_ready()
        else:
            # Start recording ON; stop OFF recording if it was running
            _ml_recording = 1
            self.btn_rec_on.config(text="⏹  Stop Recording ON", bg="#0f2d17")
            self.btn_rec_off.config(
                text=f"💤  Record OFF  ({len(_ml_label_0_features)} samples)",
                bg="#2d1b00")

    def _toggle_record_off(self):
        global _ml_recording
        if _ml_recording == 0:
            _ml_recording = None
            self.btn_rec_off.config(
                text=f"💤  Record OFF  ({len(_ml_label_0_features)} samples)",
                bg="#2d1b00")
            self._check_train_ready()
        else:
            _ml_recording = 0
            self.btn_rec_off.config(text="⏹  Stop Recording OFF", bg="#3a2200")
            self.btn_rec_on.config(
                text=f"🧠  Record ON  ({len(_ml_label_1_features)} samples)",
                bg="#0d4b2e")

    def _check_train_ready(self):
        if (len(_ml_label_0_features) >= 5 and
                len(_ml_label_1_features) >= 5 and ML_AVAILABLE):
            self.btn_train.config(state="normal")
        else:
            self.btn_train.config(state="disabled")


    def _clear_data(self):
        global _ml_label_0_features, _ml_label_1_features, _ml_model, _ml_prediction
        _ml_label_0_features = []
        _ml_label_1_features = []
        _ml_model            = None
        _ml_prediction       = None
        self.btn_train.config(state="disabled")
        self.btn_rec_on.config(text="🧠  Record ON  (0 samples)")
        self.btn_rec_off.config(text="💤  Record OFF  (0 samples)")
        self.lbl_train_status.config(text="Training data cleared.")
        self.lbl_prediction.config(text="—", fg="#555")
        self.lbl_control_mode.config(
            text="Mode: Threshold (train model to enable ML)")

    def _train_model(self):
        if _ml_recording is not None:
            messagebox.showinfo("Wait", "Stop recording before training.")
            return

        model_type = self.combo_model.get()
        self.lbl_train_status.config(text=f"Training {model_type}...", fg="#8b949e")
        self.root.update_idletasks() # Update GUI to show "Training..."

        ok, result = train_model(_ml_label_0_features, _ml_label_1_features, model_type)
        if ok:
            acc = result
            self.lbl_train_status.config(
                text=f"✅ Model trained!  Cross-val accuracy: {acc:.0%}  |  "
                     f"({len(_ml_label_0_features)} OFF + {len(_ml_label_1_features)} ON samples)",
                fg="#3fb950")
            self.lbl_control_mode.config(text="Mode: ML Prediction  (SVM + band features)")
        else:
            self.lbl_train_status.config(text=f"❌ Training failed: {result}", fg="#f85149")

    # ── Main GUI update loop ──────────────────────────────────────────────────

    def _update_gui(self):
        self._update_tab1()
        self._update_tab2()
        self._update_tab3()
        self.root.after(POLL_MS, self._update_gui)

    def _update_tab1(self):
        with _buf_lock:
            raw_arr  = np.array(_raw_plot,  dtype=float)
            filt_arr = np.array(_filt_buffer, dtype=float)

        n = len(raw_arr)
        if n < 4:
            return

        x_raw  = np.arange(n)
        x_filt = np.arange(len(filt_arr))

        # Raw waveform
        self.line_raw.set_data(x_raw, raw_arr)
        self.ax_raw.set_xlim(0, max(n, PLOT_WINDOW))
        if n > 1:
            mn, mx = raw_arr.min(), raw_arr.max()
            pad = max((mx - mn) * 0.1, 5)
            self.ax_raw.set_ylim(mn - pad, mx + pad)

        # Filtered waveform
        if len(filt_arr) > 1:
            self.line_filt.set_data(x_filt, filt_arr)
            self.ax_filt.set_xlim(0, max(len(filt_arr), PLOT_WINDOW))
            mn2, mx2 = filt_arr.min(), filt_arr.max()
            pad2 = max((mx2 - mn2) * 0.1, 2)
            self.ax_filt.set_ylim(mn2 - pad2, mx2 + pad2)

        # FFT spectrum
        if n >= 16:
            detrended = raw_arr - np.mean(raw_arr)
            win = np.hanning(n)
            fft_mag = np.abs(np.fft.rfft(detrended * win))
            freqs   = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
            # Only plot up to 50 Hz
            mask = freqs <= 50.0
            self.line_fft.set_data(freqs[mask], fft_mag[mask])
            self.ax_fft.set_xlim(0, 50)
            if fft_mag[mask].max() > 0:
                self.ax_fft.set_ylim(0, fft_mag[mask].max() * 1.15)

        self.canvas1.draw_idle()

        # Stats bar
        self.lbl_raw_val.config(  text=f"{_current_raw:.1f}")
        self.lbl_filt_val.config( text=f"{_current_filtered:.2f}")
        self.lbl_sample_ct.config(text=f"{_sample_count}")

    def _update_tab2(self):
        changed = False
        for band in BANDS:
            hist = list(_band_history[band])
            if not hist:
                continue
            x = np.arange(len(hist))
            self.lines2[band].set_data(x, hist)
            ax = self.axes2[band]
            ax.set_xlim(0, max(len(hist), BAND_HISTORY))
            mn, mx = min(hist), max(hist)
            pad = max((mx - mn) * 0.15, 0.01)
            ax.set_ylim(max(0, mn - pad), mx + pad)
            self.band_val_labels[band].config(text=f"{_current_bands[band]:.3f}")
            changed = True

        if changed:
            self.canvas2.draw_idle()

    def _update_tab3(self):
        # Band power bars
        max_pwr = max(_current_bands.values()) if _current_bands else 1.0
        if max_pwr == 0:
            max_pwr = 1.0
        for band, (lbl, bar_inner, bar_frame) in self.ml_band_labels.items():
            pwr  = _current_bands[band]
            lbl.config(text=f"{pwr:.3f}")
            bar_w = int((pwr / max_pwr) * bar_frame.winfo_width())
            bar_inner.place(x=0, y=0, width=bar_w, height=10)

        # Record button sample counts
        global _ml_recording
        if _ml_recording != 1:
            self.btn_rec_on.config(
                text=f"🧠  Record ON  ({len(_ml_label_1_features)} samples)")
        if _ml_recording != 0:
            self.btn_rec_off.config(
                text=f"💤  Record OFF  ({len(_ml_label_0_features)} samples)")
        self._check_train_ready()

        # ML prediction
        if _ml_model is not None:
            feats = list(_current_bands.values())
            pred  = predict(feats)
            if pred == 1:
                self.lbl_prediction.config(text="ON  🟡", fg="#ffd700")
                self.bulb.set_on(True)
            else:
                self.lbl_prediction.config(text="OFF ⚫", fg="#555")
                self.bulb.set_on(False)
        else:
            # Fallback: threshold on raw
            on = abs(_current_raw) >= THRESHOLD
            self.bulb.set_on(on)
            self.lbl_prediction.config(text="—", fg="#555")

        # Raw / filtered readout
        self.lbl_raw_ml.config(
            text=f"Raw: {_current_raw:.1f}\nFiltered: {_current_filtered:.2f}")


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def run():
    global _sim_mode

    # Try serial first
    ser  = None
    sim  = False

    if SERIAL_AVAILABLE:
        ser = open_serial(PORT, BAUD)

    if ser is None:
        print("[INFO] Running in SIMULATION mode (no ESP connected).")
        sim = True
        _sim_mode = True

    # Start reader thread
    if sim:
        reader_thread = threading.Thread(
            target=simulation_reader, args=(raw_queue, stop_event), daemon=True)
    else:
        reader_thread = threading.Thread(
            target=serial_reader, args=(ser, raw_queue, stop_event), daemon=True)
    reader_thread.start()

    # Start processing thread
    proc_thread = threading.Thread(
        target=processing_loop, args=(raw_queue, stop_event), daemon=True)
    proc_thread.start()

    # Build GUI
    root = tk.Tk()
    app  = PotechApp(root, sim_mode=sim)

    # Open CSV log immediately
    _open_log()

    _closed = [False]

    def on_close():
        if _closed[0]:
            return
        _closed[0] = True
        stop_event.set()
        _close_log()
        if ser and ser.is_open:
            try:
                ser.close()
            except Exception:
                pass
        plt.close("all")
        try:
            root.destroy()
        except Exception:
            pass

    root.protocol("WM_DELETE_WINDOW", on_close)
    atexit.register(on_close)

    root.geometry("1200x820")
    root.mainloop()


if __name__ == "__main__":
    run()
