# POTECH BCI - Machine Learning Explanation

The POTECH BCI Dashboard uses supervised **Machine Learning (ML)** to translate raw brainwave data into a simple binary command: "Turn Bulb ON" or "Turn Bulb OFF".

This document explains the ML pipeline, the types of models available, and the mathematics behind how they make predictions.

---

## 1. Feature Extraction (The Input Data)
Machine learning models struggle with raw, wavy lines of data. If you feed an ML model 500 random voltage numbers, it won't know what to look for.

Instead, we perform **Feature Extraction**. 
In the `extract_features` function, we take the raw data and calculate the Power (energy) of the five frequency bands (as explained in the Math document).

The input to the ML model is just an array of five numbers:
`[Delta_Power, Theta_Power, Alpha_Power, Beta_Power, Gamma_Power]`

### Example:
- **Relaxed State ("OFF"):** `[8.2, 5.1, 15.6, 2.1, 0.4]` (High Alpha, low Beta)
- **Focused State ("ON"):**  `[2.1, 1.1, 4.3, 18.5, 3.2]` (Low Alpha, high Beta)

By giving the model these 5 distinct numbers, the mathematical problem becomes much simpler.

---

## 2. The Training Pipeline (`train_model`)
When you record your completely relaxed state (OFF) and your intensely focused state (ON), you are building a dataset. When you click "Train", the data goes through a two-step `Pipeline`:

### Step A: The StandardScaler
Brainwaves operate on vastly different scales. Delta waves (deep sleep) physically produce much larger voltage swings than Gamma waves (high-level thinking).
If we don't scale the data, the ML model will think Delta is the only important feature just because its numbers are physically larger.

The `StandardScaler` calculates the Mean and Standard Deviation for every feature, and shrinks/stretches them so that every brain band has a Mean of 0 and a Variance of 1. Now, a tiny spike in Gamma is treated with the same mathematical respect as a giant spike in Delta.

### Step B: The Classifier
The scaled data is then passed to the chosen mathematical classifier algorithm. The dashboard allows you to select between four models:

#### 1. Support Vector Machine (SVM) - The Default
- **How it works:** Imagine plotting your 5 "OFF" band powers as blue dots in a 5-Dimensional space, and your "ON" features as red dots. The SVM tries to draw a mathematical boundary (a "hyperplane") right down the middle, separating the red dots from the blue dots as widely as possible.
- **Kernel Trick (RBF):** We use the Radial Basis Function (RBF) kernel. If the red and blue dots are hopelessly mixed together and can't be separated by a flat sheet of paper, the RBF kernel bends and warps the 5D space until a clean, curving boundary can be drawn between the two states.
- **Best For:** Complex, overlapping brainwave states. It's the industry standard for EEG classification.

#### 2. Random Forest
- **How it works:** It builds 100 random "Decision Trees." A decision tree asks simple questions like: *"Is Alpha > 2.5? If yes, is Beta < 1.0?"* until it reaches a conclusion.
- During training, it creates 100 slightly different, randomized trees.
- When predicting, all 100 trees vote on whether the brain is in the "ON" or "OFF" state. The majority wins.
- **Best For:** If your "ON" state and "OFF" state rely on very specific, rigid thresholds (e.g., "ON only happens when Beta spikes exactly while Alpha drops").

#### 3. K-Nearest Neighbors (KNN)
- **How it works:** It literally just memorizes all your recorded training data. 
- When predicting a new live sample, it measures the mathematical distance (Euclidean distance) in 5D space from the new live sample to all the recorded samples. 
- It looks at its `K` nearest neighbors (e.g., the 3 closest recorded dots). If 2 of those neighbors were recorded during "ON", and 1 was recorded during "OFF", it predicts "ON".
- **Best For:** Very distinct, wildly different training data. If your ON and OFF states look identical to the naked eye, KNN will fail.

#### 4. Logistic Regression
- **How it works:** This is the simplest model. It assigns a strict mathematical weight (multiplier) to each of the 5 bands. 
- `Prediction = (W1 * Delta) + (W2 * Theta) + (W3 * Alpha) + (W4 * Beta) + (W5 * Gamma) + Bias`
- If the final calculated number translates to > 50% probability, it picks ON. Otherwise, OFF.
- **Best For:** Providing a fast, reliable baseline. If Logistic Regression gets 95% accuracy on your brain, it means your ON state is extremely clean and linearly separable from your OFF state.

---

## 3. Real-Time Prediction (`predict()`)
Once the model is trained:
1. Every 30 milliseconds, the dashboard calculates the current 5 band powers.
2. It pushes them through the `StandardScaler` to normalize them exactly as it did during training.
3. It hands them to the trained classifier.
4. The classifier instantly outputs `0` or `1`.
5. The digital bulb receives this number and turns gray (0) or bright yellow (1).
