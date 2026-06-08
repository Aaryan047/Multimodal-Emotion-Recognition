import os
import numpy as np
import pickle
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import librosa
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.utils.class_weight import compute_sample_weight
import joblib


# =========================
# MANUAL SMOTE
# No external dependencies — pure numpy interpolation.
# Returns X, y unchanged if classes are already balanced.
# =========================

def manual_smote(X, y, random_state=42):
    rng             = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    n_to_generate   = counts.max() - counts.min()

    if n_to_generate == 0:
        return X, y

    minority_class = classes[np.argmin(counts)]
    X_minority     = X[y == minority_class]
    synthetic      = []

    for _ in range(n_to_generate):
        idx   = rng.integers(0, len(X_minority))
        neigh = rng.integers(0, len(X_minority))
        gap   = rng.random()
        synthetic.append(
            X_minority[idx] + gap * (X_minority[neigh] - X_minority[idx])
        )

    X_balanced = np.vstack([X, np.array(synthetic)])
    y_balanced = np.concatenate([y, np.array([minority_class] * n_to_generate)])
    return X_balanced, y_balanced


# =========================
# RANDOM UNDERSAMPLING
# Reduces the majority class to match the minority class count.
# No synthetic data — uses only real samples.
# Returns X, y unchanged if classes are already balanced.
# =========================

def random_undersample(X, y, random_state=42):
    rng             = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    n_to_keep       = counts.min()

    X_resampled, y_resampled = [], []
    for cls in classes:
        idx    = np.where(y == cls)[0]
        chosen = rng.choice(idx, size=n_to_keep, replace=False)
        X_resampled.append(X[chosen])
        y_resampled.append(y[chosen])

    X_out = np.vstack(X_resampled)
    y_out = np.concatenate(y_resampled)

    # Shuffle so classes aren't in blocks
    shuffle_idx = rng.permutation(len(y_out))
    return X_out[shuffle_idx], y_out[shuffle_idx]


# =========================
# PATHS
# =========================

BASE = r"D:\College Resourcez\Sem 4 Resources\Machine Learning\VSC\Emotion_Detection"

speech_path = os.path.join(BASE, "Speech")
eeg_path    = os.path.join(BASE, "EEG")
mri2_path   = os.path.join(BASE, "MRI")
save_dir    = os.path.join(BASE, "saved_models")
os.makedirs(save_dir, exist_ok=True)

CLASSES           = ["happy", "sad"]
CONFIDENCE_FLOOR  = 0.15
SPEECH_MIN_WEIGHT = 0.50   # Speech always holds at least this share of fusion weight
PRIOR_DAMPING     = 0.3    # 0.0 = uniform prior (no opinion), 1.0 = raw prior


# =========================
# SPEECH FEATURES
# MFCCs + chroma + ZCR + RMS + spectral centroid + mel → 120-dim
# =========================

def extract_audio_features(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)

    mfcc        = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean   = np.mean(mfcc, axis=1)
    mfcc_std    = np.std(mfcc, axis=1)

    chroma      = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    chroma_std  = np.std(chroma, axis=1)

    zcr         = librosa.feature.zero_crossing_rate(y)
    zcr_mean    = np.mean(zcr)
    zcr_std     = np.std(zcr)

    rms         = librosa.feature.rms(y=y)
    rms_mean    = np.mean(rms)
    rms_std     = np.std(rms)

    sc          = librosa.feature.spectral_centroid(y=y, sr=sr)
    sc_mean     = np.mean(sc)
    sc_std      = np.std(sc)

    mel         = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=32)
    mel_mean    = np.mean(mel, axis=1)
    mel_std     = np.std(mel, axis=1)

    return np.hstack([
        mfcc_mean, mfcc_std,        # 26
        chroma_mean, chroma_std,    # 24
        zcr_mean, zcr_std,          # 2
        rms_mean, rms_std,          # 2
        sc_mean, sc_std,            # 2
        mel_mean, mel_std           # 64
    ])   # 120-dim


def get_emotion(filename):
    parts = filename.split("-")
    if len(parts) < 3:
        return None
    code = parts[2]
    if code == "03":
        return "happy"
    elif code == "04":
        return "sad"
    return None


X_speech, y_speech = [], []

actors = sorted(os.listdir(speech_path))[:24]
for actor in actors:
    actor_path = os.path.join(speech_path, actor)
    if not os.path.isdir(actor_path):
        continue
    for file in os.listdir(actor_path):
        try:
            label = get_emotion(file)
            if label is None:
                continue
            features = extract_audio_features(os.path.join(actor_path, file))
            X_speech.append(features)
            y_speech.append(label)
        except Exception as e:
            print(f"[Speech] Skipping {file}: {e}")

X_speech = np.array(X_speech)
y_speech = np.array(y_speech)
print(f"[Speech] {len(X_speech)} samples loaded.  Feature dim: {X_speech.shape[1]}")
unique, counts = np.unique(y_speech, return_counts=True)
print(f"[Speech] Class distribution: { dict(zip(unique, counts)) }")


# =========================
# EEG FEATURES
# Per-channel band powers + time-domain stats + frontal asymmetry → 353-dim
# =========================

X_eeg, y_eeg = [], []


def valence_to_emotion(v):
    """
    v=5 included as sad — DEAP paper found valence 5 leans sad on average.
    Reclaims ~15-20% more training samples with minimal label noise.
    """
    if v >= 6:
        return "happy"
    elif v <= 5:
        return "sad"
    return None


def split_into_windows(signal, num_windows=10):
    length      = signal.shape[1]
    window_size = length // num_windows
    windows     = []
    for i in range(num_windows):
        start = i * window_size
        windows.append(signal[:, start:start + window_size])
    return windows


def extract_eeg_band_powers(trial, sf=128):
    """
    trial: (40 channels, N samples) — DEAP format.
    First 32 EEG channels only.
    11 features × 32 channels + 1 frontal asymmetry = 353-dim.

    Frontal Asymmetry Index (FAI) = alpha_F4 − alpha_F3
      DEAP layout: F3 = ch index 2, F4 = ch index 3
      Positive FAI → right frontal dominance → negative valence (sad)
      Negative FAI → left frontal dominance  → positive valence (happy)
    """
    all_features      = []
    alpha_per_channel = []

    for channel in trial[:32]:
        fft_vals = np.log1p(np.abs(np.fft.rfft(channel)) ** 2)
        freqs    = np.fft.rfftfreq(len(channel), d=1 / sf)

        delta = np.mean(fft_vals[(freqs >= 0.5) & (freqs < 4)])
        theta = np.mean(fft_vals[(freqs >= 4)   & (freqs < 8)])
        alpha = np.mean(fft_vals[(freqs >= 8)   & (freqs < 13)])
        beta  = np.mean(fft_vals[(freqs >= 13)  & (freqs < 30)])
        gamma = np.mean(fft_vals[(freqs >= 30)  & (freqs < 45)])

        alpha_per_channel.append(alpha)

        alpha_beta_ratio  = alpha / (beta  + 1e-6)
        theta_alpha_ratio = theta / (alpha + 1e-6)

        ch_norm = (channel - np.mean(channel)) / (np.std(channel) + 1e-6)
        mean_td = float(np.mean(ch_norm))
        std_td  = float(np.std(ch_norm))
        skew_td = float(np.mean(ch_norm ** 3) / (np.std(ch_norm) ** 3 + 1e-6))
        kurt_td = float(np.mean(ch_norm ** 4) / (np.std(ch_norm) ** 4 + 1e-6))

        all_features.extend([
            delta, theta, alpha, beta, gamma,
            alpha_beta_ratio, theta_alpha_ratio,
            mean_td, std_td, skew_td, kurt_td
        ])

    frontal_asymmetry = alpha_per_channel[3] - alpha_per_channel[2]
    all_features.append(frontal_asymmetry)

    return np.array(all_features)   # 353-dim


# =========================
# LOAD EEG DATA
# =========================

for i in range(1, 33):
    file_path = os.path.join(eeg_path, f"s{i:02d}.dat")
    try:
        with open(file_path, "rb") as f:
            data = pickle.load(f, encoding="latin1")
    except FileNotFoundError:
        print(f"[EEG] File not found: {file_path}, skipping.")
        continue

    eeg_data = data["data"]
    labels   = data["labels"]

    for j in range(len(eeg_data)):
        try:
            label = valence_to_emotion(labels[j][0])
            if label is None:
                continue
            for w in split_into_windows(eeg_data[j], num_windows=10):
                X_eeg.append(extract_eeg_band_powers(w))
                y_eeg.append(label)
        except Exception as e:
            print(f"[EEG] Skipping trial {j} in s{i:02d}.dat: {e}")

X_eeg = np.array(X_eeg)
y_eeg = np.array(y_eeg)
print(f"[EEG] {len(X_eeg)} samples loaded.  Feature shape: {X_eeg.shape}")
unique, counts = np.unique(y_eeg, return_counts=True)
print(f"[EEG] Class distribution before undersampling: { dict(zip(unique, counts)) }")


# =========================
# MRI FEATURES
# Synthetic labels — no ground-truth emotion annotations exist for fMRI.
# =========================

def extract_mri_features(slice_2d):
    flat = slice_2d.flatten().astype(np.float64)
    return [
        np.mean(flat), np.std(flat), np.var(flat),
        np.median(flat),
        np.percentile(flat, 25), np.percentile(flat, 75),
        np.max(flat) - np.min(flat),
        np.max(flat), np.min(flat),
    ]


X_mri, y_mri = [], []

for subject in sorted(os.listdir(mri2_path)):
    func_path = os.path.join(mri2_path, subject, "func")
    if not os.path.exists(func_path):
        continue

    parts = subject.split("-")
    if len(parts) < 2 or not parts[1].isdigit():
        print(f"[MRI] Unexpected folder name '{subject}', skipping.")
        continue

    subject_num = int(parts[1])
    label       = "happy" if subject_num % 2 == 0 else "sad"

    for file in os.listdir(func_path):
        if "bold" not in file:
            continue
        if not (file.endswith(".nii") or file.endswith(".nii.gz")):
            continue
        try:
            img  = nib.load(os.path.join(func_path, file))
            data = np.asarray(img.dataobj)
            if data.ndim != 4:
                print(f"[MRI] Unexpected shape {data.shape} in {file}, skipping.")
                continue
            slice_2d = data[:, :, data.shape[2] // 2, data.shape[3] // 2]
            X_mri.append(extract_mri_features(slice_2d))
            y_mri.append(label)
        except Exception as e:
            print(f"[MRI] Skipping {file}: {e}")

X_mri = np.array(X_mri)
y_mri = np.array(y_mri)
print(f"[MRI] {len(X_mri)} samples loaded.")


# =========================
# TRAIN MODELS
# =========================

def train_and_evaluate(X, y, model, scaler=None, name="Model",
                       apply_smote=False, apply_sample_weights=False):
    """
    Split → optional scaling → optional SMOTE → optional sample weights → fit.

    apply_smote          : oversample minority class on training split only.
                           Test split is never touched.
    apply_sample_weights : compute inverse-frequency sample weights on the
                           post-SMOTE training set and pass to model.fit().
                           Use when the model has no native class_weight
                           parameter (CalibratedClassifierCV forwards
                           sample_weight to its base estimator in sklearn 1.0+).
                           Do NOT use alongside class_weight="balanced" as
                           that would double-apply the reweighting.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if scaler is not None:
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

    if apply_smote:
        unique_tr, counts_tr = np.unique(y_train, return_counts=True)
        print(f"  [{name}] Before undersampling: { dict(zip(unique_tr, counts_tr)) }")
        X_train, y_train = random_undersample(X_train, y_train, random_state=42)
        unique_tr, counts_tr = np.unique(y_train, return_counts=True)
        print(f"  [{name}] After  undersampling: { dict(zip(unique_tr, counts_tr)) }")

    if apply_sample_weights:
        # Compute on post-SMOTE labels — corrects any residual imbalance
        # that SMOTE's random synthesis leaves behind.
        sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
        model.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train, y_train)

    class_order = list(model.classes_)
    reorder     = [class_order.index("happy"), class_order.index("sad")]

    probs = model.predict_proba(X_test)[:, reorder]
    preds = model.predict(X_test)

    print(f"  [{name}] Accuracy: {accuracy_score(y_test, preds)*100:.2f}%")
    return model, scaler, X_test, y_test, probs, preds


# ---------- Speech — Random Forest ----------
# class_weight="balanced" handles mild skew — no sample_weight on top.
print("\n--- Training: Speech ---")
speech_model, _, X_s_test, y_s_test, speech_probs, speech_preds = train_and_evaluate(
    X_speech, y_speech,
    RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=60,
        class_weight="balanced"
    ),
    scaler=None,
    name="Speech",
    apply_smote=False,
    apply_sample_weights=False
)

# ---------- EEG — Calibrated Random Forest + sample weights ----------
#
# Why undersample instead of SMOTE + weights (v9 approach):
#   SMOTE generates synthetic happy samples to match the large sad count.
#   With DEAP's 4:1 sad:happy ratio this means ~75% of training data is
#   synthesised interpolations, not real EEG signal. The model ends up
#   fitting the geometry of the synthetic happy manifold rather than the
#   true happy EEG distribution.
#
#   Undersampling randomly removes real sad samples until both classes
#   are equal. The training set is smaller but every sample is real.
#   No synthetic data means no manifold distortion — the model learns
#   from genuine happy and genuine sad EEG signal only.
#
#   sample_weight not needed — after undersampling both classes are
#   exactly equal so all samples naturally carry the same weight.
print("\n--- Training: EEG ---")

eeg_base      = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)
eeg_calibrated = CalibratedClassifierCV(eeg_base, method="isotonic", cv=5)

eeg_model, scaler_e, X_e_test, y_e_test, eeg_probs, eeg_preds = train_and_evaluate(
    X_eeg, y_eeg,
    eeg_calibrated,
    scaler=StandardScaler(),
    name="EEG",
    apply_smote=True,            # undersamples sad to match happy count
    apply_sample_weights=False   # not needed — classes are equal after undersampling
)

# ---------- MRI — Calibrated SVC ----------
# SVC has class_weight="balanced" natively — no sample_weight needed.
print("\n--- Training: MRI ---")

mri_base       = SVC(kernel="rbf", class_weight="balanced")
mri_calibrated = CalibratedClassifierCV(mri_base, method="isotonic", cv=5)

mri_model, scaler_m, X_m_test, y_m_test, mri_probs, mri_preds = train_and_evaluate(
    X_mri, y_mri,
    mri_calibrated,
    scaler=StandardScaler(),
    name="MRI",
    apply_smote=True,            # undersamples majority class if imbalanced
    apply_sample_weights=False
)


# =========================
# SAVE MODELS
# =========================

joblib.dump(speech_model, os.path.join(save_dir, "speech_model.pkl"))
joblib.dump(eeg_model,    os.path.join(save_dir, "eeg_model.pkl"))
joblib.dump(mri_model,    os.path.join(save_dir, "mri_model.pkl"))
joblib.dump(scaler_e,     os.path.join(save_dir, "scaler_eeg.pkl"))
joblib.dump(scaler_m,     os.path.join(save_dir, "scaler_mri.pkl"))
print(f"\n[Saved] All models written to: {save_dir}")


# =========================
# PRIOR-INFORMED ASYMMETRIC FUSION — SPEECH-DOMINANT + DAMPENED PRIORS
#
# Architecture (same as v8):
#   Speech  → per-sample predictions on RAVDESS test set
#   EEG     → population-level class prior (DEAP happy/sad ratio)
#   MRI     → population-level class prior (fMRI happy/sad ratio)
#   Fusion evaluated against y_s_test — honest ground truth.
#
# New in v9 — Prior Dampening:
#   Raw EEG prior from DEAP after including valence 5 is likely ~[0.25, 0.75].
#   Even at a capped weight of 0.45, a 75% sad prior nudges every single
#   Speech prediction toward sad — causing the 100% precision / low recall
#   pattern seen in v7 and v8.
#
#   Dampening pulls the prior toward uniform [0.5, 0.5]:
#     dampened = uniform + PRIOR_DAMPING × (raw_prior − uniform)
#
#   At PRIOR_DAMPING=0.3:
#     [0.25, 0.75] → [0.425, 0.575]  — still leans sad but barely
#     [0.50, 0.50] → [0.500, 0.500]  — balanced prior unchanged
#
#   This means EEG and MRI contribute soft background knowledge rather
#   than a strong systematic bias. Speech predictions are preserved for
#   confident samples; the priors only nudge uncertain ones.
# =========================

# ── Step 1: F1 priors ───────────────────────────────────────────────
f1_speech = f1_score(y_s_test, speech_preds, average="macro", zero_division=0)
f1_eeg    = f1_score(y_e_test, eeg_preds,    average="macro", zero_division=0)
f1_mri    = f1_score(y_m_test, mri_preds,    average="macro", zero_division=0)

print(f"\n[Fusion] F1 priors — Speech: {f1_speech:.3f} | "
      f"EEG: {f1_eeg:.3f} | MRI: {f1_mri:.3f}")

# ── Step 2: Compute and dampen class priors ──────────────────────────
uniform = np.array([0.5, 0.5])

eeg_prior_raw    = np.array([(y_eeg == "happy").mean(), (y_eeg == "sad").mean()])
mri_prior_raw    = np.array([(y_mri == "happy").mean(), (y_mri == "sad").mean()])

eeg_prior = uniform + PRIOR_DAMPING * (eeg_prior_raw - uniform)
mri_prior = uniform + PRIOR_DAMPING * (mri_prior_raw - uniform)

print(f"[Fusion] EEG raw prior    — happy: {eeg_prior_raw[0]:.3f} | sad: {eeg_prior_raw[1]:.3f}")
print(f"[Fusion] EEG damped prior — happy: {eeg_prior[0]:.3f}     | sad: {eeg_prior[1]:.3f}")
print(f"[Fusion] MRI raw prior    — happy: {mri_prior_raw[0]:.3f} | sad: {mri_prior_raw[1]:.3f}")
print(f"[Fusion] MRI damped prior — happy: {mri_prior[0]:.3f}     | sad: {mri_prior[1]:.3f}")

# ── Step 3: Broadcast dampened priors across Speech test samples ─────
n = len(speech_probs)
eeg_prior_tiled = np.tile(eeg_prior, (n, 1))
mri_prior_tiled = np.tile(mri_prior, (n, 1))

# ── Step 4: F1-weighted gated confidence ────────────────────────────

def gated_confidence(probs, f1_prior, floor=CONFIDENCE_FLOOR):
    """
    conf = (max_prob − 0.5) × f1_prior
    Zeroed out if below floor — excludes hesitant or untrustworthy predictions.
    """
    conf = (np.max(probs, axis=1) - 0.5) * f1_prior
    conf[conf < floor] = 0.0
    return conf


def normalize_weights_speech_dominant(w_s, w_e, w_m, min_speech=SPEECH_MIN_WEIGHT):
    """
    Row-wise normalization with a hard floor on Speech's weight.
    1. Normalize freely.
    2. Clamp Speech to min_speech wherever it falls below.
       Redistribute remainder between EEG and MRI proportionally.
    3. If Speech confidence is zero, Speech gets full weight as fallback.
    """
    stack    = np.stack([w_s, w_e, w_m], axis=1).copy()
    row_sums = stack.sum(axis=1, keepdims=True)

    all_zero = (row_sums.flatten() == 0)
    if all_zero.any():
        stack[all_zero]    = 0.0
        stack[all_zero, 0] = 1.0
        row_sums[all_zero] = 1.0

    weights = stack / row_sums

    low_speech = weights[:, 0] < min_speech
    if low_speech.any():
        prior_sum  = weights[low_speech, 1] + weights[low_speech, 2]
        safe_sum   = np.where(prior_sum == 0, 1.0, prior_sum)
        remaining  = 1.0 - min_speech
        weights[low_speech, 0] = min_speech
        weights[low_speech, 1] = remaining * (weights[low_speech, 1] / safe_sum)
        weights[low_speech, 2] = remaining * (weights[low_speech, 2] / safe_sum)

    return weights


conf_speech = gated_confidence(speech_probs, f1_speech)

# EEG/MRI: single constant confidence derived from their dampened prior
# max(dampened_prior) − 0.5 is much smaller now due to dampening
conf_eeg = np.full(n, (np.max(eeg_prior) - 0.5) * f1_eeg)
conf_mri = np.full(n, (np.max(mri_prior) - 0.5) * f1_mri)

if conf_eeg[0] < CONFIDENCE_FLOOR:
    conf_eeg[:] = 0.0
if conf_mri[0] < CONFIDENCE_FLOOR:
    conf_mri[:] = 0.0

weights = normalize_weights_speech_dominant(conf_speech, conf_eeg, conf_mri)

# ── Step 5: Weighted combination ────────────────────────────────────
combined = (
    weights[:, 0:1] * speech_probs      +
    weights[:, 1:2] * eeg_prior_tiled   +
    weights[:, 2:3] * mri_prior_tiled
)   # (n, 2)

fusion_preds = [CLASSES[np.argmax(row)] for row in combined]
fusion_true  = y_s_test

print("\n[Fusion] Average dynamic weights across Speech test set:")
print(f"  Speech (per-sample) : {weights[:, 0].mean():.3f}  (F1={f1_speech:.3f})")
print(f"  EEG    (prior)      : {weights[:, 1].mean():.3f}  (F1={f1_eeg:.3f}, "
      f"damping={PRIOR_DAMPING})")
print(f"  MRI    (prior)      : {weights[:, 2].mean():.3f}  (F1={f1_mri:.3f}, "
      f"damping={PRIOR_DAMPING})")
print(f"[Fusion] Speech samples gated out: {(conf_speech == 0).sum()} / {n}")


# =========================
# METRICS
# =========================

def compute_metrics(y_true, y_pred, name):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label="happy", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm   = confusion_matrix(y_true, y_pred, labels=CLASSES)
    print(f"  {name:10s} | Acc: {acc*100:6.2f}% | Prec: {prec:.2f} | F1: {f1:.2f}")
    return {"name": name, "accuracy": acc, "precision": prec, "f1": f1, "cm": cm}


print("\n===== FINAL RESULTS =====")
results = [
    compute_metrics(y_s_test,    speech_preds,  "Speech"),
    compute_metrics(y_e_test,    eeg_preds,     "EEG"),
    compute_metrics(y_m_test,    mri_preds,     "MRI"),
    compute_metrics(fusion_true, fusion_preds,  "Fusion"),
]


# =========================
# PLOTS
# =========================

names = [r["name"]      for r in results]
accs  = [r["accuracy"]  for r in results]
precs = [r["precision"] for r in results]
f1s   = [r["f1"]        for r in results]
cms   = [r["cm"]        for r in results]

x     = np.arange(len(names))
width = 0.25

fig = plt.figure(figsize=(18, 16))
fig.suptitle("Emotion Detection — Model Comparison (v11)", fontsize=16, fontweight="bold")
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.4)

# ── Accuracy bar ─────────────────────────────────────────────────
ax_acc = fig.add_subplot(gs[0, 0])
bars = ax_acc.bar(names, [a * 100 for a in accs],
                  color="#4C72B0", edgecolor="white", width=0.5)
ax_acc.set_title("Accuracy (%)", fontweight="bold")
ax_acc.set_ylim(0, 115)
ax_acc.set_ylabel("Accuracy (%)")
for bar, v in zip(bars, accs):
    ax_acc.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{v*100:.1f}%", ha="center", va="bottom", fontsize=9)

# ── Grouped Acc / Prec / F1 ──────────────────────────────────────
ax_grouped = fig.add_subplot(gs[0, 1:3])
b1 = ax_grouped.bar(x - width, accs,  width, label="Accuracy",  color="#4C72B0")
b2 = ax_grouped.bar(x,         precs, width, label="Precision", color="#DD8452")
b3 = ax_grouped.bar(x + width, f1s,   width, label="F1 Score",  color="#55A868")
ax_grouped.set_title("Accuracy / Precision / F1 — Grouped", fontweight="bold")
ax_grouped.set_xticks(x)
ax_grouped.set_xticklabels(names)
ax_grouped.set_ylim(0, 1.2)
ax_grouped.set_ylabel("Score")
ax_grouped.legend()
for bars_group in [b1, b2, b3]:
    for bar in bars_group:
        h = bar.get_height()
        ax_grouped.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                        f"{h:.2f}", ha="center", va="bottom", fontsize=7)

# ── F1 line ───────────────────────────────────────────────────────
ax_f1 = fig.add_subplot(gs[0, 3])
ax_f1.plot(names, f1s, marker="o", color="#55A868", linewidth=2, markersize=8)
ax_f1.set_title("F1 Score", fontweight="bold")
ax_f1.set_ylim(0, 1.1)
ax_f1.set_ylabel("F1")
for i, v in enumerate(f1s):
    ax_f1.annotate(f"{v:.2f}", (names[i], v), textcoords="offset points",
                   xytext=(0, 8), ha="center", fontsize=9)

# ── Confusion matrices ────────────────────────────────────────────
for r, ax_pos in zip(results, [gs[1, 0], gs[1, 1], gs[1, 2], gs[1, 3]]):
    ax_cm = fig.add_subplot(ax_pos)
    disp  = ConfusionMatrixDisplay(confusion_matrix=r["cm"], display_labels=CLASSES)
    disp.plot(ax=ax_cm, colorbar=False, cmap="Blues")
    ax_cm.set_title(f"{r['name']} — Confusion Matrix", fontweight="bold", fontsize=10)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("True")

# ── Fusion weight distribution ────────────────────────────────────
ax_w = fig.add_subplot(gs[2, :])

ax_w.boxplot(
    [weights[:, 0]],
    positions=[0],
    widths=0.4,
    patch_artist=True,
    boxprops=dict(facecolor="#4C72B0", alpha=0.7),
    medianprops=dict(color="white"),
    labels=[""]
)
ax_w.bar(1, weights[:, 1].mean(), width=0.4, color="#DD8452", alpha=0.7)
ax_w.bar(2, weights[:, 2].mean(), width=0.4, color="#55A868", alpha=0.7)

ax_w.set_xticks([0, 1, 2])
ax_w.set_xticklabels([
    f"Speech\n(per-sample, F1={f1_speech:.2f})",
    f"EEG\n(dampened prior={PRIOR_DAMPING}, F1={f1_eeg:.2f})",
    f"MRI\n(dampened prior={PRIOR_DAMPING}, F1={f1_mri:.2f})"
])
ax_w.set_title(
    f"Fusion Weight Distribution — Speech-Dominant Prior-Informed Fusion  "
    f"(prior damping={PRIOR_DAMPING}, Speech floor={SPEECH_MIN_WEIGHT:.0%})",
    fontweight="bold"
)
ax_w.set_ylabel("Weight")
ax_w.set_ylim(0, 1)
ax_w.axhline(y=SPEECH_MIN_WEIGHT, color="#4C72B0", linestyle="--", linewidth=1.5,
             label=f"Speech minimum weight ({SPEECH_MIN_WEIGHT:.0%})")
ax_w.axhline(y=1/3, color="gray", linestyle="--", linewidth=1,
             label="Equal weight (0.33)")
ax_w.legend(loc="upper right")

plot_path = os.path.join(save_dir, "results_plot_v11.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n[Saved] Plot saved to: {plot_path}")
