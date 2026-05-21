from flask import Flask, request, jsonify, render_template_string
import numpy as np
from PIL import Image
import io

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_LABELS = {
    "akiec": "Actinic Keratoses",
    "bcc":   "Basal Cell Carcinoma",
    "bkl":   "Benign Keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic Nevi",
    "vasc":  "Vascular Lesions",
}

CLASS_RISK = {
    "akiec": "Moderate",
    "bcc":   "High",
    "bkl":   "Low",
    "df":    "Low",
    "mel":   "High",
    "nv":    "Low",
    "vasc":  "Low",
}

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Skin Cancer Detection System</title>
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Playfair+Display:wght@700&display=swap" rel="stylesheet"/>
  <style>
    :root {
      --blue-900: #0a1628;
      --blue-800: #0f2044;
      --blue-700: #1a3a6b;
      --blue-600: #1e4d8c;
      --blue-500: #2563b0;
      --blue-400: #3b82e0;
      --blue-300: #60a5fa;
      --blue-100: #dbeafe;
      --blue-50:  #eff6ff;
      --white:    #ffffff;
      --gray-100: #f1f5f9;
      --gray-200: #e2e8f0;
      --gray-500: #64748b;
      --gray-700: #334155;
      --success:  #10b981;
      --warning:  #f59e0b;
      --danger:   #ef4444;
    }

    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: 'DM Sans', sans-serif;
      background-color: var(--blue-900);
      color: var(--white);
      min-height: 100vh;
      overflow-x: hidden;
    }

    /* ── Animated geometric background ── */
    .bg-pattern {
      position: fixed;
      inset: 0;
      z-index: 0;
      overflow: hidden;
      pointer-events: none;
    }

    .hex {
      position: absolute;
      border: 1px solid rgba(96, 165, 250, 0.12);
      border-radius: 4px;
      animation: floatHex 18s ease-in-out infinite;
    }
    .hex:nth-child(1)  { width: 80px;  height: 80px;  top: 8%;  left: 5%;   animation-delay: 0s;    animation-duration: 20s; transform: rotate(15deg); }
    .hex:nth-child(2)  { width: 120px; height: 120px; top: 20%; left: 80%;  animation-delay: -5s;   animation-duration: 25s; transform: rotate(45deg); }
    .hex:nth-child(3)  { width: 60px;  height: 60px;  top: 60%; left: 10%;  animation-delay: -10s;  animation-duration: 22s; transform: rotate(30deg); }
    .hex:nth-child(4)  { width: 100px; height: 100px; top: 75%; left: 70%;  animation-delay: -3s;   animation-duration: 28s; transform: rotate(60deg); }
    .hex:nth-child(5)  { width: 140px; height: 140px; top: 40%; left: 90%;  animation-delay: -8s;   animation-duration: 30s; transform: rotate(20deg); }
    .hex:nth-child(6)  { width: 50px;  height: 50px;  top: 85%; left: 30%;  animation-delay: -15s;  animation-duration: 18s; transform: rotate(10deg); }
    .hex:nth-child(7)  { width: 90px;  height: 90px;  top: 5%;  left: 50%;  animation-delay: -7s;   animation-duration: 24s; transform: rotate(55deg); }
    .hex:nth-child(8)  { width: 70px;  height: 70px;  top: 50%; left: 55%;  animation-delay: -12s;  animation-duration: 21s; transform: rotate(35deg); }

    .glow-orb {
      position: absolute;
      border-radius: 50%;
      filter: blur(80px);
      opacity: 0.15;
      animation: pulseOrb 10s ease-in-out infinite;
    }
    .orb-1 { width: 400px; height: 400px; background: var(--blue-400); top: -100px; left: -100px; animation-delay: 0s; }
    .orb-2 { width: 300px; height: 300px; background: var(--blue-500); bottom: -50px; right: -50px; animation-delay: -4s; }
    .orb-3 { width: 200px; height: 200px; background: var(--blue-300); top: 40%;    left: 50%;   animation-delay: -7s; }

    .grid-lines {
      position: absolute;
      inset: 0;
      background-image:
        linear-gradient(rgba(59, 130, 224, 0.06) 1px, transparent 1px),
        linear-gradient(90deg, rgba(59, 130, 224, 0.06) 1px, transparent 1px);
      background-size: 60px 60px;
    }

    @keyframes floatHex {
      0%, 100% { transform: translateY(0px) rotate(var(--r, 15deg)); }
      50%       { transform: translateY(-25px) rotate(calc(var(--r, 15deg) + 10deg)); }
    }
    @keyframes pulseOrb {
      0%, 100% { opacity: 0.12; transform: scale(1); }
      50%       { opacity: 0.22; transform: scale(1.1); }
    }

    /* ── Layout ── */
    .page-wrapper {
      position: relative;
      z-index: 1;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }

    /* ── Header ── CHANGE 1: single row with system title ── */
    header {
      padding: 20px 40px;
      display: flex;
      align-items: center;
      justify-content: center;
      border-bottom: 1px solid rgba(59, 130, 224, 0.15);
      backdrop-filter: blur(10px);
      flex-wrap: nowrap;
      gap: 16px;
    }

    .logo {
      display: flex;
      align-items: center;
      gap: 12px;
      white-space: nowrap;
    }

    .logo-icon {
      width: 42px;
      height: 42px;
      min-width: 42px;
      background: linear-gradient(135deg, var(--blue-400), var(--blue-600));
      border-radius: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 20px;
      box-shadow: 0 4px 15px rgba(59, 130, 224, 0.4);
    }

    .logo-text {
      font-family: 'Playfair Display', serif;
      font-size: 22px;
      letter-spacing: 0.5px;
      white-space: nowrap;
    }

    .header-badge {
      font-size: 12px;
      font-weight: 500;
      color: var(--blue-300);
      background: rgba(59, 130, 224, 0.12);
      border: 1px solid rgba(59, 130, 224, 0.25);
      padding: 6px 14px;
      border-radius: 20px;
      letter-spacing: 0.3px;
      white-space: nowrap;
    }

    /* ── Main content ── */
    main {
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 40px 20px;
      gap: 40px;
      flex-wrap: wrap;
    }

    /* ── Upload card ── */
    .card {
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(59, 130, 224, 0.2);
      border-radius: 24px;
      padding: 40px;
      backdrop-filter: blur(20px);
      box-shadow: 0 25px 60px rgba(0, 0, 0, 0.3);
      width: 100%;
      max-width: 480px;
    }

    .card-title {
      font-family: 'Playfair Display', serif;
      font-size: 28px;
      margin-bottom: 8px;
      line-height: 1.2;
    }

    .card-subtitle {
      font-size: 14px;
      color: var(--blue-300);
      margin-bottom: 32px;
      font-weight: 300;
    }

    /* ── CHANGE 2: Drop zone with image preview inside ── */
    .drop-zone {
      border: 2px dashed rgba(59, 130, 224, 0.35);
      border-radius: 16px;
      text-align: center;
      cursor: pointer;
      transition: all 0.3s ease;
      background: rgba(59, 130, 224, 0.04);
      position: relative;
      overflow: hidden;
      min-height: 200px;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .drop-zone:hover, .drop-zone.dragover {
      border-color: var(--blue-400);
      background: rgba(59, 130, 224, 0.1);
    }

    /* Placeholder content shown before image selected */
    .drop-placeholder {
      padding: 32px 24px;
      pointer-events: none;
      transition: opacity 0.2s;
    }

    .drop-icon {
      font-size: 48px;
      margin-bottom: 16px;
      display: block;
      filter: drop-shadow(0 4px 8px rgba(59, 130, 224, 0.4));
    }

    .drop-title {
      font-size: 16px;
      font-weight: 600;
      margin-bottom: 6px;
      color: var(--white);
    }

    .drop-hint {
      font-size: 13px;
      color: var(--gray-500);
    }

    .drop-hint span {
      color: var(--blue-300);
      text-decoration: underline;
      cursor: pointer;
    }

    #fileInput { display: none; }

    /* Preview image — renders INSIDE the drop zone */
    .drop-preview {
      position: absolute;
      inset: 0;
      display: none;
    }

    .drop-preview img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
      border-radius: 14px;
    }

    .drop-preview .preview-remove {
      position: absolute;
      top: 10px;
      right: 10px;
      background: rgba(0, 0, 0, 0.65);
      border: none;
      color: white;
      border-radius: 50%;
      width: 30px;
      height: 30px;
      cursor: pointer;
      font-size: 14px;
      display: flex;
      align-items: center;
      justify-content: center;
      z-index: 2;
      transition: background 0.2s;
    }

    .drop-preview .preview-remove:hover {
      background: rgba(239, 68, 68, 0.8);
    }

    /* When image is loaded: hide placeholder, show preview, lock zone height */
    .drop-zone.has-image {
      border-color: var(--blue-400);
      border-style: solid;
      cursor: default;
      min-height: 220px;
    }

    .drop-zone.has-image .drop-placeholder {
      display: none;
    }

    .drop-zone.has-image .drop-preview {
      display: block;
    }

    /* Predict button */
    .btn-predict {
      width: 100%;
      margin-top: 24px;
      padding: 16px;
      font-family: 'DM Sans', sans-serif;
      font-size: 16px;
      font-weight: 600;
      color: var(--white);
      background: linear-gradient(135deg, var(--blue-500), var(--blue-700));
      border: none;
      border-radius: 14px;
      cursor: pointer;
      transition: all 0.3s ease;
      box-shadow: 0 8px 25px rgba(37, 99, 176, 0.45);
      letter-spacing: 0.4px;
      position: relative;
      overflow: hidden;
    }

    .btn-predict::before {
      content: '';
      position: absolute;
      inset: 0;
      background: linear-gradient(135deg, var(--blue-400), var(--blue-500));
      opacity: 0;
      transition: opacity 0.3s;
    }

    .btn-predict:hover::before { opacity: 1; }
    .btn-predict:active { transform: scale(0.98); }
    .btn-predict:disabled { opacity: 0.5; cursor: not-allowed; }

    .btn-text { position: relative; z-index: 1; display: flex; align-items: center; justify-content: center; gap: 10px; }

    .spinner {
      width: 18px;
      height: 18px;
      border: 2px solid rgba(255,255,255,0.3);
      border-top-color: white;
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
      display: none;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* ── Result card ── */
    .result-card {
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(59, 130, 224, 0.2);
      border-radius: 24px;
      padding: 40px;
      backdrop-filter: blur(20px);
      box-shadow: 0 25px 60px rgba(0, 0, 0, 0.3);
      width: 100%;
      max-width: 380px;
      display: none;
      animation: slideIn 0.5s ease;
    }

    @keyframes slideIn {
      from { opacity: 0; transform: translateY(20px); }
      to   { opacity: 1; transform: translateY(0); }
    }

    .result-header {
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 1.5px;
      text-transform: uppercase;
      color: var(--blue-300);
      margin-bottom: 24px;
    }

    .result-class-code {
      font-family: 'Playfair Display', serif;
      font-size: 42px;
      letter-spacing: 2px;
      color: var(--white);
      margin-bottom: 4px;
    }

    .result-class-name {
      font-size: 16px;
      color: var(--blue-300);
      font-weight: 400;
      margin-bottom: 28px;
    }

    .divider {
      height: 1px;
      background: rgba(59, 130, 224, 0.15);
      margin: 24px 0;
    }

    .result-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 16px;
    }

    .result-label {
      font-size: 13px;
      color: var(--gray-500);
      font-weight: 400;
    }

    .result-value {
      font-size: 13px;
      font-weight: 600;
      color: var(--white);
    }

    .risk-badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 12px;
      border-radius: 20px;
      font-size: 12px;
      font-weight: 600;
    }

    .risk-badge.low     { background: rgba(16, 185, 129, 0.15); color: var(--success); border: 1px solid rgba(16,185,129,0.3); }
    .risk-badge.medium  { background: rgba(245, 158, 11, 0.15); color: var(--warning); border: 1px solid rgba(245,158,11,0.3); }
    .risk-badge.high    { background: rgba(239, 68, 68, 0.15);  color: var(--danger);  border: 1px solid rgba(239,68,68,0.3); }

    .conf-bar-wrap { margin-top: 24px; }

    .conf-bar-label {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--gray-500);
      margin-bottom: 8px;
    }

    .conf-bar-track {
      height: 8px;
      background: rgba(59, 130, 224, 0.12);
      border-radius: 4px;
      overflow: hidden;
    }

    .conf-bar-fill {
      height: 100%;
      border-radius: 4px;
      background: linear-gradient(90deg, var(--blue-600), var(--blue-300));
      transition: width 1s ease;
      width: 0%;
    }

    /* ── Info strip ── */
    .info-strip {
      border-top: 1px solid rgba(59, 130, 224, 0.1);
      padding: 20px 40px;
      display: flex;
      justify-content: center;
      gap: 40px;
      flex-wrap: wrap;
    }

    .info-item {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 13px;
      color: var(--gray-500);
    }

    .info-item .dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--blue-400);
    }

    /* Error state */
    .error-msg {
      margin-top: 16px;
      padding: 12px 16px;
      background: rgba(239, 68, 68, 0.1);
      border: 1px solid rgba(239, 68, 68, 0.25);
      border-radius: 10px;
      font-size: 13px;
      color: #fca5a5;
      display: none;
    }

    @media (max-width: 600px) {
      header { padding: 14px 16px; }
      .logo-text { font-size: 16px; }
      .card, .result-card { padding: 28px 20px; }
      main { padding: 24px 16px; }
      .info-strip { gap: 20px; padding: 16px 20px; }
    }
  </style>
</head>
<body>

<!-- Background -->
<div class="bg-pattern">
  <div class="grid-lines"></div>
  <div class="glow-orb orb-1"></div>
  <div class="glow-orb orb-2"></div>
  <div class="glow-orb orb-3"></div>
  <div class="hex"></div><div class="hex"></div><div class="hex"></div>
  <div class="hex"></div><div class="hex"></div><div class="hex"></div>
  <div class="hex"></div><div class="hex"></div>
</div>

<div class="page-wrapper">

  <!-- CHANGE 1: Header — "Skin Cancer Detection System" in one row -->
  <header>
    <div class="logo">
      <div class="logo-icon">🔬</div>
      <div class="logo-text">Skin Cancer Detection System</div>
    </div>
  </header>

  <!-- Main -->
  <main>
    <!-- Upload Card -->
    <div class="card">

      <!-- CHANGE 2: Image preview appears inside the drop zone -->
      <div class="drop-zone" id="dropZone" onclick="handleZoneClick()">

        <!-- Placeholder shown before any image is selected -->
        <div class="drop-placeholder">
          <span class="drop-icon">🖼️</span>
          <div class="drop-title">Drop your image here</div>
          <div class="drop-hint">or <span>browse files</span> &nbsp;·&nbsp; JPG, PNG, WEBP</div>
        </div>

        <!-- Preview rendered inside the zone after selection -->
        <div class="drop-preview" id="dropPreview">
          <img id="previewImg" src="" alt="Selected image preview"/>
          <button class="preview-remove" onclick="removeImage(event)" title="Remove image">✕</button>
        </div>

        <input type="file" id="fileInput" accept="image/*" onchange="handleFile(event)"/>
      </div>

      <div class="error-msg" id="errorMsg"></div>

      <button class="btn-predict" id="predictBtn" onclick="sendImage()" disabled>
        <div class="btn-text">
          <div class="spinner" id="spinner"></div>
          <span id="btnLabel">Upload an image to begin</span>
        </div>
      </button>
    </div>

    <!-- Result Card — CHANGE 3: disclaimer note removed -->
    <div class="result-card" id="resultCard">
      <div class="result-header">⚕ Analysis Result</div>
      <div class="result-class-code" id="resCode">—</div>
      <div class="result-class-name" id="resName">—</div>

      <div class="conf-bar-wrap">
        <div class="conf-bar-label">
          <span>Confidence</span>
          <span id="confPct">—</span>
        </div>
        <div class="conf-bar-track">
          <div class="conf-bar-fill" id="confFill"></div>
        </div>
      </div>

      <div class="divider"></div>

      <div class="result-row">
        <span class="result-label">Risk Level</span>
        <span class="risk-badge" id="riskBadge">—</span>
      </div>
      <div class="result-row">
        <span class="result-label">Model</span>
        <span class="result-value">MobileNetV2</span>
      </div>
      <div class="result-row">
        <span class="result-label">Input Size</span>
        <span class="result-value">224 × 224 px</span>
      </div>
    </div>
  </main>

  <!-- Info strip -->
  <div class="info-strip">
    <div class="info-item"><div class="dot"></div>7 Lesion Classes</div>
    <div class="info-item"><div class="dot"></div>HAM10000 Dataset</div>
    <div class="info-item"><div class="dot"></div>MobileNetV2 Backbone</div>
    <div class="info-item"><div class="dot"></div>CPU Inference</div>
  </div>
</div>

<script>
  const CLASS_LABELS = {
    akiec: "Actinic Keratoses",
    bcc:   "Basal Cell Carcinoma",
    bkl:   "Benign Keratosis",
    df:    "Dermatofibroma",
    mel:   "Melanoma",
    nv:    "Melanocytic Nevi",
    vasc:  "Vascular Lesions",
  };

  const CLASS_RISK = {
    akiec: "Moderate",
    bcc:   "High",
    bkl:   "Low",
    df:    "Low",
    mel:   "High",
    nv:    "Low",
    vasc:  "Low",
  };

  const dropZone   = document.getElementById('dropZone');
  const fileInput  = document.getElementById('fileInput');
  const predictBtn = document.getElementById('predictBtn');
  const btnLabel   = document.getElementById('btnLabel');
  const spinner    = document.getElementById('spinner');
  const dropPreview= document.getElementById('dropPreview');
  const previewImg = document.getElementById('previewImg');
  const resultCard = document.getElementById('resultCard');
  const errorMsg   = document.getElementById('errorMsg');

  // Only trigger file picker when zone is clicked and no image loaded
  function handleZoneClick() {
    if (!dropZone.classList.contains('has-image')) {
      fileInput.click();
    }
  }

  // Drag & drop
  dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    const f = e.dataTransfer.files[0];
    if (f) processFile(f);
  });

  function handleFile(e) {
    const f = e.target.files[0];
    if (f) processFile(f);
  }

  function processFile(f) {
    hideError();
    const reader = new FileReader();
    reader.onload = ev => {
      previewImg.src = ev.target.result;
      // Show preview inside the drop zone
      dropZone.classList.add('has-image');
    };
    reader.readAsDataURL(f);
    predictBtn.disabled = false;
    btnLabel.textContent = 'Analyse Image';
  }

  function removeImage(e) {
    e.stopPropagation(); // prevent triggering zone click
    fileInput.value = '';
    previewImg.src = '';
    dropZone.classList.remove('has-image');
    predictBtn.disabled = true;
    btnLabel.textContent = 'Upload an image to begin';
    resultCard.style.display = 'none';
    hideError();
  }

  function showError(msg) {
    errorMsg.textContent = msg;
    errorMsg.style.display = 'block';
  }

  function hideError() {
    errorMsg.style.display = 'none';
  }

  async function sendImage() {
    const file = fileInput.files[0];
    if (!file) { showError('Please upload an image first.'); return; }

    spinner.style.display = 'block';
    btnLabel.textContent  = 'Analysing…';
    predictBtn.disabled   = true;
    hideError();
    resultCard.style.display = 'none';

    try {
      const formData = new FormData();
      formData.append('image', file);

      const res  = await fetch('/predict', { method: 'POST', body: formData });
      const data = await res.json();

      if (data.error) { showError(data.error); return; }

      const code       = data.class;
      const name       = CLASS_LABELS[code] || code;
      const risk       = CLASS_RISK[code]   || '—';
      const confidence = data.confidence != null ? Math.round(data.confidence * 100) : null;

      document.getElementById('resCode').textContent = code.toUpperCase();
      document.getElementById('resName').textContent = name;

      if (confidence != null) {
        document.getElementById('confPct').textContent = confidence + '%';
        setTimeout(() => document.getElementById('confFill').style.width = confidence + '%', 100);
      } else {
        document.getElementById('confPct').textContent  = 'N/A';
        document.getElementById('confFill').style.width = '0%';
      }

      const riskBadge = document.getElementById('riskBadge');
      riskBadge.textContent = risk;
      riskBadge.className   = 'risk-badge ' + (risk === 'High' ? 'high' : risk === 'Moderate' ? 'medium' : 'low');

      resultCard.style.display = 'block';

    } catch (err) {
      showError('Network error – is the Flask server running?');
    } finally {
      spinner.style.display = 'none';
      btnLabel.textContent  = 'Analyse Image';
      predictBtn.disabled   = false;
    }
  }
</script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["image"]

    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        img = img.resize((224, 224))
        x = np.array(img, dtype=np.float32)
        x = np.expand_dims(x, axis=0)

        # ── Uncomment when model is loaded ──────────────────────────────
        # from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        # x = preprocess_input(x)
        # preds      = model.predict(x)
        # class_idx  = int(np.argmax(preds))
        # confidence = float(np.max(preds))
        # return jsonify({"class": CLASS_NAMES[class_idx], "confidence": confidence})
        # ────────────────────────────────────────────────────────────────

        # DEMO fallback (remove once real model is wired in)
        import random
        class_idx  = random.randint(0, len(CLASS_NAMES) - 1)
        confidence = round(random.uniform(0.60, 0.97), 4)
        return jsonify({
            "class":      CLASS_NAMES[class_idx],
            "confidence": confidence,
            "note":       "DEMO mode – real model not loaded"
        })

    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    print("\n  Skin Cancer Detection System")
    print("  ==============================")
    print("  Server running at:  http://127.0.0.1:5000")
    print("  NOTE: Model is in DEMO mode.")
    print("        To enable real predictions:")
    print("        1. Place your model weights at:  mobilenetv2_skin_cancer.pth")
    print("        2. Uncomment the model loading block at the top of app.py")
    print("        3. Uncomment the predict() model code in the /predict route\n")
    app.run(debug=True)
