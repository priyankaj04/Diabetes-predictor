import { useState, useEffect } from "react";
import "./App.css";

// ── Config ────────────────────────────────────────────────────────────────
const FEATURES = [
  { key: "Pregnancies",             label: "Pregnancies",    min: 0,    max: 20,   step: 1,    default: 1,    unit: "",      desc: "Times pregnant" },
  { key: "Glucose",                 label: "Glucose",        min: 44,   max: 300,  step: 1,    default: 120,  unit: "mg/dL", desc: "Plasma glucose, 2hr OGTT" },
  { key: "BloodPressure",           label: "Blood Pressure", min: 20,   max: 200,  step: 1,    default: 72,   unit: "mm Hg", desc: "Diastolic" },
  { key: "SkinThickness",           label: "Skin Thickness", min: 0,    max: 100,  step: 1,    default: 29,   unit: "mm",    desc: "Triceps skinfold" },
  { key: "Insulin",                 label: "Insulin",        min: 0,    max: 900,  step: 1,    default: 100,  unit: "μU/ml", desc: "2hr serum insulin" },
  { key: "BMI",                     label: "BMI",            min: 10,   max: 70,   step: 0.1,  default: 28.0, unit: "kg/m²", desc: "Body mass index" },
  { key: "DiabetesPedigreeFunction",label: "Pedigree Score", min: 0.05, max: 2.5,  step: 0.01, default: 0.47, unit: "",      desc: "Genetic risk score" },
  { key: "Age",                     label: "Age",            min: 21,   max: 100,  step: 1,    default: 33,   unit: "yrs",   desc: "Patient age" },
];

const API_URL = "http://localhost:8000";

const RISK = {
  "Low":       { color: "#22c55e", bg: "rgba(34,197,94,0.06)",   label: "Low Risk" },
  "Moderate":  { color: "#f59e0b", bg: "rgba(245,158,11,0.06)",  label: "Moderate Risk" },
  "High":      { color: "#f97316", bg: "rgba(249,115,22,0.06)",  label: "High Risk" },
  "Very High": { color: "#ef4444", bg: "rgba(239,68,68,0.06)",   label: "Very High Risk" },
};

// ── SVG Probability Gauge ─────────────────────────────────────────────────
function Gauge({ probability, color }) {
  const r = 44, cx = 56, cy = 56;
  const circ = 2 * Math.PI * r;
  const arc  = circ * 0.75;
  const fill = arc * Math.min(probability, 1);

  return (
    <svg width="112" height="112" viewBox="0 0 112 112" style={{ transform: "rotate(135deg)" }}>
      <circle cx={cx} cy={cy} r={r} fill="none"
        stroke="#1c1c1f" strokeWidth="7" strokeLinecap="round"
        strokeDasharray={`${arc} ${circ - arc}`}
      />
      <circle cx={cx} cy={cy} r={r} fill="none"
        stroke={color} strokeWidth="7" strokeLinecap="round"
        strokeDasharray={`${fill} ${circ - fill}`}
        style={{ transition: "stroke-dasharray 0.8s ease" }}
      />
    </svg>
  );
}

// ── App ───────────────────────────────────────────────────────────────────
export default function App() {
  const [values,    setValues]    = useState(Object.fromEntries(FEATURES.map(f => [f.key, f.default])));
  const [result,    setResult]    = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [loading,   setLoading]   = useState(false);
  const [error,     setError]     = useState(null);
  const [tab,       setTab]       = useState("predict");
  const [apiStatus, setApiStatus] = useState("checking");

  useEffect(() => {
    fetch(`${API_URL}/`)
      .then(r => r.json()).then(() => setApiStatus("ok"))
      .catch(() => setApiStatus("error"));
    fetch(`${API_URL}/model/info`)
      .then(r => r.json()).then(setModelInfo)
      .catch(() => {});
  }, []);

  const predict = async () => {
    setLoading(true); setError(null);
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(values),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setResult(await res.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const loadPreset = (type) => {
    setResult(null);
    setValues(type === "healthy"
      ? { Pregnancies: 1, Glucose: 89,  BloodPressure: 66, SkinThickness: 23, Insulin: 94, BMI: 23.1, DiabetesPedigreeFunction: 0.167, Age: 25 }
      : { Pregnancies: 8, Glucose: 183, BloodPressure: 64, SkinThickness: 29, Insulin: 0,  BMI: 36.6, DiabetesPedigreeFunction: 0.781, Age: 57 }
    );
  };

  const risk = result ? (RISK[result.risk_level] ?? RISK["Low"]) : null;

  const fmtVal = (f) => {
    const v = values[f.key];
    return (Number.isInteger(v) || f.step >= 1) ? v : v.toFixed(1);
  };

  return (
    <div className="app">
      <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />

      {/* ── Header ── */}
      <header className="header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-icon">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
              </svg>
            </div>
            <div>
              <div className="brand-title">Diabetes Predictor</div>
              <div className="brand-sub">Logistic Regression · NumPy from scratch</div>
            </div>
          </div>
          <div className="api-badge">
            <span className={`api-dot ${apiStatus}`} />
            <span className="api-text">
              {apiStatus === "ok" ? "API connected" : apiStatus === "checking" ? "Connecting…" : "API offline"}
            </span>
          </div>
        </div>
      </header>

      {/* ── Tabs ── */}
      <nav className="tabs">
        <div className="tabs-inner">
          {[
            { id: "predict", label: "Predict" },
            { id: "metrics", label: "Model Metrics" },
            { id: "learn",   label: "How It Works" },
          ].map(t => (
            <button key={t.id} className={`tab ${tab === t.id ? "active" : ""}`} onClick={() => setTab(t.id)}>
              {t.label}
            </button>
          ))}
        </div>
      </nav>

      {/* ── Main ── */}
      <main className="main">

        {/* ═══ PREDICT ═══ */}
        {tab === "predict" && (
          <div className="predict-grid">

            {/* Left — inputs */}
            <div className="card">
              <div className="panel-header">
                <span className="section-label">Patient Parameters</span>
                <div className="presets">
                  <button className="preset-btn" onClick={() => loadPreset("healthy")}>Healthy</button>
                  <button className="preset-btn" onClick={() => loadPreset("diabetic")}>Diabetic</button>
                </div>
              </div>

              <div className="sliders">
                {FEATURES.map(f => {
                  const pct = ((values[f.key] - f.min) / (f.max - f.min)) * 100;
                  return (
                    <div key={f.key} className="slider-row">
                      <div className="slider-meta">
                        <span className="slider-label">{f.label}</span>
                        <span className="slider-val">
                          {fmtVal(f)}
                          {f.unit && <span className="slider-unit">{f.unit}</span>}
                        </span>
                      </div>
                      <input
                        type="range" className="slider"
                        min={f.min} max={f.max} step={f.step} value={values[f.key]}
                        style={{ "--pct": `${pct}%` }}
                        onChange={e => setValues(p => ({ ...p, [f.key]: parseFloat(e.target.value) }))}
                      />
                      <div className="slider-range">
                        <span>{f.min}</span>
                        <span className="slider-desc">{f.desc}</span>
                        <span>{f.max}</span>
                      </div>
                    </div>
                  );
                })}
              </div>

              <button
                className={`predict-btn ${loading ? "loading" : ""}`}
                onClick={predict}
                disabled={loading || apiStatus !== "ok"}
              >
                {loading ? <><span className="spinner" />Analyzing…</> : "Analyze Patient"}
              </button>
              {error && <p className="err">{error}</p>}
            </div>

            {/* Right — result */}
            <div className="result-panel">
              {result ? (
                <>
                  {/* Probability gauge */}
                  <div className="result-card" style={{ background: risk.bg, borderColor: `${risk.color}28` }}>
                    <div className="gauge-wrap">
                      <Gauge probability={result.probability} color={risk.color} />
                      <div className="gauge-center">
                        <span className="gauge-pct" style={{ color: risk.color }}>
                          {(result.probability * 100).toFixed(1)}%
                        </span>
                        <span className="gauge-lbl">probability</span>
                      </div>
                    </div>
                    <div className="result-info">
                      <div className="result-diagnosis" style={{ color: risk.color }}>{result.label}</div>
                      <div className="result-risk">{risk.label}</div>
                    </div>
                  </div>

                  {/* Feature contributions */}
                  <div className="card contrib-card">
                    <span className="section-label">Feature Impact</span>
                    <p className="contrib-sub">Contribution toward diabetic (+) or healthy (−), sorted by magnitude</p>
                    <div className="contrib-list">
                      {Object.entries(result.feature_contributions)
                        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                        .map(([name, val]) => {
                          const maxAbs = Math.max(...Object.values(result.feature_contributions).map(Math.abs));
                          const pct = maxAbs > 0 ? (Math.abs(val) / maxAbs) * 100 : 0;
                          const pos = val >= 0;
                          return (
                            <div key={name} className="contrib-row">
                              <span className="contrib-name">
                                {FEATURES.find(f => f.key === name)?.label ?? name}
                              </span>
                              <div className="contrib-bar-wrap">
                                <div className="contrib-track">
                                  <div className="contrib-fill" style={{
                                    left:       pos ? "50%" : `${50 - pct / 2}%`,
                                    width:      `${pct / 2}%`,
                                    background: pos ? "#ef4444" : "#22c55e",
                                  }} />
                                  <div className="contrib-mid" />
                                </div>
                              </div>
                              <span className="contrib-val" style={{ color: pos ? "#fca5a5" : "#86efac" }}>
                                {pos ? "+" : ""}{val.toFixed(3)}
                              </span>
                            </div>
                          );
                        })}
                    </div>
                  </div>
                </>
              ) : (
                <div className="empty">
                  <div className="empty-icon">
                    <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round">
                      <circle cx="12" cy="12" r="10"/>
                      <path d="M12 8v4M12 16h.01"/>
                    </svg>
                  </div>
                  <p className="empty-title">No prediction yet</p>
                  <p className="empty-sub">Set patient parameters and click <em>Analyze Patient</em></p>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ═══ METRICS ═══ */}
        {tab === "metrics" && (
          <>
            {modelInfo ? (
              <>
                <div className="stat-row">
                  {[
                    { label: "Accuracy",  val: modelInfo.test_metrics.accuracy },
                    { label: "F1 Score",  val: modelInfo.test_metrics.f1_score },
                    { label: "Precision", val: modelInfo.test_metrics.precision },
                    { label: "ROC-AUC",   val: modelInfo.roc_auc, gold: true },
                  ].map(s => (
                    <div key={s.label} className={`stat-card ${s.gold ? "gold" : ""}`}>
                      <div className="stat-num" style={s.gold ? { color: "#fbbf24" } : {}}>
                        {(s.val * 100).toFixed(1)}%
                      </div>
                      <div className="stat-lbl">{s.label}</div>
                    </div>
                  ))}
                </div>

                <div className="metrics-grid">
                  <div className="card">
                    <span className="section-label">Test Set</span>
                    <div className="m-bars">
                      {Object.entries(modelInfo.test_metrics).map(([k, v]) => (
                        <div key={k} className="m-row">
                          <div className="m-meta">
                            <span className="m-key">{k.replace("_", " ")}</span>
                            <span className="m-val">{(v * 100).toFixed(1)}%</span>
                          </div>
                          <div className="m-track"><div className="m-fill blue" style={{ width: `${v * 100}%` }} /></div>
                        </div>
                      ))}
                    </div>
                    <div className="model-note" style={{ marginTop: 18 }}>
                      <b>ROC-AUC</b>&nbsp;
                      <span style={{ fontFamily: "var(--mono)", color: "#fbbf24", fontWeight: 500 }}>
                        {(modelInfo.roc_auc * 100).toFixed(1)}%
                      </span>
                      <span style={{ color: "var(--text-3)", fontSize: 10, marginLeft: 6 }}>
                        threshold-independent discrimination
                      </span>
                    </div>
                  </div>

                  <div className="card">
                    <span className="section-label">Training Set</span>
                    <div className="m-bars">
                      {Object.entries(modelInfo.training_metrics).map(([k, v]) => (
                        <div key={k} className="m-row">
                          <div className="m-meta">
                            <span className="m-key">{k.replace("_", " ")}</span>
                            <span className="m-val">{(v * 100).toFixed(1)}%</span>
                          </div>
                          <div className="m-track"><div className="m-fill green" style={{ width: `${v * 100}%` }} /></div>
                        </div>
                      ))}
                    </div>
                    <div className="model-note">
                      <b>Model</b> {modelInfo.model_type}<br />
                      <b>Features</b> {modelInfo.features.join(", ")}
                    </div>
                  </div>
                </div>
              </>
            ) : (
              <div className="empty card">
                <p className="empty-title">Connect to API to view metrics</p>
              </div>
            )}
          </>
        )}

        {/* ═══ LEARN ═══ */}
        {tab === "learn" && (
          <div className="learn-grid">
            {[
              {
                n: "01", title: "Sigmoid Function",
                body: "Logistic Regression wraps the linear combination w·x + b inside a sigmoid, squashing any real number into (0, 1). This output is a probability — values ≥ 0.5 are classified as diabetic.",
                code: "σ(z) = 1 / (1 + e^(−z))\n\nz = w₁·Glucose + w₂·BMI + … + b",
              },
              {
                n: "02", title: "Binary Cross-Entropy Loss",
                body: "MSE creates a non-convex surface for classification — we use cross-entropy instead. It penalizes confident wrong predictions exponentially. When correct and confident, loss approaches zero.",
                code: "L = −[y·log(ŷ) + (1−y)·log(1−ŷ)]\n\nJ(w,b) = (1/m) Σ L",
              },
              {
                n: "03", title: "Gradient Descent",
                body: "We compute partial derivatives of cost w.r.t. each weight, then step opposite the gradient. After 2000 iterations the weights converge — matching sklearn's optimized L-BFGS solver.",
                code: "w ← w − α · (1/m) · Xᵀ · (ŷ − y)\nb ← b − α · (1/m) · Σ(ŷ − y)",
              },
              {
                n: "04", title: "Feature Scaling",
                body: "Glucose (0–300) and Pedigree (0–2.5) live on very different scales. Without standardization, gradient descent oscillates. The scaler is fit on training data only — never test (no leakage).",
                code: "x_scaled = (x − μ_train) / σ_train",
              },
            ].map(c => (
              <div key={c.n} className="card learn-card">
                <div className="learn-head">
                  <span className="learn-n">{c.n}</span>
                  <h3 className="learn-h">{c.title}</h3>
                </div>
                <p className="learn-p">{c.body}</p>
                <pre className="learn-code">{c.code}</pre>
              </div>
            ))}
          </div>
        )}
      </main>

      {/* ── Footer ── */}
      <footer className="footer">
        <p>NumPy · FastAPI · React · Pima Indians Diabetes Dataset</p>
      </footer>
    </div>
  );
}
