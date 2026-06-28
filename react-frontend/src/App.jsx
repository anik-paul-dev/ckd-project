import { useState } from "react";
import PatientForm from "./components/PatientForm";
import ResultsPanel from "./components/ResultsPanel";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_URL || "https://YOUR-HF-USERNAME-ckd-prediction-api.hf.space";

export default function App() {
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  const handlePredict = async (patientData) => {
    setLoading(true);
    setError(null);
    setResults(null);
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patientData),
      });
      if (!res.ok) throw new Error(`API error: ${res.status}`);
      const data = await res.json();
      setResults(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-inner">
          <div className="header-badge">THESIS PROJECT</div>
          <h1 className="app-title">
            <span className="title-accent">CKD</span> Prediction System
          </h1>
          <p className="app-subtitle">
            Chronic Kidney Disease Detection using Machine Learning,
            Neural Networks &amp; Federated Learning
          </p>
          <div className="model-count-strip">
            <span>12 Models</span>
            <span className="dot">·</span>
            <span>10 ML Algorithms</span>
            <span className="dot">·</span>
            <span>Neural Network</span>
            <span className="dot">·</span>
            <span>Federated Learning</span>
          </div>
        </div>
      </header>

      <main className="app-main">
        <div className="content-grid">
          <section className="form-section">
            <div className="section-label">Patient Details</div>
            <PatientForm onSubmit={handlePredict} loading={loading} />
          </section>

          <section className="results-section">
            <div className="section-label">Prediction Results</div>
            {error && (
              <div className="error-card">
                <span className="error-icon">⚠️</span>
                <div>
                  <strong>Connection error</strong>
                  <p>{error}</p>
                  <p className="error-hint">Make sure your Hugging Face Space is running and <code>VITE_API_URL</code> is set in Vercel.</p>
                </div>
              </div>
            )}
            {!results && !error && !loading && (
              <div className="empty-state">
                <div className="empty-icon">🩺</div>
                <p>Fill in patient details and click <strong>Predict</strong> to see results from all 12 models.</p>
              </div>
            )}
            {loading && (
              <div className="loading-state">
                <div className="spinner" />
                <p>Running prediction across all models…</p>
              </div>
            )}
            {results && <ResultsPanel data={results} />}
          </section>
        </div>
      </main>

      <footer className="app-footer">
        <p>For research and academic purposes only. Not a substitute for clinical diagnosis.</p>
      </footer>
    </div>
  );
}
