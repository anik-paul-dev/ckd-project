import { useEffect, useRef } from "react";

const ML_COLOR = "#3b82f6";
const NN_COLOR = "#ef4444";
const FL_COLOR = "#8b5cf6";
const THRESHOLD_COLOR = "#1e293b";

function getRiskColor(pct) {
  if (pct >= 70) return "#ef4444";
  if (pct >= 50) return "#f97316";
  if (pct >= 30) return "#eab308";
  return "#22c55e";
}

function getBarColor(model) {
  if (model === "Neural Network") return NN_COLOR;
  if (model === "Federated Learning") return FL_COLOR;
  return ML_COLOR;
}

function RiskBar({ model, ckd_risk_pct, prediction }) {
  const isCKD = prediction === "CKD";
  return (
    <div className="risk-row">
      <div className="risk-model-name">{model}</div>
      <div className="risk-bar-track">
        <div
          className="risk-bar-fill"
          style={{
            width: `${Math.min(ckd_risk_pct, 100)}%`,
            background: getBarColor(model),
            opacity: isCKD ? 1 : 0.55,
          }}
        />
        <div className="risk-threshold-line" style={{ left: "50%" }} />
      </div>
      <div className="risk-pct" style={{ color: getRiskColor(ckd_risk_pct) }}>
        {ckd_risk_pct.toFixed(1)}%
      </div>
      <div className={`risk-badge ${isCKD ? "badge-ckd" : "badge-no-ckd"}`}>
        {isCKD ? "CKD" : "No CKD"}
      </div>
    </div>
  );
}

function DonutChart({ ckdVotes, totalModels }) {
  const canvasRef = useRef(null);
  const noCKD = totalModels - ckdVotes;
  const ckdPct = (ckdVotes / totalModels) * 100;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const cx = canvas.width / 2, cy = canvas.height / 2;
    const R = 54, r = 32;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const drawArc = (start, end, color) => {
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, R, start, end);
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
    };

    const ckdAngle = (ckdVotes / totalModels) * Math.PI * 2;
    if (ckdVotes > 0) drawArc(-Math.PI / 2, -Math.PI / 2 + ckdAngle, "#ef4444");
    if (noCKD > 0) drawArc(-Math.PI / 2 + ckdAngle, -Math.PI / 2 + Math.PI * 2, "#22c55e");

    // donut hole
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = "#0f172a";
    ctx.fill();

    // center text
    ctx.fillStyle = "#f1f5f9";
    ctx.font = "bold 18px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`${ckdPct.toFixed(0)}%`, cx, cy);
  }, [ckdVotes, totalModels]);

  return (
    <div className="donut-wrapper">
      <canvas ref={canvasRef} width={128} height={128} />
      <div className="donut-legend">
        <div className="legend-item">
          <span className="legend-dot" style={{ background: "#ef4444" }} />
          CKD: {ckdVotes} models
        </div>
        <div className="legend-item">
          <span className="legend-dot" style={{ background: "#22c55e" }} />
          No CKD: {noCKD} models
        </div>
      </div>
    </div>
  );
}

export default function ResultsPanel({ data }) {
  const { results, ensemble } = data;
  const isCKD = ensemble.majority_vote === "CKD";

  return (
    <div className="results-panel">
      {/* Ensemble summary card */}
      <div className={`ensemble-card ${isCKD ? "card-ckd" : "card-no-ckd"}`}>
        <div className="ensemble-verdict">
          <div className="verdict-icon">{isCKD ? "⚠️" : "✅"}</div>
          <div>
            <div className="verdict-label">Ensemble Majority Vote</div>
            <div className="verdict-result">{ensemble.majority_vote}</div>
          </div>
        </div>
        <div className="ensemble-stats">
          <div className="stat">
            <div className="stat-value" style={{ color: getRiskColor(ensemble.average_risk_pct) }}>
              {ensemble.average_risk_pct.toFixed(1)}%
            </div>
            <div className="stat-label">Average Risk</div>
          </div>
          <div className="stat">
            <div className="stat-value">{ensemble.ckd_votes}/{ensemble.total_models}</div>
            <div className="stat-label">Models voted CKD</div>
          </div>
        </div>
        <DonutChart ckdVotes={ensemble.ckd_votes} totalModels={ensemble.total_models} />
      </div>

      {/* Legend */}
      <div className="bar-legend">
        <span><span className="legend-dot" style={{ background: ML_COLOR }} /> ML Models</span>
        <span><span className="legend-dot" style={{ background: NN_COLOR }} /> Neural Network</span>
        <span><span className="legend-dot" style={{ background: FL_COLOR }} /> Federated Learning</span>
        <span className="threshold-hint">— 50% threshold</span>
      </div>

      {/* Per-model bars */}
      <div className="risk-bars">
        <div className="risk-axis">
          <span>0%</span>
          <span style={{ marginLeft: "calc(50% - 2rem)" }}>50%</span>
          <span style={{ marginLeft: "auto" }}>100%</span>
        </div>
        {results.map((r) => (
          <RiskBar key={r.model} {...r} />
        ))}
      </div>

      {/* Table */}
      <div className="results-table-wrap">
        <table className="results-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Model</th>
              <th>CKD Risk</th>
              <th>Prediction</th>
            </tr>
          </thead>
          <tbody>
            {[...results]
              .sort((a, b) => b.ckd_risk_pct - a.ckd_risk_pct)
              .map((r, i) => (
                <tr key={r.model}>
                  <td className="table-rank">{i + 1}</td>
                  <td>{r.model}</td>
                  <td style={{ color: getRiskColor(r.ckd_risk_pct), fontWeight: 600 }}>
                    {r.ckd_risk_pct.toFixed(2)}%
                  </td>
                  <td>
                    <span className={`table-badge ${r.prediction === "CKD" ? "badge-ckd" : "badge-no-ckd"}`}>
                      {r.prediction === "CKD" ? "✅ CKD Detected" : "🟢 No CKD"}
                    </span>
                  </td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
