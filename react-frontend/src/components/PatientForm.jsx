import { useState } from "react";

const DEFAULTS = {
  age: 45,
  blood_pressure: 80,
  specific_gravity: 1.02,
  albumin: 1,
  sugar: 0,
  red_blood_cells: 1,
  pus_cell: 1,
  pus_cell_clumps: 0,
  bacteria: 0,
  blood_glucose_random: 120,
  blood_urea: 40,
  serum_creatinine: 1.2,
  sodium: 137,
  potassium: 4.5,
  haemoglobin: 13.5,
  packed_cell_volume: 41,
  white_blood_cell_count: 7000,
  red_blood_cell_count: 4.5,
  hypertension: 0,
  diabetes_mellitus: 0,
  coronary_artery_disease: 0,
  appetite: 1,
  peda_edema: 0,
  aanemia: 0,
};

const NUMERIC_FIELDS = [
  { key: "age", label: "Age", unit: "years", min: 1, max: 100, step: 1 },
  { key: "blood_pressure", label: "Blood Pressure", unit: "mm/Hg", min: 50, max: 180, step: 1 },
  { key: "specific_gravity", label: "Specific Gravity", unit: "", min: 1.005, max: 1.03, step: 0.005 },
  { key: "albumin", label: "Albumin", unit: "", min: 0, max: 5, step: 1 },
  { key: "sugar", label: "Sugar", unit: "", min: 0, max: 5, step: 1 },
  { key: "blood_glucose_random", label: "Blood Glucose Random", unit: "mgs/dl", min: 50, max: 500, step: 1 },
  { key: "blood_urea", label: "Blood Urea", unit: "mgs/dl", min: 1, max: 400, step: 1 },
  { key: "serum_creatinine", label: "Serum Creatinine", unit: "mgs/dl", min: 0.4, max: 76, step: 0.1 },
  { key: "sodium", label: "Sodium", unit: "mEq/L", min: 100, max: 165, step: 1 },
  { key: "potassium", label: "Potassium", unit: "mEq/L", min: 2.5, max: 47, step: 0.1 },
  { key: "haemoglobin", label: "Haemoglobin", unit: "gms", min: 3.1, max: 17.8, step: 0.1 },
  { key: "packed_cell_volume", label: "Packed Cell Volume", unit: "%", min: 9, max: 54, step: 1 },
  { key: "white_blood_cell_count", label: "WBC Count", unit: "cells/cumm", min: 2200, max: 26400, step: 100 },
  { key: "red_blood_cell_count", label: "RBC Count", unit: "millions/cmm", min: 2.1, max: 8, step: 0.1 },
];

const BINARY_FIELDS = [
  { key: "red_blood_cells", label: "Red Blood Cells", options: [{ v: 1, label: "Normal" }, { v: 0, label: "Abnormal" }] },
  { key: "pus_cell", label: "Pus Cell", options: [{ v: 1, label: "Normal" }, { v: 0, label: "Abnormal" }] },
  { key: "pus_cell_clumps", label: "Pus Cell Clumps", options: [{ v: 1, label: "Present" }, { v: 0, label: "Not Present" }] },
  { key: "bacteria", label: "Bacteria", options: [{ v: 1, label: "Present" }, { v: 0, label: "Not Present" }] },
  { key: "hypertension", label: "Hypertension", options: [{ v: 1, label: "Yes" }, { v: 0, label: "No" }] },
  { key: "diabetes_mellitus", label: "Diabetes Mellitus", options: [{ v: 1, label: "Yes" }, { v: 0, label: "No" }] },
  { key: "coronary_artery_disease", label: "Coronary Artery Disease", options: [{ v: 1, label: "Yes" }, { v: 0, label: "No" }] },
  { key: "appetite", label: "Appetite", options: [{ v: 1, label: "Good" }, { v: 0, label: "Poor" }] },
  { key: "peda_edema", label: "Pedal Edema", options: [{ v: 1, label: "Yes" }, { v: 0, label: "No" }] },
  { key: "aanemia", label: "Anaemia", options: [{ v: 1, label: "Yes" }, { v: 0, label: "No" }] },
];

export default function PatientForm({ onSubmit, loading }) {
  const [form, setForm] = useState(DEFAULTS);

  const set = (key, val) => setForm((f) => ({ ...f, [key]: val }));

  const handleSubmit = (e) => {
    e.preventDefault();
    onSubmit(form);
  };

  const handleReset = () => setForm(DEFAULTS);

  return (
    <form className="patient-form" onSubmit={handleSubmit}>
      <div className="form-group-title">📊 Lab Measurements</div>
      <div className="numeric-grid">
        {NUMERIC_FIELDS.map(({ key, label, unit, min, max, step }) => (
          <div className="field" key={key}>
            <label className="field-label">
              {label}
              {unit && <span className="field-unit">{unit}</span>}
            </label>
            <input
              type="number"
              className="field-input"
              value={form[key]}
              min={min}
              max={max}
              step={step}
              onChange={(e) => set(key, parseFloat(e.target.value))}
              required
            />
          </div>
        ))}
      </div>

      <div className="form-group-title">🔬 Clinical Findings</div>
      <div className="binary-grid">
        {BINARY_FIELDS.map(({ key, label, options }) => (
          <div className="field" key={key}>
            <label className="field-label">{label}</label>
            <div className="toggle-group">
              {options.map(({ v, label: optLabel }) => (
                <button
                  type="button"
                  key={v}
                  className={`toggle-btn ${form[key] === v ? "active" : ""}`}
                  onClick={() => set(key, v)}
                >
                  {optLabel}
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>

      <div className="form-actions">
        <button type="button" className="btn-secondary" onClick={handleReset}>
          Reset to Default
        </button>
        <button type="submit" className="btn-primary" disabled={loading}>
          {loading ? "Predicting…" : "🔍 Predict"}
        </button>
      </div>
    </form>
  );
}
