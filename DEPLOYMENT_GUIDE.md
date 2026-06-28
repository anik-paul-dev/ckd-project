# 🩺 CKD Prediction System — Full Deployment Guide
## Free hosting: Hugging Face Spaces (backend) + Vercel (frontend)

---

## OVERVIEW

```
Colab (train once)
    ↓  export .pkl + .keras files
Hugging Face Space (FastAPI backend — runs 24/7 free)
    ↑  API calls
Vercel (React frontend — deployed free)
    ↑  users visit
```

---

## STEP 1 — Export your trained models from Colab

After you have run all cells (1–20) and your models are trained:

1. Add **Cell 21** from `CELL_21_export_models.py` to your notebook.
2. Run it. It will download a file called `ckd_models_for_hf.zip` to your PC.
3. Unzip it. You should have 13 files:
   - `scaler.pkl`
   - `knn.pkl`, `dtc.pkl`, `rf.pkl`, `ada.pkl`, `gb.pkl`, `sgb.pkl`, `xgb.pkl`, `cat.pkl`, `etc.pkl`, `lgbm.pkl`
   - `nn_model.keras`, `fl_global_model.keras`

---

## STEP 2 — Deploy backend to Hugging Face Spaces

### 2a. Create a Hugging Face account
- Go to https://huggingface.co and sign up (free).

### 2b. Create a new Space
1. Click your profile → **New Space**
2. Space name: `ckd-prediction-api`
3. SDK: choose **Docker**
4. Visibility: **Public**
5. Click **Create Space**

### 2c. Upload backend files
In your new Space, click **Files** → **Add file** → **Upload files**.

Upload ALL files from the `huggingface-backend/` folder:
- `app.py`
- `requirements.txt`
- `Dockerfile`
- `README.md`

### 2d. Create a `models/` folder and upload model files
1. In the Space files view, click **Add file** → **Create new file**
2. Type the filename as `models/.gitkeep` and save (this creates the folder)
3. Then click **Add file** → **Upload files**
4. Navigate into `models/` and upload all 13 `.pkl` and `.keras` files

> ⚠️ **Important**: Large model files (`.keras`) may need to use Hugging Face's LFS.
> If upload fails for large files, install git-lfs:
> ```
> git lfs install
> git lfs track "*.keras" "*.pkl"
> git add .gitattributes
> ```
> Then push via git (see section 2e below).

### 2e. Alternative: Push via Git (recommended for large files)
```bash
# Install git-lfs first: https://git-lfs.com/
git lfs install

# Clone your Space
git clone https://huggingface.co/spaces/YOUR-USERNAME/ckd-prediction-api
cd ckd-prediction-api

# Copy backend files into this folder
# (copy app.py, requirements.txt, Dockerfile, README.md, and models/ folder)

# Track large files
git lfs track "*.keras"
git lfs track "*.pkl"
git add .gitattributes

git add .
git commit -m "Add CKD prediction API with models"
git push
```

### 2f. Wait for the Space to build
- HF will automatically build your Docker image. Takes 3–8 minutes.
- Status shows "Building" then "Running".
- Once running, your API URL is:
  `https://YOUR-USERNAME-ckd-prediction-api.hf.space`

### 2g. Test the API
Visit: `https://YOUR-USERNAME-ckd-prediction-api.hf.space/`
You should see: `{"status": "CKD Prediction API is running", "models_loaded": 12}`

---

## STEP 3 — Deploy frontend to Vercel

### 3a. Push React code to GitHub
1. Create a free GitHub account at https://github.com
2. Create a new repository called `ckd-prediction-frontend`
3. Upload all files from the `react-frontend/` folder

Or via command line:
```bash
cd react-frontend
git init
git add .
git commit -m "Initial CKD frontend"
git remote add origin https://github.com/YOUR-USERNAME/ckd-prediction-frontend.git
git push -u origin main
```

### 3b. Deploy to Vercel
1. Go to https://vercel.com and sign up with your GitHub account (free)
2. Click **Add New Project**
3. Import your `ckd-prediction-frontend` repository
4. Framework Preset: **Vite**
5. Root Directory: leave as `/` (or `react-frontend/` if you pushed the whole project)
6. Build Command: `npm run build`
7. Output Directory: `dist`

### 3c. Set the environment variable
Before deploying, add an environment variable:
- Key: `VITE_API_URL`
- Value: `https://YOUR-USERNAME-ckd-prediction-api.hf.space`

  *(Replace YOUR-USERNAME with your actual Hugging Face username)*

8. Click **Deploy**

### 3d. Your site is live!
Vercel gives you a URL like `https://ckd-prediction-frontend.vercel.app`

---

## STEP 4 — Test the full system

1. Open your Vercel URL
2. Fill in patient details (default values are pre-filled as an example)
3. Click **Predict**
4. See results from all 12 models with risk bars and ensemble vote

---

## IMPORTANT NOTES

### Hugging Face Space sleep mode
- Free HF Spaces go to sleep after ~15 minutes of inactivity.
- The first request after sleep takes ~30 seconds to wake up.
- To prevent this: upgrade to a paid tier, OR simply visit the Space URL once before your demo.
- The Space URL itself (not your Vercel URL) can be visited to wake it up.

### File size limits
- HF free tier: 10GB storage per repo with LFS — more than enough
- Individual file limit with LFS: no practical limit for model files

### Keeping models updated
- If you retrain in Colab, run Cell 21 again and re-upload the model files to HF
- No need to redeploy Vercel — the frontend auto-calls the updated models

---

## File structure summary

```
ckd-project/
├── huggingface-backend/        ← Upload this to HF Space
│   ├── app.py                  ← FastAPI API
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── README.md
│   └── models/                 ← Upload your .pkl and .keras files here
│       ├── scaler.pkl
│       ├── knn.pkl ... lgbm.pkl
│       ├── nn_model.keras
│       └── fl_global_model.keras
│
├── react-frontend/             ← Push to GitHub, deploy to Vercel
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── main.jsx
│   │   └── components/
│   │       ├── PatientForm.jsx
│   │       └── ResultsPanel.jsx
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── vercel.json
│
└── CELL_21_export_models.py    ← Add this cell to your Colab notebook
```
