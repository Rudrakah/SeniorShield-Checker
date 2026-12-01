# SeniorShield Checker — Adaption Labs Hackathon App

A senior-citizen-friendly SMS & WhatsApp scam detector built around a lightweight (<3B) model fine-tuned with **Adaption Labs (Adaptive Data + Tiny Autoscientist)** and exported to Hugging Face.

## Project Structure

- `backend/main.py` — FastAPI server exposing `/health`, `/analyze-message`, and serving the UI
- `backend/inference.py` — Inference engine supporting `hf_api` (Hugging Face API), `local_peft` (`transformers` + `peft`), and `demo` (built-in preview mode)
- `backend/parser.py` — Strict parser extracting `[SCAM]` / `[SAFE]`, plain-language explanation, and next action step
- `backend/config.py` — `.env` configuration via `pydantic-settings`
- `static/index.html` — High-contrast, large-font Tailwind UI with color-coded cards, Read Aloud button, and **Compare vs Base Model** mode
- `tests/test_api.py` — Automated API and parser tests

---

## Quick Start (Local Run)

1. **Create `.env` from the example:**
   ```bash
   cp .env.example .env
   ```
   (On Windows PowerShell: `Copy-Item .env.example .env`)

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(If you want to run the LoRA adapter locally with `INFERENCE_MODE=local_peft`, also install `torch transformers peft accelerate`.)*

3. **Run the app:**
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

4. **Open in your browser:**
   Visit `http://localhost:8000`

---

## Connecting Your Fine-Tuned Hugging Face Model

Once Tiny Autoscientist finishes training and you export your adapter weights to Hugging Face:

1. Open `.env` and update:
   ```env
   INFERENCE_MODE=hf_api
   FINETUNED_MODEL_ID=your-hf-username/your-adaption-model-id
   BASE_MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
   HF_TOKEN=hf_your_access_token
   ```
2. Restart `uvicorn backend.main:app --reload --port 8000`.
3. Or click **Model Settings** in the top-right corner of the web UI to test a different Hugging Face Model ID live during your demo!

---

## Quick Hackathon Deployment

### Option A: Render / Railway (Fastest 2-Minute Cloud URL)
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- **Environment Variables:** `INFERENCE_MODE=hf_api`, `FINETUNED_MODEL_ID=...`, `BASE_MODEL_ID=...`, `HF_TOKEN=...`

### Option B: Public Tunnel from Laptop (Instant Demo)
If running locally on port `8000`, expose it for judges in one command:
```bash
npx localtunnel --port 8000
```
or with Cloudflare Tunnel:
```bash
cloudflared tunnel --url http://localhost:8000
```
