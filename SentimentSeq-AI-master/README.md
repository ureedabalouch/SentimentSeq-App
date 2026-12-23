# SentimentSeq AI (Simple RNN + LSTM)

## Run on your computer (Python 3.12)
    python -m venv .venv
    .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    uvicorn app.main:app
Open http://127.0.0.1:8000

## Deploy free on Render
1. Upload this folder, including `models/`, to a GitHub repository (app/, static/ and Dockerfile at the top level).
2. In Render: New > Web Service > connect the repository.
3. Language: Docker. Instance type: Free. Health check path: /health. Deploy.

If you retrain: install tensorflow, then run `python convert_models.py`.

## Supabase login
1. Create a project at supabase.com. Copy the Project URL and the publishable key.
2. On your computer, copy `.env.example` to `.env` and fill in both values.
   On Render, add them as environment variables with the same names.
3. In Supabase > Authentication > URL Configuration, set Site URL to your app's address
   and add it (and http://127.0.0.1:8000) to Redirect URLs.
4. In the project's JWT signing keys settings, the current key must be ECC (ES256) or RSA,
   not the legacy HS256 secret.

Never put the secret key in this project.

## Project links
- [Report](https://drive.google.com/file/d/1Y_d7dLG80gFnOEtjcf5eRHpK5Qx92iER/view?usp=sharing)
- [Presentation slides](https://drive.google.com/file/d/1Og7meII1XHV5GafbICUGNZqCAlhmZWX9/view?usp=sharing)
