# Deploying

You need a trained `model.pt` in this folder first (`python train.py --dataset mnist --epochs 8`,
or train in Colab and download it). The server will start without it but `/predict` returns an error.

## 0. Test the container locally (optional, needs Docker)
```bash
docker build -t digit-recognizer .
docker run -p 7860:7860 digit-recognizer
```
Open http://localhost:7860

## Option A: Hugging Face Spaces (free, easiest)
1. Create an account at huggingface.co, then **New Space**: pick **Docker** as the SDK, **Blank** template, public.
2. Clone it and copy the project in:
   ```bash
   git clone https://huggingface.co/spaces/<your-hf-username>/handwriting-recognizer
   cp -r digit-recognizer/. handwriting-recognizer/
   cd handwriting-recognizer
   git add .
   git commit -m "Deploy digit recognizer"
   git push
   ```
   (When git asks for a password, use a Hugging Face access token with write permission.)
3. The Space builds automatically (3-5 minutes). Your app will be at
   `https://<your-hf-username>-handwriting-recognizer.hf.space`

The front matter at the top of `README.md` is what tells Spaces to use Docker on port 7860.

## Option B: Render (free tier)
1. Push this folder to a GitHub repo (include `model.pt`).
2. On render.com: **New → Web Service**, connect the repo, choose **Docker** as the runtime.
3. Deploy. Render sets `$PORT` automatically and the Dockerfile already reads it.

## Notes
- Free tiers sleep when idle, so the first request after a pause can take 30-60 seconds.
- `model.pt` is about 2 MB, so it can be committed to git normally.
- To switch models (e.g. MNIST to EMNIST), retrain, replace `model.pt`, and push again.
