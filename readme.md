# FakeNewsDetector

Simple, well-structured Fake News Detector (headline-based) built as pure Python scripts with an advanced Streamlit UI.

Project structure, run instructions, and requirements are provided. The original project list and internship requirements used to craft this project are included in the uploaded PDF at: `/mnt/data/python projects.pdf`. :contentReference[oaicite:1]{index=1}

## Quick start

1. Put `Fake.csv` and `True.csv` into `data/`.
2. Create and activate a virtual environment.
3. `pip install -r requirements.txt`
4. Train model:
   ```bash
   python -m src.train --data_dir data --model_dir models
