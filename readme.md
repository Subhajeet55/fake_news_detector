# FakeNewsDetector

Simple, well-structured Fake News Detector (headline-based) built as pure Python scripts with an advanced Streamlit UI.


## Quick start

1. Put `Fake.csv` and `True.csv` into `data/`.
2. Create and activate a virtual environment.
3. `pip install -r requirements.txt`
4. Train model:
   ```bash
   python -m src.train --data_dir data --model_dir models
