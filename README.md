# Webcam Face Embedding Capture

This small script opens your webcam, asks for a person name, and saves a face embedding (feature vector) to disk when you press **Enter**.

**Use only with the person’s knowledge/consent.**

## Setup (Windows)

Create and activate a virtual environment:

```bat
cd %USERPROFILE%\OneDrive\Desktop\python_script
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bat
pip install -r requirements.txt
```

This script uses **OpenCV’s YuNet (face detection) + SFace (face embedding)** models.
The first time you run it, it will auto-download the required `.onnx` model files into your output folder.

## Run

```bat
python capture_face_embeddings.py
```

Options:

- Use a different camera index:

```bat
python capture_face_embeddings.py --camera 1
```

- Change output folder:

```bat
python capture_face_embeddings.py --out my_embeddings
```

## Output

Embeddings are saved as NumPy arrays:

- `embeddings/people/<name>/<timestamp>.jpg` (captured photo)
- `embeddings/people/<name>/<timestamp>.npy` (embedding)
- `embeddings/index.json` keeps a simple list of saved captures per person.
