<h1><a href="https://indiansignlanguageprj.streamlit.app">Indian Sign Language Detection</a></h1>

Real-time Indian Sign Language (ISL) hand sign recognition using hand landmarks and a neural network. The detected sign is shown as text in [Hindi / Tamil / Telugu / Kannada / Malayalam].

## Features
- Collects your own hand sign data using a webcam
- Trains a classifier on hand landmark coordinates
- Real-time prediction from the webcam
- Output in multiple Indian languages (fonts included)

## Tech Stack
- Python
- [PyTorch] for the model
- [MediaPipe] for hand landmarks
- [OpenCV] for webcam capture
- [Streamlit] for deployment

## Project Structure
| File | Purpose |
|------|---------|
| `collection.py` | Collects landmark data and saves it to `hand_sign_data.csv` |
| `training.py` | Trains the model and saves `landmark_model.pth` and `label_map.pkl` |
| `prediction.py` | Runs real-time detection using the trained model |
| `*.ttf` | Fonts to render Hindi, Tamil, Telugu, Kannada, Malayalam text |

## Setup
```bash
git clone https://github.com/Sivasanjay24/ISL.git
cd ISL
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
```bash
python collection.py   # 1. collect data
python training.py     # 2. train the model
python prediction.py   # 3. run detection
```

## Signs Supported
[List the signs/letters/words your model recognizes]

## Results
[Accuracy, e.g. "Test accuracy: __%"] 
[Add a screenshot or GIF of the detection running]

## Future Work
- [More signs]
- [Sentence formation]
- [Mobile/web deployment]

## Author
Sivasanjay – https://www.linkedin.com/in/sivasanjay-s
