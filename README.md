# Sign Language Detector

Real-time recognition of the American Sign Language (ASL) fingerspelling alphabet from a webcam.

It tracks your hand with [MediaPipe](https://github.com/google-ai-edge/mediapipe) (through [cvzone](https://github.com/cvzone/cvzone)), turns the 21 hand landmarks into a small set of numbers, and classifies them with a lightweight scikit-learn neural network. No TensorFlow is required.

<!-- Add a demo GIF here, e.g. ![demo](demo.gif) -->

## How it works

1. **Hand tracking:** MediaPipe finds 21 landmark points on your hand in each video frame.
2. **Normalization (`features.py`):** the points are shifted so the wrist is the origin and scaled by hand size. This makes the features independent of where your hand is in the frame and how far it is from the camera.
3. **Classification:** a small neural network (`MLPClassifier`) predicts the letter from those 42 numbers (x and y of each landmark).
4. **Stabilizing:** `test.py` only accepts predictions above 80% confidence and shows the most common letter over the last 10 frames, so the output doesn't flicker.

Training uses each sample plus its mirror image, so the model works with either hand.

Because the model sees landmarks instead of pixels, it is far less sensitive to lighting, background, and skin tone than an image classifier.

## Supported letters

A to Y, except **J** and **Z**, which need hand motion and can't be recognized from a single frame.

## Setup

You need Python 3.10 or 3.11 and a webcam.

```bash
git clone https://github.com/Praveen-S492/Sign-language-detector
cd Sign-language-detector

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

### Run the detector

```bash
python test.py
```

Show a sign to the camera and the predicted letter appears above your hand. Press `q` to quit.

The repo includes a pre-trained model (`Model/landmark_model.joblib`). It was trained on one person's recordings, so for best results record your own data and retrain (below).

### Record your own data

```bash
python collect.py A
```

Hold the sign in view and use these keys:

| Key | Action |
| --- | ------ |
| `s` | save one sample |
| `r` | start / stop continuous recording |
| `q` | quit |

Repeat for every letter. Samples are appended to `Data/landmarks.csv` (not tracked by Git).

Tips for good data:
- Collect about 150 or more samples per letter.
- Vary the distance, angle, and lighting a little, and record in several short sessions.
- Sign each letter in its standard form and keep it consistent. G, H, P, and Q are signed sideways or pointing down.
- Make sure the hand outline is visible while you record. Samples are only saved when a hand is detected.

### Train the model

```bash
python train.py
```

This prints the number of samples per letter and the test accuracy, then saves `Model/landmark_model.joblib`.

### Redo a letter

```bash
python remove_letter.py G
python collect.py G
python train.py
```

`remove_letter.py` deletes all samples of one letter (after saving a backup to `Data/landmarks_backup.csv`).

## Project structure

```
collect.py          record landmark samples for one letter
features.py         landmark normalization shared by all scripts
train.py            train the classifier from Data/landmarks.csv
test.py             live webcam recognition
remove_letter.py    delete one letter's samples so you can re-record it
Model/              the trained model
requirements.txt    dependencies
```

## Limitations

- Fingerspelling letters only, no full words or sentences, and no J or Z.
- Accuracy depends on the data it was trained on. Similar signs (such as M, N, S, T and A) are the most likely to be confused.
- Accuracy numbers printed by `train.py` come from a random split of the same recordings, so they are optimistic. Real-world accuracy is lower, so test it live.
- One hand at a time.
- The saved `.joblib` model only loads reliably with the scikit-learn version it was trained with. If loading fails, retrain with `python train.py`.

## License

MIT. See [LICENSE](LICENSE).