# Vision Detective

A local Streamlit game and computer vision lab for exploring how controlled image transformations affect a pretrained classifier. Built for the Edge AI and Robotics: Data Center Vision course at Thapar Institute of Engineering and Technology.

## Run on Windows

Python 3.11–3.13 is recommended. From PowerShell in this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m vision_detective.setup_check
streamlit run app.py
```

The first requested sample downloads a balanced 1,000-image STL-10 subset (96 × 96 RGB; about 18 MB) to `data/raw/`; it is not downloaded on app startup. The first inference downloads official TorchVision MobileNetV3 Small ImageNet weights (about 10 MB) to the user's Torch cache. Both are cached for later runs. No API key or paid service is used. CPU is used by default.

If PowerShell blocks environment activation, run the app with the interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m vision_detective.setup_check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Game modes

- **Spot the Change:** find the transformed tile among 6 or 9 images selected from one 96 × 96 STL-10 category. The game knows the transformation and altered index; MobileNet is not used as a tamper detector.
- **Outsmart the AI:** forecast whether MobileNetV3 will hold its ImageNet class, lose confidence while keeping that class, or switch to a new class. Correct forecasts earn session XP and streak bonuses.
- **Live Object Hunt:** stream browser camera frames through YOLO26n, see real-time COCO object boxes, and complete a selected target mission for XP. YOLO26 detects objects such as people and remotes; its standard COCO model does not include a separate hand class. Camera inference runs on the machine serving Streamlit, and performance depends on its CPU.

The Spot the Change classifier lab compares top-five predictions, score margins, normalized entropy, overlap between ranked classes, confidence shift, and inference time for original and altered evidence.

Upload an image in either model lab or select an STL-10 category. Uploaded labels are not verified, so the app reports prediction stability, never accuracy, for those images.

## Scoring

For a correct answer: `(100 base + time bonus + streak bonus) × difficulty multiplier`, rounded to an integer. Time bonus is `round(50 × (1 - elapsed / 30))`, clamped to 0–50. Streak bonus is five points per earlier consecutive correct answer, capped at 25. Multipliers: Easy 1.0, Medium 1.2, Hard 1.5. Incorrect answers receive zero and reset the streak. Session state prevents a round from scoring twice.

## Project layout

```text
app.py                         Streamlit interface and session state
vision_detective/augment.py    Image transformations
vision_detective/dataset.py    STL-10 image pool and puzzle creation
vision_detective/game.py       Puzzle model and pure scoring functions
vision_detective/model.py      Cached CPU MobileNetV3 inference
vision_detective/setup_check.py Environment and model smoke check
tests/test_game.py             Scoring, transform, and puzzle tests
evaluate.py                    Reproducible CSV stability evaluation
```

Run checks:

```powershell
python -m pytest -q
python evaluate.py --images 10
```

The evaluation command writes measured comparisons, a chart, and a report under `outputs/`; it is intentionally not run automatically at startup. The included sample report is generated from the current STL-10 image pool and reports prediction stability, not accuracy, because STL-10 labels are not ImageNet ground truth. Results depend on downloaded weights and actual CPU performance. The game image subset is the 96 × 96 [STL-10 stratified subset](https://huggingface.co/datasets/Chiranjeev007/STL-10_Subset), labeled MIT in its dataset card.

## Model and preprocessing

The model is `torchvision.models.mobilenet_v3_small` with `MobileNet_V3_Small_Weights.DEFAULT`. Its bundled transform applies the official resize, crop, tensor conversion, and normalization. Predictions are softmax probabilities from a real model forward pass. Inference runs on CPU and returns top-k labels with confidence values. Weight download/loading failures are shown in the UI.

## Limitations

STL-10 images are 96 × 96 and are enlarged for display and preprocessed for ImageNet inference. Same-category tiles limit category mismatch, but image instances naturally differ. The model was trained on ImageNet rather than STL-10. A same top-1 prediction is not evidence the prediction is correct. Timing measures the model forward pass, not the full app or the one-time model load.

## Academic notes

The architecture, augmentation choices, metrics, and limitations are summarized in this README. The saved evaluation methodology and results are in [evaluation_report.md](outputs/evaluation_report.md).
