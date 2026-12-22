# YogaAI

YogaAI recognizes eight yoga poses from a live camera, an uploaded photo or a sample in the pose library. The English voice coach gives one instruction at a time. For example, in Warrior pose it may say “Move your left knee slightly to the left so it lines up with your ankle.”

## Run the studio

Run the commands for your platform from the folder containing `web_app.py`, the trained model and the dataset folders.

### Windows (PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m flask --app web_app run --host 127.0.0.1 --port 5001
```

### macOS (Python 3.11)

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mac.txt
python -m flask --app web_app run --host 127.0.0.1 --port 5001
```

### Open the studio

Open [YogaAI Studio](http://127.0.0.1:5001/#studio). Keep the terminal open during practice. Press Ctrl+C to stop the server. To start it again on Windows, run just the Flask command from the project folder.

Running `python web_app.py` instead launches the browser automatically and listens on all network interfaces. Use the loopback command above for a session limited to this computer.

## Try a session

1. Open **Pose library** and choose Tree, Triangle, Dancer, Butterfly, Warrior, Downward-facing dog, Goddess or Half Moon. Select the heart to keep a pose in **Favorites**.
2. Select **Open camera** and allow camera access, or select **Upload photo** for a JPG, PNG or WebP up to 15 MB. Keep your shoulders, hips, hands and feet in the frame.
3. Turn on **Voice coach** to hear the pose name and a short cue. The coach uses your left and right. It waits for each instruction to finish and pauses before the next one. **Replay** repeats the current instructions.
4. Select **View reference** to compare poses. **Angle differences** lists measurements outside the reference range. **Stop** ends the camera session.

The browser uses speech synthesis and prefers a local US English voice. It can also use another English voice. If you cannot hear the coach, check that your browser supports speech synthesis, enable an English voice on your device and select **Replay**. The instructions also appear on screen.

## How the feedback works

MediaPipe Pose locates 33 landmarks. The application calculates 12 directed angles, scales them with the saved StandardScaler and passes them to a TensorFlow/Keras classifier. The model chooses among eight classes. Its confidence describes the predicted class. A pose outside those classes can still receive a high confidence value.

The studio suppresses the alignment score below 65% confidence. For each applicable angle more than 18° from the class average, the score drops by 11 points from 100, with a minimum of 50. The chart shows eight measurements. The scoring rules also consider the right hip, the neck for Goddess and the wrist features for Butterfly. The score describes similarity to the dataset average. Camera placement, visibility and individual proportions can affect it.

The coach uses visible landmarks to choose movement directions. When it cannot determine your orientation, it gives a cue relative to a body part or a general reminder for the pose. Live mode drops outdated advice and waits for a stable observation before speaking.

## Camera and data

The browser shows the video directly and sends one JPEG at a time to the Flask server. It draws the returned landmarks over the video. **FPS** is the preview rate. **Analysis** counts processed frames per second. The studio processes images in memory and stores favorites and the voice setting in the browser. It does not request microphone access.

## Project files

| File | Purpose |
| --- | --- |
| `web_app.py` | Flask routes, pose detection and angle measurements |
| `pose_coach.py` | English names, visibility checks and coaching cues |
| `templates/index.html`, `static/studio/` | Studio, pose library, camera preview and voice playback |
| `yoga_pose_model.keras` | Trained classifier |
| `yoga_pose_scaler.joblib`, `yoga_pose_label_encoder.joblib` | Feature scaling and class lookup |
| `ideal_angles.csv`, `ideal_images/` | Reference angles and photos |
| `dataset2/` | Pose photos used for the samples |
| `dataset.py`, `calculate_ideal.py`, `yoga_pose.ipynb` | Feature extraction, reference calculations and training in the source repository |

The working model uses the original class identifiers for file paths, saved favorites and the API field `pose`. The field `pose_name` contains the English display name.

## Tests and other interfaces

Run the Python and JavaScript tests from the project folder. The JavaScript tests use Node.js and its built-in test runner.

```sh
python -m unittest discover -s tests
node --test tests/*.test.js
```

The OpenCV desktop viewer supports a camera or a single file. Press **q** to exit.

```sh
python detection2.py
python detection2.py --source dataset2/Triangle/Images/triangle1.jpg
```

The optional Streamlit interface runs with `streamlit run app.py` if Streamlit is installed. Voice playback is part of the web studio.

## Credits

The [original project](https://github.com/ferhatbozkurt123/yoga-poz-analiz) includes the trained model. The sample photographs come from [Yoga_Poses-Dataset](https://github.com/Manoj-2702/Yoga_Poses-Dataset). See `LICENSE` for the project license and the font licenses in `static/studio/`. The library artwork is for navigation. The model analyzes photographs.
