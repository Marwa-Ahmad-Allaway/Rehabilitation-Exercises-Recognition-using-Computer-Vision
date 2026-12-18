# Rehabilitation Exercises Recognition Using Computer Vision and Deep Learning

## 1. Project Overview

This project was developed as part of the Image Processing course. It aims to recognize hand rehabilitation exercises using Computer Vision and Deep Learning.

The system uses a laptop webcam to capture hand movements, extracts hand landmarks using Google's MediaPipe Hand Landmarker, processes the extracted features, and classifies the performed exercise using a 1D Convolutional Neural Network (1D CNN).

The exercises were selected based on the movements defined in the NinaPro DB1 dataset. However, the original dataset was not available in image or video format, as it primarily consists of MATLAB files containing sensor data. Since our project focuses on camera-based exercise recognition using Computer Vision, we collected our own dataset using a laptop webcam, following the exercise definitions provided by NinaPro DB1.

The system processes numerical hand features rather than storing video recordings.

## 2. Project Structure

```text
Rehabilitation-Exercises-Recognition/
│
├── data/
│   ├── p01/
│   └── p02/
│
├── hand_landmarker.task
│
├── requirements.txt
│
├── check_setup.py
├── collect.py
├── data_summary.py
├── common.py
├── augment.py
├── model.py
├── train.py
├── demo.py
│
└── model.pt
```

### File Descriptions

| File | Description |
|---|---|
| `requirements.txt` | Lists the required Python libraries. |
| `check_setup.py` | Verifies the environment, hand detector, and webcam. |
| `collect.py` | Collects movement clips from participants. |
| `data_summary.py` | Displays the number of recorded clips per person and movement. |
| `common.py` | Contains shared settings, landmark detection, feature extraction, and preprocessing functions. |
| `augment.py` | Generates augmented training sequences. |
| `model.py` | Defines the 1D CNN architecture. |
| `train.py` | Loads data, trains the CNN, evaluates it, and saves the trained checkpoint. |
| `demo.py` | Performs real-time exercise recognition using the webcam. |
| `model.pt` | Contains the trained model and normalization information. |

## 3. Dataset Description

### Data Source

The exercises were selected based on the movements defined in the NinaPro DB1 dataset.

The system was designed to use an external camera for capturing hand movements. However, due to the available resources during the project implementation, we used a laptop's built-in webcam instead. In future development, the system could be extended to support smartphone cameras, providing more flexibility and accessibility for users.

### Collected Data

The collected dataset consists of 21 classes:

- 12 movements from Exercise Group A (all movements).
- 8 selected movements from Exercise Group B.
- 1 Rest class.

Data was collected from only two participants due to the limited capabilities of the available laboratory equipment.

Although NinaPro DB1 defines additional movements, we selected a subset based on the available resources.

The dataset can be extended in the future by collecting data from more participants and adding more exercises based on the NinaPro DB1 movement definitions.

### Dataset Organization

Each participant has a separate folder, and each recorded clip is stored as a NumPy file.

```text
data/
│
├── p01/
│   ├── 00_*.npy
│   ├── 01_*.npy
│   └── ...
│
└── p02/
    ├── 00_*.npy
    ├── 01_*.npy
    └── ...
```

Each .npy file contains one processed movement sequence with a shape of (30, 78).

This means that each clip consists of 30 frames, with 78 numerical features extracted from each frame.

## 4. Technologies and Libraries

The project uses the following technologies:

- Python: Main programming language.
- OpenCV: Capturing and processing webcam frames.
- Google MediaPipe: Detecting and tracking hand landmarks.
- NumPy: Numerical operations and storing extracted features.
- PyTorch: Building and training the deep learning model.

## 5. Project Workflow

The project follows these steps:

1. Install the required libraries.
2. Check the project environment and webcam.
3. Collect hand movement data.
4. Analyze the collected dataset.
5. Preprocess the data, augment training samples, and train the CNN model.
6. Test the trained model using live webcam recognition.

Users can also skip the data collection and training stages if they want to use the provided pre-trained model.

## 6. Installation and Setup

### Step 1: Install Requirements

Before running the project, install all required Python libraries.

Open Anaconda Prompt or a terminal in the project directory and run:

```bash
pip install -r requirements.txt
```

The requirements file contains the dependencies needed to run the project, including OpenCV, MediaPipe, NumPy, and PyTorch.

### MediaPipe Hand Landmarker Model

The first run downloads the MediaPipe Hand Landmarker model:

`hand_landmarker.task`

This file is required for detecting the hand and extracting its landmarks.

If the automatic download fails because of an internet or DNS connection problem, download the model manually from:

[MediaPipe](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)

Save the downloaded file in the project directory using the exact filename:

`hand_landmarker.task`

## 7. Setup Verification

### Step 2: Run check_setup.py

Before collecting data, we need to make sure that the environment and webcam are working correctly.

Run:

```bash
python check_setup.py
```

This script performs three main checks:

#### 1. Library Verification

It checks whether the required libraries are installed and prints their versions.

The script checks:

- OpenCV
- MediaPipe
- NumPy
- PyTorch

If a library is missing, it displays an error message and suggests installing the requirements again.

#### 2. Hand Model Verification

The script checks whether the MediaPipe Hand Landmarker model exists.

If the model is missing, it attempts to download it.

After that, it creates the hand detector to ensure that the model can be loaded successfully.

#### 3. Webcam Verification

The script opens the laptop camera and captures frames for approximately eight seconds.

During this process:

1. OpenCV reads frames from the webcam.
2. MediaPipe processes the frames.
3. The detector attempts to identify the hand.
4. The script displays whether a hand has been detected.

At the end, it calculates the percentage of frames in which the hand was successfully detected.

If the detection rate is above 70%, the setup is considered ready.

Output: Confirmation that the required libraries, hand detection model, and webcam are working.

## 8. Hand Landmark Detection and Feature Extraction

### Shared Processing: common.py

The `common.py` file contains shared settings and functions used by the collection, training, and live recognition scripts.

It is not a script that needs to be run independently. Other scripts import it whenever they need its functions.

### MediaPipe Hand Landmark Detection

We selected Google's MediaPipe Hand Landmarker to detect the hand and extract its landmarks.

The detector identifies 21 landmarks representing important hand points, including the wrist, finger joints, and fingertips.

Each landmark contains three coordinates:

- X
- Y
- Z

The system uses these coordinates to describe the hand's shape and movement.

### Feature Extraction

For each frame, the system extracts 78 numerical features:

#### 1. Landmark Coordinates (63 Features)

There are 21 landmarks, and each landmark has three coordinates.

Therefore:

21 × 3 = 63 coordinate features.

#### 2. Joint Angles (15 Features)

The system calculates 15 joint angles using selected groups of three landmarks.

These angles provide additional information about finger bending and hand posture.

Therefore, the total number of features per frame is:

63 + 15 = 78 features.

### Normalization

Before using the extracted coordinates, the system applies normalization:

- The wrist is used as the origin.
- The coordinates are divided by a hand-size reference to reduce the effect of different hand sizes.

This makes the extracted features less dependent on the physical size of the hand and its distance from the camera.

### Final Feature Representation

Each movement clip is represented as:

30 Frames × 78 Features

The resulting numerical data is used for both model training and live recognition.

## 9. Data Collection

### Step 3: Run collect.py

After verifying the setup, the next step is collecting our own dataset.

Run:

```bash
python collect.py --person p01 --exercise A
```

To collect data for another participant:

```bash
python collect.py --person p02 --exercise A
```

The script accepts the following arguments:

| Argument | Description |
|---|---|
| `--person` | Participant ID, such as `p01` or `p02`. |
| `--exercise` | Exercise group: `A`, `B`, `C`, or `all`. |
| `--reps` | Number of repetitions per movement. Default: `8`. |
| `--camera` | Camera index. Default: `0`. |

## How Data Collection Works

### 1. Participant Organization

The script creates a separate folder for each participant inside the data directory.

For example:

```text
- data/p01/
- data/p02/
```

### 2. Selecting Movements

The script loads the movement labels defined in `common.py`.

It includes the Rest class automatically, even when a specific exercise group is selected.

### 3. Recording Preparation

The program displays the movement name and waits for the participant to press SPACE.

The participant then gets one second to prepare before recording starts.

### 4. Capturing Movement Clips

The system records each movement for approximately two seconds.

During recording:

- OpenCV captures webcam frames.
- MediaPipe detects the hand.
- The 21 hand landmarks are extracted.
- The landmarks are converted into numerical features.
- Frames in which the hand is not detected are excluded from the feature sequence.

The program checks that the hand was detected in enough frames before accepting the recording.

### 5. Feature Resampling

The recorded features may have different numbers of frames depending on the webcam frame rate.

To make all clips consistent, the system uses interpolation to resample each clip into exactly 30 frames.

### 6. Saving the Data

The processed sequence is saved as a .npy file inside the participant's folder.

For example:

```text
- data/p01/01_*.npy
```

Each saved file has the shape:

```text
(30, 78)
```

The system saves numerical features instead of video recordings.

### Recording Controls

| Key | Function |
|---|---|
| `SPACE` | Start recording the current movement. |
| `S` | Skip the current movement. |
| `Q` | Quit the collection process. |

Previously recorded clips are kept, so the collection process can be resumed later.

## 10. Dataset Summary

### Step 4: Run `data_summary.py`

After collecting the data, we need to check how many clips have been recorded for each movement and participant.

Run:

```bash
python data_summary.py
```

This script scans the data directory and reads the saved NumPy filenames.

It then:

1. Counts the recorded clips for each movement.
2. Counts the clips belonging to each participant.
3. Displays the number of recorded classes.
4. Calculates the total number of collected clips.
5. Shows how many participants contributed to the dataset.

The output is displayed as a table, making it easier to identify movements with insufficient recordings.

This step is useful for checking dataset completeness before training.

## 11. Data Augmentation

### augment.py

The augment.py file implements data augmentation to increase the diversity of training samples without requiring us to record every possible variation manually.

It operates on the saved numerical features rather than the original video.

The augmentation process includes:

#### 1. Mirroring

Flips the hand coordinates to simulate left-hand and right-hand variations.

#### 2. Rotation

Applies small rotations to simulate different hand and camera orientations.

#### 3. Stretching

Introduces small changes in hand proportions to simulate variations in hand shape and perspective.

#### 4. Time Warping

Changes the temporal sampling of the sequence to simulate slightly faster or slower movements and different starting and ending positions.

#### 5. Noise Injection

Adds small random changes to the landmark coordinates to simulate tracking inaccuracies.

This can also approximate the effect of less accurate tracking when the hand is farther from the camera.

### Important Training Rule

Data augmentation is applied only to training clips.

The test clips remain real and are not augmented.

The default training configuration generates eight augmented copies for each real training clip.

This value can be changed using the --aug-copies argument.

For example, to disable augmentation:

```bash
python train.py --aug-copies 0
```

## 12. Model Training

### Step 5: Run train.py

After collecting and reviewing the dataset, we can train the deep learning model.

Run:

```bash
python train.py
```

The main training process is implemented in train.py, while the CNN architecture is defined in model.py.

### 12.1 Loading the Dataset

The training script searches the data directory for all saved .npy files.

For each file, it loads:

- The movement sequence.
- Its corresponding movement label.
- The participant ID.

The movement label is extracted from the filename.

The script can also filter the dataset by exercise group or participant.

For example:

```bash
python train.py --exercise A
```

To train using selected participants:

```bash
python train.py --people p01,p02
```

### 12.2 Selecting Available Classes

The model only trains on movement classes that actually have recorded data.

The Rest class must be present, along with at least one movement class.

The script checks which movement classes are available and reports missing classes.

This prevents the model from being trained on movements for which no data has been collected.

### 12.3 Splitting the Dataset

The collected data is divided into:

- 75% Training Data.
- 25% Testing Data.

The split is performed separately for each participant and each movement class.

This ensures that both training and testing samples are selected from each participant's recorded clips.

The testing clips are kept separate from training and augmentation.

*Note*: This is a clip-level split, not a participant-independent split. The same participants may appear in both training and testing.

### 12.4 Data Augmentation

After splitting the dataset, the augmentation process is applied to the training clips.

By default, eight additional variations are generated for every real training clip.

The test dataset remains unchanged.

### 12.5 Feature Normalization

The training script calculates the Mean and Standard Deviation of the training features.

These values are used to normalize both training and testing data.

The same normalization values are saved with the trained model and reused during live recognition.

### 12.6 CNN Architecture

We use a 1D Convolutional Neural Network (1D CNN) implemented using PyTorch.

The network receives a sequence containing 30 frames and 78 features per frame.

The architecture consists of:

- First Convolutional Layer: 64 filters, followed by Batch Normalization and ReLU activation.
- Second Convolutional Layer: 128 filters, followed by Batch Normalization and ReLU activation.
- Max Pooling: Reduces the temporal dimension.
- Third Convolutional Layer: 128 filters, followed by Batch Normalization and ReLU activation.
- Adaptive Average Pooling: Produces a fixed-size representation.
- Fully Connected Layers: Learn the final classification representation.
- Dropout: Helps reduce overfitting.
- Output Layer: Produces a score for each available movement class.

### 12.7 Training Configuration

The current training implementation uses:

| Parameter | Value |
|---|---|
| Model | 1D CNN |
| Framework | PyTorch |
| Optimizer | AdamW |
| Learning Rate | 0.002 |
| Weight Decay | 0.01 |
| Loss Function | Cross Entropy Loss |
| Batch Size | 32 |
| Epochs | 300 |
| Default Augmented Copies | 8 |

The model is trained using mini-batches, and the training loss is displayed every 10 epochs.

### 12.8 Model Evaluation

After training, the model is evaluated using the test dataset.

The script calculates:

- Overall test accuracy.
- Accuracy for each movement class.
- Frequently confused movement classes.

This helps us understand which exercises the model recognizes correctly and which movements are more difficult to distinguish.

### 12.9 Saving the Trained Model

After evaluation, the trained model is saved as:

`model.pt`

The saved checkpoint contains:

- The trained CNN parameters.
- The available movement class labels.
- The Mean values used for normalization.
- The Standard Deviation values used for normalization.

These values are required when loading the model for live recognition.

## 13. Live Exercise Recognition

### Step 6: Run demo.py

After successfully training the model, we can test it using the laptop webcam.

Run:

```bash
python demo.py
```

This script loads the trained model.pt checkpoint and performs real-time exercise recognition.

### How Live Recognition Works

1. **Loading the Trained Model**

   The script loads the saved CNN parameters, class labels, Mean, and Standard Deviation from model.pt.

   It then reconstructs the CNN architecture and loads its trained weights.

2. **Capturing Webcam Frames**

   OpenCV continuously captures frames from the laptop camera.

   MediaPipe processes each frame and detects the hand landmarks.

3. **Extracting Features**

   The system extracts the same 78 features used during training.

   This ensures that the live input has the same feature representation as the training data.

4. **Collecting a Movement Sequence**

   The system maintains a buffer containing the hand features from the last two seconds.

   If the hand disappears from the camera, the buffer is cleared.

   Once enough frames have been collected, the sequence is resampled into 30 frames.

5. **Applying Normalization**

   The extracted sequence is normalized using the Mean and Standard Deviation saved during training.

6. **CNN Prediction**

   The normalized sequence is passed to the trained CNN.

   The network produces classification scores, which are converted into probabilities using Softmax.

   The class with the highest probability is selected as the predicted movement.

7. **Displaying the Result**

   The system displays the predicted movement name and its confidence percentage.

   A confidence threshold of 60% is used:

   - If confidence is at least 60%, the predicted movement is displayed.
   - If confidence is below 60%, the system displays Not sure.

Press Q to close the live recognition window.

## 14. Using the Pre-trained Model or Collecting Your Own Data

Users can either use the pre-trained model provided with the project or collect their own dataset and train a new model.

### Option 1: Use the Provided Pre-trained Model

The repository provides a pre-trained model checkpoint named model.pt.

Users can use this model directly to test the real-time exercise recognition system without going through the data collection and training stages.

To run the recognition system:

```bash
python demo.py
```

Make sure that model.pt, the required libraries, and the MediaPipe hand landmark model are available.

*Note*: The pre-trained model recognizes only the movement classes included in the dataset used during its training.

### Option 2: Collect Your Own Dataset (Recommended)

Although the provided pre-trained model can be used for testing, collecting your own dataset is recommended.

Hand movements and their appearance may vary between individuals due to differences in hand proportions, movement styles, and camera conditions.

Therefore, collecting data from your own participants and training a new model can help the system adapt better to your target users and recording environment.

To create your own dataset:

1. Install the required libraries.
2. Run check_setup.py to verify the environment and webcam.
3. Use collect.py to record your own exercise samples.
4. Run data_summary.py to review the collected data.
5. Run train.py to train a new model.
6. Run demo.py to test your newly trained model.

The training process saves the new checkpoint as model.pt, replacing the previous model file.

**Important**: Back up the provided model.pt before training if you want to keep the original pre-trained model.

## 15. Limitations

The current project has some limitations:

- The collected dataset contains only two participants.
- The number of collected exercises is limited to 21 classes.
- The system depends on proper lighting and clear visibility of the hand.
- Hand tracking accuracy may be affected by camera quality, hand orientation, and distance.
- The current model uses 30 frames for each movement sequence.
- The testing split contains clips from participants who also contribute to the training data, so it does not measure generalization to completely unseen participants.

## 16. Future Improvements

Several improvements can be considered in future development:

- Expanding the Dataset: Collecting more data from different participants to improve the diversity of the dataset.
- Adding More Exercises: Including additional movements based on the NinaPro DB1 dataset.
- Reducing the Number of Frames: Investigating whether fewer than 30 frames can provide sufficient information for accurate recognition while reducing processing time.
- Improving Real-Time Performance: Optimizing the recognition pipeline to make predictions faster.
- Improving Generalization: Evaluating the model using completely unseen participants.
- Improving Robustness: Testing under different lighting conditions, camera positions, and hand orientations.

## 17. How to Run the Complete Project

Follow these commands in order:

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify the environment and camera

```bash
python check_setup.py
```

### 3. Collect data for the first participant

```bash
python collect.py --person p01 --exercise A
```

### 4. Collect data for the second participant

```bash
python collect.py --person p02 --exercise A
```

### 5. Check the collected dataset

```bash
python data_summary.py
```

### 6. Train the CNN model

```bash
python train.py
```

### 7. Test the model using the webcam

```bash
python demo.py
```

**Important**: The collection commands above are examples for Exercise Group A. To collect the selected movements from Group B, use --exercise B. Rest is included automatically.

Make sure that the required movements have been recorded for the participants before starting training.

## 18. Conclusion

This project demonstrates a webcam-based approach for recognizing hand rehabilitation exercises using Computer Vision and Deep Learning.

By combining MediaPipe hand landmark detection, numerical feature extraction, data augmentation, and a 1D CNN classifier, the system can recognize selected rehabilitation movements in real time without storing video recordings.

The project also provides a foundation for future improvements, particularly expanding the dataset, reducing the number of required frames, and improving recognition performance across different participants.
