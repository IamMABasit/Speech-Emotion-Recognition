# 🎙️ Speech Emotion Recognition Using Deep Learning

### Emotion Classification from Speech Using Convolutional Neural Networks (CNNs)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-Neural%20Networks-red?logo=keras)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Audio%20Classification-green)

---

## 📌 Project Overview

**Speech Emotion Recognition (SER)** is a deep learning application that focuses on identifying human emotions through speech signals.

Human speech contains valuable emotional information beyond spoken words. Characteristics such as pitch, tone, intensity, rhythm, and frequency patterns can provide insights into a speaker's emotional state.

This project explores the application of **Convolutional Neural Networks (CNNs)** to speech emotion classification using four publicly available emotional speech datasets:

- **RAVDESS** — Ryerson Audio-Visual Database of Emotional Speech and Song
- **CREMA-D** — Crowd-sourced Emotional Multimodal Actors Dataset
- **TESS** — Toronto Emotional Speech Set
- **SAVEE** — Surrey Audio-Visual Expressed Emotion Database

The project covers the machine learning workflow, including audio preprocessing, feature extraction, model development, training, and performance evaluation.

The primary objective is to investigate how deep learning techniques can recognize emotional patterns in speech across different speakers and datasets.

---

## 🎯 Project Objectives

The key objectives of this project are:

- Develop a deep learning approach for automatic speech emotion recognition.
- Explore emotional speech patterns using multiple publicly available datasets.
- Apply audio preprocessing and feature extraction techniques.
- Design and train a Convolutional Neural Network for emotion classification.
- Evaluate model performance on emotional speech data.
- Investigate the challenges of recognizing emotions across different speakers and recording conditions.

---

## 📊 Datasets

Four publicly available emotional speech datasets were used in this project.

### 1. RAVDESS

**Ryerson Audio-Visual Database of Emotional Speech and Song**

RAVDESS contains emotional speech recordings performed by professional actors.

The speech dataset includes eight emotional categories:

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

**Dataset:** https://zenodo.org/records/1188976

### 2. CREMA-D

**Crowd-sourced Emotional Multimodal Actors Dataset**

CREMA-D contains emotional speech recordings produced by actors from diverse demographic backgrounds.

The dataset includes six emotional categories:

- Anger
- Disgust
- Fear
- Happy
- Neutral
- Sad

**Dataset:** https://github.com/CheyneyComputerScience/CREMA-D

### 3. TESS

**Toronto Emotional Speech Set**

TESS contains recordings of spoken English words produced by two female speakers expressing different emotions.

The dataset includes seven emotional categories:

- Anger
- Disgust
- Fear
- Happiness
- Pleasant Surprise
- Sadness
- Neutral

**Dataset:** https://tspace.library.utoronto.ca/handle/1807/24487

### 4. SAVEE

**Surrey Audio-Visual Expressed Emotion Database**

SAVEE contains emotional speech recordings from four male speakers.

The dataset includes seven emotional categories:

- Anger
- Disgust
- Fear
- Happiness
- Neutral
- Sadness
- Surprise

**Dataset:** http://kahlan.eps.surrey.ac.uk/savee/

### Why Multiple Datasets?

Using multiple datasets allows the project to explore emotional speech recognition across different:

- Speakers
- Emotional categories
- Recording environments
- Speech characteristics
- Dataset distributions

**Note:** Emotional categories are not identical across all four datasets. Label mapping and dataset-specific preprocessing should be considered when combining recordings.

---

## 🧠 Methodology

The project follows a deep learning workflow consisting of data preparation, audio processing, feature extraction, CNN-based classification, and model evaluation.

### Workflow

```text
              Speech Audio Datasets
                       |
                       v
              Audio Data Loading
                       |
                       v
              Data Preprocessing
                       |
                       v
              Feature Extraction
                       |
                       v
              Feature Preparation
                       |
                       v
          Convolutional Neural Network
                       |
                       v
                Model Training
                       |
                       v
             Emotion Classification
                       |
                       v
             Performance Evaluation
```

### 1. Data Collection

Speech recordings were collected from the following datasets:

- RAVDESS
- CREMA-D
- TESS
- SAVEE

These datasets provide emotional speech samples for training and evaluating emotion recognition models.

### 2. Audio Preprocessing

Audio preprocessing prepares speech recordings for machine learning.

Common preprocessing operations in speech emotion recognition include:

- Loading audio recordings
- Standardizing sampling rates
- Handling differences in recording duration
- Preparing audio signals for feature extraction
- Converting emotional labels into numerical representations

The exact preprocessing implementation can be examined in the project notebook.

### 3. Feature Extraction

Audio feature extraction transforms speech signals into representations that machine learning algorithms can process.

Relevant acoustic representations in speech emotion recognition include:

**Mel-Frequency Cepstral Coefficients (MFCCs)**

MFCCs represent spectral characteristics of speech and are widely used in speech processing.

**Mel Spectrograms**

Mel spectrograms represent the distribution of speech frequencies over time using the Mel frequency scale.

**Chroma Features**

Chroma features describe the distribution of energy across pitch classes.

**Spectral Features**

Spectral characteristics provide information about the frequency distribution and acoustic properties of speech.

These are commonly used approaches in speech emotion recognition. Refer to the notebook for the specific features implemented in this project.

### 4. Deep Learning Model

The project compares three models on the same features: a small 1D CNN (4 convolutional layers), a longer 1D CNN (5 convolutional layers with a deeper dense stack) and a 3-layer LSTM.

CNNs are suitable for learning patterns from structured representations of audio signals.

Convolutional layers help the model identify meaningful patterns that may correspond to emotional characteristics in speech.

The overall classification process can be represented as:

```text
             Audio Features
                   |
                   v
          CNN Feature Learning
                   |
                   v
        Learned Representations
                   |
                   v
          Emotion Classification
                   |
                   v
           Predicted Emotion
```

The CNN learns discriminative representations from the prepared speech features to support multiclass emotion classification.

For the complete implementation, refer to the Jupyter notebook included in this repository.

### 5. Model Training

The model training process involves:

1. Preparing the extracted speech features.
2. Encoding emotional labels.
3. Organizing data for model development and evaluation.
4. Training the CNN on the prepared data.
5. Monitoring model performance.
6. Evaluating emotion classification results.

### 6. Model Evaluation

Model evaluation is essential for determining the effectiveness of speech emotion recognition.

Important evaluation measures include:

| Metric | Description |
|--------|-------------|
| Accuracy | Percentage of correctly classified speech samples |
| Precision | Proportion of predicted samples for a class that are correct |
| Recall | Proportion of actual samples from a class correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| Confusion Matrix | Visualization of correct predictions and misclassifications |

Evaluation should also consider class imbalance, differences between datasets, and speaker-related variation.

---

## 🛠️ Technologies Used

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Audio Processing | Librosa |
| Development Environment | Jupyter Notebook |
| Model Architecture | Convolutional Neural Networks (CNNs) |

---

## 📂 Repository Structure

```text
Speech-Emotion-Recognition/
│
├── README.md
├── requirements.txt
│
└── Speech Emotion Recognition.ipynb
```

### File Description

**Speech Emotion Recognition.ipynb**

The main Jupyter notebook containing the speech emotion recognition workflow, including data processing, model development, training, and evaluation.

**README.md**

Project documentation describing the objectives, datasets, methodology, technologies, and execution instructions.

---

## 🚀 Getting Started

### Prerequisites

Ensure that Python 3.10 or a compatible Python environment is installed.

You can check your Python version using:

```bash
python --version
```

### 1. Clone the Repository

```bash
git clone https://github.com/IamMABasit/Speech-Emotion-Recognition.git
```

### 2. Navigate to the Project Directory

```bash
cd Speech-Emotion-Recognition
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the Datasets

Download the required emotional speech datasets from their official sources and put them in one folder like this:

```text
DATA_DIR/
├── RAVDESS/audio_speech_actors_01-24/Actor_01 ... Actor_24
├── CREMA-D/AudioWAV/
├── TESS Toronto emotional speech set data/TESS Toronto emotional speech set data/
└── SAVEE/ALL/
```

By default `DATA_DIR` is the folder the notebook runs from. Change `DATA_DIR` in the second code cell if your datasets are elsewhere. The cell prints `OK` or `MISSING` for each dataset.

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Speech Emotion Recognition.ipynb
```

Execute the notebook cells in the appropriate order.

---

## 📈 Results and Evaluation

The project implements and evaluates a CNN-based approach to speech emotion recognition using multiple emotional speech datasets.

The experimental workflow focuses on understanding the effectiveness of deep learning for identifying emotional patterns in audio recordings.

### Evaluation setup

- **Speaker-independent split:** about 70% of speakers are used for training, 15% for validation and 15% for testing. No speaker appears in more than one set.
- **Augmentation for training only:** the noisy and stretched/pitch-shifted copies are used only in training. Validation and test use the original recordings.
- **Separate validation set** for early stopping and the learning-rate schedule. The test set is used once, at the end.

### Data cleaning and features

- Each clip is trimmed of silence, cut to at most 3 seconds and peak-normalised, so recording volume doesn't reveal the dataset.
- Two known bad CREMA-D files are dropped (`1076_MTI_SAD_XX`, `1064_IEO_DIS_MD`).
- "calm" (RAVDESS only) is merged into "neutral" by default (`MERGE_CALM_INTO_NEUTRAL`), giving 7 classes. Class weights balance the smaller classes.
- 235 features per clip: ZCR, RMS, spectral centroid/bandwidth/rolloff, pitch (F0), 20 MFCCs and their deltas, 64-band log-mel (dB), each as mean and standard deviation over time, plus 12 chroma means.
- Augmentation (training only) uses random noise, random time-stretch (0.85-1.15) and random pitch shift (-2 to +2 semitones).
- Four models are compared: a dense network, a small and a long 1D CNN, and an LSTM. Accuracy is also reported per dataset.

### Earlier results (before the speaker split)

The first version of the notebook split the data at random *after* augmentation. Copies of the same clip and the same speakers ended up in both train and test, so these numbers are optimistic:

| Model | Train accuracy | Test accuracy |
|-------|----------------|---------------|
| Small 1D CNN (4 conv layers) | 88% | 60.7% |
| Long 1D CNN (5 conv layers + dense stack) | 71% | 61.0% |
| 3-layer LSTM | 49% | 49.2% |

Re-run the notebook to get the speaker-independent results. They are expected to be lower, but they show how the model does on voices it has never heard.

---

## 💡 Applications

Speech Emotion Recognition has potential applications in several domains.

### Human-Computer Interaction

Developing interactive systems that can adapt their responses based on a user's emotional state.

### Virtual Assistants

Supporting emotion-aware conversational interfaces and intelligent assistants.

### Customer Experience Analytics

Analyzing emotional characteristics in customer interactions to support service quality assessment.

### Healthcare Research

Investigating emotional speech characteristics as part of broader research into mental health and affective computing.

### Educational Technology

Exploring emotion-aware learning environments that adapt to student engagement.

### Affective Computing

Supporting research into computational systems capable of recognizing and responding to human emotional expressions.

---

## ⚠️ Challenges and Limitations

Speech emotion recognition presents several important challenges.

**1. Speaker Variability**

Different speakers express emotions differently due to variations in pitch, accent, speaking style, and vocal characteristics.

**2. Dataset Differences**

Recording quality, emotional categories, and speech conditions vary across datasets.

**3. Emotion Ambiguity**

Emotions are complex and may not always be reliably identified from speech alone.

**4. Class Imbalance**

Unequal numbers of recordings across emotional categories can affect model learning and evaluation.

**5. Generalization**

Models trained on acted emotional speech may not perform equally well on spontaneous speech recorded in real-world environments.

---

## 🔮 Future Improvements

Potential future developments include:

- Investigating transformer-based architectures for speech emotion recognition.
- Exploring pretrained speech models such as wav2vec 2.0 and HuBERT.
- Improving generalization through cross-dataset evaluation.
- Experimenting with data augmentation techniques.
- Investigating speaker-independent evaluation strategies.
- Performing hyperparameter optimization.
- Developing a real-time speech emotion recognition interface.
- Exploring multimodal emotion recognition by combining speech with additional physiological or visual signals.

---

## 👨‍💻 Author

**Muhammad Abdul Basit**

Software Engineering Postgraduate | Data Scientist | Machine Learning & Deep Learning

Research interests include:

- Machine Learning and Deep Learning
- Speech Emotion Recognition
- Affective Computing
- Natural Language Processing
- Multimodal Emotion Recognition
- Data Science and Data Engineering

**GitHub:** [IamMABasit](https://github.com/IamMABasit)

---

## ⭐ Support

If you find this project useful, consider giving the repository a star.

Contributions, suggestions, and discussions related to speech emotion recognition and deep learning are welcome.
