# ECG Anomaly Detection

A machine learning model that detects anomalous ECG signals using an autoencoder, with results visualised in Matplotlib and Seaborn.

> **Scope:** exploratory signal analysis on a public dataset. This is a learning project, not a clinical or real-time diagnostic tool. It is based on this [tutorial](https://www.tensorflow.org/tutorials/generative/autoencoder?hl=en).

## Overview

An autoencoder is trained only on *normal* ECG heartbeats, so it learns to reconstruct normal signals well. When it receives an abnormal signal, it reconstructs it poorly, resulting in a high reconstruction error which flags the reading as anomalous.

## Data

This project uses the a simplified version of the [ECG5000 dataset](https://www.timeseriesclassification.com/description.php?Dataset=ECG5000).

The dataset is not included in this repository. Please download it directly from the url specified below. All rights and licensing remain with the original publisher.

- **Source:** ![Simplified dataset](http://storage.googleapis.com/download.tensorflow.org/data/ecg.csv)
- **Size:** 4,997 ECG recordings, each with 140 time points
- **Labels:** 1 = normal, 0 = abnormal
- **Split:** 80% train / 20% test (1,000 test samples), `random_state=21`
- **Pre-processing:** min-max normalisation to [0, 1], using the training set's minimum and maximum

## Approach

1. **Separate the training data** into normal and abnormal readings; the autoencoder trains on normal readings only.
2. **Model:** fully connected autoencoder in TensorFlow/Keras.
   - Encoder: Dense 32 → 16 → 8 (ReLU)
   - Decoder: Dense 16 → 32 → 140 (ReLU, sigmoid output)
   - Adam optimiser, mean squared error loss, batch size 512, 10 epochs
3. **Threshold:** the mean plus one standard deviation of the reconstruction error (mean absolute error) on the normal training data.
4. **Detection:** a signal whose reconstruction error is above the threshold is flagged as abnormal.

## Results

Threshold: **0.0376**. Evaluated on the 1,000-sample test set:

| Metric    | Value |
|-----------|-------|
| Accuracy  | 93.9% |
| Precision | 99.2% |
| Recall    | 89.9% |

Precision and recall are calculated with *normal* as the positive class (label 1). Precision is therefore the proportion of signals predicted normal that really are normal, and recall is the proportion of normal signals correctly accepted.

Training loss fell from 0.0069 to 0.0018 over 10 epochs, with validation loss ending at 0.0037.

![`Normal vs abnormal ECG`](images/normal_vs_abnormal_ECG.jpg)

![`Normal vs abnormal reconstruction error`](images/normal_vs_abnormal_reconstruction_loss.jpg)


## Getting started

```bash
git clone [repo URL]
cd [repo name]
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
curl -fL -o ecg.csv http://storage.googleapis.com/download.tensorflow.org/data/ecg.csv
jupyter notebook ecg_anomaly_detector.ipynb
```

The notebook expects `ecg.csv` in the same folder as the notebook. 

**Main libraries:** TensorFlow/Keras, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn.

## Limitations

- Trained and evaluated offline on a single dataset; results may not generalise to other devices, patients or noise conditions.
- The threshold (mean + 1 standard deviation) is a simple heuristic; changing it trades precision against recall.
- The test set is also used as validation data during training, so the reported scores are slightly optimistic.
- Performance on the abnormal class (how many abnormal signals are caught) is not reported separately.
- Not validated clinically and not intended for medical use.

## Possible next steps

- Report abnormal-class recall and F1, plus a ROC or precision-recall curve.
- Use a separate validation set and tune the threshold on it.
- Try a 1D convolutional or LSTM autoencoder and compare with this baseline.

## Licence

© 2026 Swee Hing Lee (All rights reserved)

This repository is publicly viewable for portfolio and evaluation purposes only; it is not open source.
