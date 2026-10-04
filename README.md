# Parkinson's Disease Forecasting via Multimodal Machine Learning

## Project Overview
This project develops a machine learning system capable of forecasting near-term Parkinson's disease fluctuations (specifically, the transition into an "OFF" or worsened state). Using the COPS-X dataset, the system processes longitudinal wearable sensor signals (100 Hz 3D accelerometry), symptom diaries, and medication logs to predict a patient's symptom severity 60 minutes into the future.

## Clinical Motivation
Parkinson's disease treatment relies heavily on Levodopa, which has a narrow therapeutic window. As the disease progresses, patients experience unpredictable "wearing-off" periods where symptoms rapidly return. By forecasting these states, we aim to provide an objective, automated early-warning system based on biomechanical and pharmacological markers.

## Architecture & Data Engineering
Processing 55 GB of continuous, high-frequency sensor data locally required a highly optimized pipeline to prevent storage and memory saturation. 
*   **The "Breathing" Pipeline:** A custom batch-processing script sequentially unzips patient records into a temporary directory, extracts the necessary spectral and variance features, appends them to a compressed `.parquet` matrix, and purges the temporary files.
*   **Target Alignment:** Raw 100 Hz accelerometer data is windowed and aligned with hourly patient-reported symptom diaries.

## Feature Engineering
The model utilizes a multimodal feature arsenal to capture the full clinical picture:
1.  **Biomechanical Variance:** 3D standard deviation (`X_std`, `Y_std`, `Z_std`) and overall movement magnitude.
2.  **Spectral Tremor Energy:** Fast Fourier Transform (FFT) isolates the 3.5–7.5 Hz frequency band to distinguish pathological resting tremors from standard voluntary movement.
3.  **Pharmacological Dynamics:** A rolling temporal tracker calculates hours elapsed since the last medication dose.
4.  **Current State:** The patient's most recent Kinesia score acts as the baseline trajectory anchor.

## Methodology: Preventing Data Leakage
A critical flaw in medical ML is patient-level data leakage, where a model memorizes an individual's unique physiological signature rather than learning disease progression. To ensure real-world generalization, this project utilizes **GroupKFold Cross-Validation**. The 66-patient dataset is strictly partitioned so that the Random Forest model is exclusively evaluated on patients it has never seen during training.

## Key Results
Evaluated on 6,595 distinct hourly windows across 66 disjoint patients, the forecasting system achieved:
*   **Average Patient-Disjoint Accuracy:** 84.4%
*   **Target Class (Worsening/OFF State) Recall:** 81%
*   **Target Class F1-Score:** 0.77

Feature importance analysis revealed that while current symptoms are the strongest anchor, the combination of 3D movement variance and isolated FFT tremor frequencies provides the critical objective signal required to forecast a near-term physiological decline.

## Repository Structure
*   `01_extract_labels.py` - Builds the master chronological target blueprint.
*   `07_final_batch_pipeline.py` - The memory-safe data engineering pipeline for 55 GB processing.
*   `09_final_model_evaluation.py` - Patient-disjoint Random Forest evaluation and metrics.
*   `processed_data/` - (Ignored in version control) Final compiled `.parquet` feature matrices.