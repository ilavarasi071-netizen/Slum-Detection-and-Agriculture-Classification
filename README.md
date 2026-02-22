Slum Detection using Google Earth Engine

In this project, I used Sentinel-2 surface reflectance imagery to analyze urban regions.
Cloud filtering and median compositing were applied to improve image quality and reduce noise.

Vegetation (NDVI) and built-up (NDBI) spectral indices were calculated.
The difference between these indices was used as a proxy indicator to estimate slum-prone areas.

The implementation was developed using the Google Earth Engine JavaScript API.

Agricultural Land Classification using Deep Learning

This project focuses on classifying agricultural and non-agricultural land using satellite imagery.
The EuroSAT dataset was used for training and evaluation.

Images were preprocessed and resized before training.
A MobileNetV2 transfer learning model was applied for binary classification.
Model performance was evaluated using accuracy, confusion matrix, and classification report.

The implementation was developed using TensorFlow and Python.

Technologies Used

Google Earth Engine
Sentinel-2 Satellite Data
TensorFlow and Keras
MobileNetV2
Python
Remote Sensing Indices (NDVI, NDBI)

How to Run

For Slum Detection (Google Earth Engine):

Open Google Earth Engine Code Editor.

Copy the contents of slum_detection_gee.js.

Paste the code into the editor.

Run the script to visualize slum likelihood areas.

For Agricultural Classification (Python):

Install required libraries: TensorFlow, TensorFlow Datasets, scikit-learn, matplotlib.

Run agriculture_classification.py in a Python environment.

The model will train and display evaluation metrics.
