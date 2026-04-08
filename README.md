Stress Detection from Audio using CNN
Overview

This project focuses on detecting stress from speech signals using machine learning and deep learning techniques. It processes audio input and uses a Convolutional Neural Network (CNN) to identify stress-related patterns in human voice.

Dataset

The model is trained using the RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset. Only voice-based samples are used to analyze speech characteristics associated with stress and emotions.

Approach
Audio signals are processed and converted into features using MFCC (Mel Frequency Cepstral Coefficients)
These features are used as input to a CNN model
The model learns patterns in speech that correlate with stress levels
Features
Audio-based stress detection
MFCC feature extraction
CNN-based classification
Works on pre-recorded speech samples
Tech Stack
Python
PyTorch
Librosa
NumPy
How to Run
Install dependencies
pip install -r requirements.txt
Run the project
python main.py
Results

The model is able to capture speech patterns and classify stress-related signals with reasonable performance. Results depend on dataset quality and preprocessing.

Future Improvements
Improve accuracy with larger datasets
Add real-time audio input
Combine with text-based stress detection
Deploy as a web application
Author

Arya Kedar
Sujit Kakade
Piyush Bande
