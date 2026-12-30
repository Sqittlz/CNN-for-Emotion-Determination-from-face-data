# CNN-for-Emotion-Determination-from-face-data
## Using FER-2013 dataset
Uses a CNN and a large sample of faces with the range of 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral.
The data was obtained from FER-2013 for the purpose of training a CNN to determine emotion from face alone. Then taken a step further so the CNN would take a user input and use training to determine person's emotional state. 
- Note: A face showing a smile doesn't prove what someone feels, and accuracy can differ across groups of people. This project is not meant to monitor the workplace or schools.
Test Accuracy: 0.698    Balanced Accuracy: 0.684
### Download the CUDA build of PyTorch before training to save time
Make sure to change directory to the folder that contains the 2 .py files and the data file from FER-2013. When using predict, put JPG or PNG in file with the .py files and call via "python predict.py ?????.jpg(or png)"
