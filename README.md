Project - Multiclass Fish Image Classification

## Model Output
![Fish Classification Result](Data Science/Scikit Learn/ML Models/Multiclass Fish Image Classification/Project Images/Screenshot 2025-08-09 235145.png)
![Fish Classification Result](Data Science/Scikit Learn/ML Models/Multiclass Fish Image Classification/Project Images/Screenshot 2025-08-09 235238.png)

Project Images:- https://drive.google.com/drive/u/1/folders/1nnAd-1TW6q9xVNqZziP4L5YevkddhlS-

Summary:-
This project focuses on developing a machine learning model to accurately classify fish images into multiple species categories. The goal was to assist in automated fish species identification, which can be useful for marine research, fisheries management, and ecological monitoring.

The dataset consisted of labeled images of various fish species. Data preprocessing involved resizing images, normalization, and augmentation techniques such as rotation, flipping, and zooming to improve model generalization. An Exploratory Data Analysis (EDA) was conducted to understand class distribution, identify potential imbalances, and visualize sample images from each category.

A Convolutional Neural Network (CNN) architecture was implemented using TensorFlow/Keras for feature extraction and classification. The model was trained and validated using an 80-20 split, with categorical cross-entropy as the loss function and Adam optimizer for training. Early stopping and learning rate scheduling were used to prevent overfitting and enhance convergence.

The final model achieved high classification accuracy on the test set, demonstrating strong capability in distinguishing between different fish species. The project not only highlights the effectiveness of deep learning in visual recognition tasks but also provides a scalable approach for real-world aquatic species monitoring applications.

Technologies Used: Python, TensorFlow/Keras, Matplotlib, NumPy, Pandas



Dataset-- https://drive.google.com/drive/folders/1iKdOs4slf3XvNWkeSfsszhPRggfJ2qEd


Folder Structure:
Multiclass Fish Image Classification:
                           test
                           train
                           valid
                           app.py
                           Fish Classification.ipynb
                           multiclass_fish_image_model.h5(Generated after Running the program)


