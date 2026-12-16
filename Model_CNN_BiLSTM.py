from keras import Sequential
import numpy as np
from keras.layers import (Conv2D, MaxPooling2D, Flatten, Dense,
                          Dropout, Reshape, Bidirectional, LSTM)
from Classificaltion_Evaluation import ClassificationEvaluation


def Model_CNN_BiLSTM(train_data, train_target, test_data, test_target, ACT):
    IMG_SIZE = 28
    Train_X = np.zeros((train_data.shape[0], IMG_SIZE, IMG_SIZE, 1))
    for i in range(train_data.shape[0]):
        temp = np.resize(train_data[i], (IMG_SIZE * IMG_SIZE, 1))
        Train_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 1))

    Test_X = np.zeros((test_data.shape[0], IMG_SIZE, IMG_SIZE, 1))
    for i in range(test_data.shape[0]):
        temp = np.resize(test_data[i], (IMG_SIZE * IMG_SIZE, 1))
        Test_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 1))

    X_train = Train_X.astype('float32') / 255
    X_test = Test_X.astype('float32') / 255

    # MODEL
    model = Sequential()

    # CNN Feature Extraction
    model.add(Conv2D(32, (3, 3), activation='relu',
                     input_shape=(28, 28, 1)))
    model.add(MaxPooling2D((2, 2)))

    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2, 2)))

    # Convert CNN output → sequence for LSTM
    model.add(Reshape((-1, 64)))  # automatic time steps

    # BiLSTM Layer
    model.add(Bidirectional(LSTM(50, activation='tanh')))

    # Classification
    model.add(Dense(128, activation=Act))
    model.add(Dropout(0.5))
    model.add(Dense(train_target.shape[1], activation='softmax'))

    # Compile
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # Train
    model.fit(X_train, train_target,epochs=15,batch_size=64, validation_split=0.1)

    # Predict
    pred = model.predict(X_test)

    # Thresholding (same as your CNN)
    min_val = np.min(pred)
    max_val = np.max(pred)
    avg = (min_val + max_val) / 2

    pred[pred >= avg] = 1
    pred[pred < avg] = 0
    # Evaluation
    Eval = ClassificationEvaluation(test_target, pred)
    return Eval
