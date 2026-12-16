from keras import Sequential
import numpy as np
from keras.layers import Dense, LSTM, Reshape, Dropout

from Classificaltion_Evaluation import ClassificationEvaluation


def Model_FFNN_LSTM(train_data, train_target, test_data, test_target, ACT):

    print("FFNN + LSTM Model")

    Train_X = train_data.astype('float32') / 255
    Test_X = test_data.astype('float32') / 255

    # Ensure 2D input for FFNN
    Train_X = Train_X.reshape(Train_X.shape[0], -1)
    Test_X = Test_X.reshape(Test_X.shape[0], -1)

    input_dim = Train_X.shape[1]

    model = Sequential()

    # FFNN Feature Learning
    model.add(Dense(128, activation='relu', input_shape=(input_dim,)))
    model.add(Dense(128, activation='relu'))

    # Convert FFNN output → sequence for LSTM
    model.add(Reshape((1, 128)))

    # LSTM Layer
    model.add(LSTM(50, activation=ACT))

    # Output Layer
    if train_target.shape[1] > 1:   # multi-class
        model.add(Dense(train_target.shape[1], activation='softmax'))
        loss_fn = 'categorical_crossentropy'
    else:                           # binary
        model.add(Dense(1, activation='sigmoid'))
        loss_fn = 'binary_crossentropy'

    model.compile(optimizer='adam',
                  loss=loss_fn,
                  metrics=['accuracy'])

    # Train
    model.fit(Train_X, train_target,
              epochs=20,
              batch_size=64,
              validation_split=0.1)

    # Predict
    pred = model.predict(Test_X)

    # Thresholding (same style as your LSTM)
    pred = np.asarray(pred)
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0

    # Evaluation
    Eval = ClassificationEvaluation(test_target, pred)
    return Eval
