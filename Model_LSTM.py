from keras import Sequential
import numpy as np
from keras.layers import Dense
from keras.layers import LSTM
from Classificaltion_Evaluation import ClassificationEvaluation


def Model_LSTM(train_data, train_target, test_data, test_target, m):
    print('LSTM')
    print('Model LSTM')
    out = LSTM_train(train_data, train_target, test_data, test_target, m)
    pred = np.asarray(out)
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0
    Eval = ClassificationEvaluation(test_target,pred)
    return Eval


def LSTM_train(trainX, trainY, testX, testy, sol):
    IMG_SIZE = [1, 100]
    Train_Temp = np.zeros((trainX.shape[0], IMG_SIZE[0], IMG_SIZE[1]))
    for i in range(trainX.shape[0]):
        Train_Temp[i, :] = np.resize(trainX[i], (IMG_SIZE[0], IMG_SIZE[1]))
    Train_X = Train_Temp.reshape(Train_Temp.shape[0], IMG_SIZE[0], IMG_SIZE[1])

    Test_Temp = np.zeros((testy.shape[0], IMG_SIZE[0], IMG_SIZE[1]))
    for i in range(testy.shape[0]):
        Test_Temp[i, :] = np.resize(testy[i], (IMG_SIZE[0], IMG_SIZE[1]))
    Test_X = Test_Temp.reshape(Test_Temp.shape[0], IMG_SIZE[0], IMG_SIZE[1])
    Activation = ['linear', 'relu', 'tanh', 'sigmoid', 'softmax', 'leaky relu']
    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(Train_X.shape[1], Train_X.shape[-1])))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(Train_X, trainY, epochs=25, verbose=0)
    pred = model.predict(Test_X, verbose=0)
    return pred