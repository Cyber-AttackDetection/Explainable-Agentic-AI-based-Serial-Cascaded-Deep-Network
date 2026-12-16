import pandas as pd
from Model_CNN_BiLSTM import Model_CNN_BiLSTM
from Model_EAAI_SCN import Model_EAAI_SCN
from Model_FFNN_LSTM import Model_FFNN_LSTM
from Model_LSTM import Model_LSTM
from Model_MLP import Model_MLP
from Plot_Results import *

No_of_Dataset = 3

#  Read the dataset 1
an = 0
if an == 1:
    Dataset = './Dataset/Dataset_1/APA-DDoS-Dataset/APA-DDoS-Dataset.csv'
    Data = pd.read_csv(Dataset)
    Data.drop(['frame.time', 'ip.src', 'ip.dst'], inplace=True, axis=1)
    data_1 = np.asarray(Data)
    data1 = data_1[:, :-1]

    tar = data_1[:, -1]
    Uni, counts = np.unique(tar, return_counts=True)
    uni = np.asarray(Uni)
    Target_1 = np.zeros((tar.shape[0], len(uni))).astype('int')
    for j in range(len(uni)):
        ind = np.where(tar == uni[j])
        Target_1[ind, j] = 1
    np.save('Data_1.npy', data1)  # Save the Dataset_1
    np.save('Target_1.npy', Target_1)  # Save the Target_1

# Read the dataset 2
an = 0
if an == 1:
    Dataset = './Dataset/Dataset_2/wustl-scada-2018.csv'
    Data = pd.read_csv(Dataset)
    data_1 = np.asarray(Data)
    data1 = data_1[:, :-1][:500000, :]
    tar = data_1[:, -1][:500000]
    Uni, counts = np.unique(tar, return_counts=True)
    uni = np.asarray(Uni)
    Target_1 = np.zeros((tar.shape[0], len(uni))).astype('int')
    for j in range(len(uni)):
        ind = np.where(tar == uni[j])
        Target_1[ind, j] = 1
    np.save('Data_2.npy', data1)  # Save the Dataset_2
    np.save('Target_2.npy', Target_1)  # Save the Target_2

# Read the dataset 3
an = 0
if an == 1:
    Dataset = './Dataset/Dataset_3/kddcup99_csv.csv'
    Data = pd.read_csv(Dataset)
    Data.drop(['protocol_type', 'service', 'flag'], inplace=True, axis=1)
    data_1 = np.asarray(Data)
    data1 = data_1[:, :-1]
    tar = data_1[:, -1]
    Uni, counts = np.unique(tar, return_counts=True)
    uni = np.asarray(Uni)
    Target_1 = np.zeros((tar.shape[0], len(uni))).astype('int')
    for j in range(len(uni)):
        ind = np.where(tar == uni[j])
        Target_1[ind, j] = 1
    np.save('Data_3.npy', data1)  # Save the Dataset_3
    np.save('Target_3.npy', Target_1)  # Save the Target_3


# Classification
an = 0
if an == 1:
    EV = []
    for l in range(No_of_Dataset):
        Data = np.load('Data_' + str(l + 1) + '.npy', allow_pickle=True)  # Load the Images
        Target = np.load('Target_' + str(l + 1) + '.npy', allow_pickle=True)  # Load the Target
        sol = np.load('BestSol.npy', allow_pickle=True)[l][4, :]
        Eval = []
        Act = ['Linear', 'ReLU', 'Tanh', 'Sigmoid', 'Softmax']
        for m in range(len(Act)):
            per = round(Data.shape[0] * 0.75)
            EVAL = np.zeros((5, 25))
            train_data = Data[:per, :]
            train_target = Target[:per, :]
            test_data = Data[per:, :]
            test_target = Target[per:, :]
            EVAL[0, :] = Model_MLP(train_data, train_target, test_data, test_target, m)
            EVAL[1, :] = Model_CNN_BiLSTM(train_data, train_target, test_data, test_target, m)
            EVAL[2, :] = Model_FFNN_LSTM(train_data, train_target, test_data, test_target, m)
            EVAL[3, :] = Model_LSTM(train_data, train_target, test_data, test_target, m)
            EVAL[4, :] = Model_EAAI_SCN(train_data, train_target, test_data, test_target, m)
            Eval.append(EVAL)
        EV.append(Eval)
    np.save('Eval_All_ACT.npy', EV)

ROC_curve()
Plot_table()
Plot_Results()
Plot_Results_PROPOSED()

