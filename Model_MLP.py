from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np
from Classificaltion_Evaluation import ClassificationEvaluation


def Model_MLP(train_data, train_target, test_data, test_target, Act):
    # Reshape data (if image / multi-dimensional input)
    train_data = train_data.reshape(train_data.shape[0], -1)
    test_data = test_data.reshape(test_data.shape[0], -1)
    # Normalize data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_data)
    X_test = scaler.transform(test_data)

    # MLP Classifier
    mlp = MLPClassifier(hidden_layer_sizes=(128,), activation=Act,
                        solver='adam',
                        max_iter=500,
                        random_state=42)

    # Train model
    mlp.fit(X_train, np.argmax(train_target, axis=1))

    # Prediction
    pred = mlp.predict(X_test)

    # Convert to one-hot encoding
    pred_one_hot = np.zeros_like(test_target)
    pred_one_hot[np.arange(len(pred)), pred] = 1

    # Evaluation
    Eval = ClassificationEvaluation(test_target, pred_one_hot)

    return Eval
