from keras import Input, Model
from keras.src.layers import Multiply, GlobalAveragePooling1D, Add, MultiHeadAttention
from keras_layer_normalization import LayerNormalization
from tensorflow.keras.layers import *
import numpy as np
from Classificaltion_Evaluation import ClassificationEvaluation


# 1. CONDITIONAL AUTOFORMER BLOCK
def ConditionalAutoformer_block(x, condition,
                                d_model=64,
                                num_heads=4,
                                ff_dim=128):
    # condition embedding
    cond = Dense(x.shape[-1])(condition)
    cond = tf.expand_dims(cond, 1)

    x = Add()([x, cond])

    # multi-head attention
    attn = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model
    )(x, x)

    x = LayerNormalization()(Add()([x, attn]))

    # feed forward
    ffn = Dense(ff_dim, activation="relu")(x)
    ffn = Dense(d_model)(ffn)

    x = LayerNormalization()(Add()([x, ffn]))

    return x


# 2. GRAPH SPARSE ATTENTION BLOCK
def GraphSparseAttention_block(x, units=64):
    Q = Dense(units)(x)
    K = Dense(units)(x)
    V = Dense(units)(x)

    scores = tf.matmul(Q, K, transpose_b=True)
    scores = scores / tf.math.sqrt(tf.cast(K.shape[-1], tf.float32))

    # top-k sparse attention
    k = tf.maximum(1, tf.shape(scores)[-1] // 4)
    values, indices = tf.math.top_k(scores, k=k)

    mask = tf.reduce_sum(
        tf.one_hot(indices, depth=tf.shape(scores)[-1]),
        axis=-2
    )

    sparse_scores = scores * mask
    weights = tf.nn.softmax(sparse_scores)

    return tf.matmul(weights, V)


# 3. EXPLAINABLE AGENT BLOCK
def ExplainableAgent_block(x):
    importance = Dense(1, activation="sigmoid")(x)
    explained = Multiply()([x, importance])

    return explained, importance


# 4. MODEL ARCHITECTURE
def build_EAAI_SCN(input_shape, condition_dim, num_classes):
    input_data = Input(shape=input_shape)
    condition = Input(shape=(condition_dim,))

    # Conditional Autoformer
    ca_features = ConditionalAutoformer_block(input_data, condition)

    # Graph Sparse Attention
    gsa_features = GraphSparseAttention_block(ca_features)

    # Global pooling
    pooled = GlobalAveragePooling1D()(gsa_features)

    # Explainable Agent
    explained_features, importance = ExplainableAgent_block(pooled)

    # prediction
    output = Dense(num_classes, activation="softmax")(explained_features)

    model = Model(
        inputs=[input_data, condition],
        outputs=[output, importance])

    model.compile(
        optimizer="adam",
        loss=["categorical_crossentropy", "mse"],
        metrics=["accuracy"])

    return model


def Model_EAAI_SCN(trainX, train_cond, trainY, testX, test_cond):
    print("Explainable Agentic AI Serial Cascaded Network")

    input_shape = (trainX.shape[1], trainX.shape[2])
    condition_dim = train_cond.shape[1]
    num_classes = trainY.shape[1]

    model = build_EAAI_SCN(input_shape, condition_dim, num_classes)

    model.fit(
        [trainX, train_cond],
        [trainY, np.zeros((trainX.shape[0], 1))],
        epochs=20,
        batch_size=32,
        verbose=1
    )

    pred, explanation = model.predict([testX, test_cond])
    min = np.min(pred)
    max = np.max(pred)
    avg = (min + max) / 2
    pred[pred >= avg] = 1
    pred[pred < avg] = 0

    Eval = ClassificationEvaluation(train_cond, pred)
    return Eval

