import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from utils.config import (
    IMG_HEIGHT,
    IMG_WIDTH,
    IMG_CHANNELS,
    LEARNING_RATE,
    CONTRASTIVE_MARGIN,
    SIAMESE_MODEL_PATH,
)


@keras.utils.register_keras_serializable(package="SignatureAnalyzer")
class EuclideanDistance(layers.Layer):
    """
    Do 128-D embedding vectors ke darmiyan Euclidean Distance calculate karne wali
    custom serializable layer.
    """

    def call(self, inputs):
        emb_a, emb_b = inputs
        sum_sq = tf.reduce_sum(tf.square(emb_a - emb_b), axis=1, keepdims=True)
        return tf.sqrt(tf.maximum(sum_sq, 1e-7))

    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], 1)


@keras.utils.register_keras_serializable(package="SignatureAnalyzer")
class L2Normalize(layers.Layer):
    """Embedding vector ki length ko 1.0 par normalize karta hai."""

    def call(self, inputs):
        return tf.math.l2_normalize(inputs, axis=1)

    def compute_output_shape(self, input_shape):
        return input_shape


@keras.utils.register_keras_serializable(package="SignatureAnalyzer")
def contrastive_loss(y_true, y_pred):
    """
    Contrastive Loss Function:
    - y_true = 1.0 (Genuine Pair) -> Distance ko 0 ke qareeb lata hai
    - y_true = 0.0 (Forged Pair)  -> Distance ko CONTRASTIVE_MARGIN (1.0) se door dhakelta hai
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    sq_pred = tf.square(y_pred)
    margin_sq = tf.square(tf.maximum(CONTRASTIVE_MARGIN - y_pred, 0.0))
    return tf.reduce_mean(0.5 * (y_true * sq_pred + (1.0 - y_true) * margin_sq))


def build_base_cnn(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)):
    """
    Shared CNN Backbone: Signature image se 128-D handwriting style embedding nikalta hai.
    """
    inputs = layers.Input(shape=input_shape, name="signature_input")

    # Block 1: Basic edges aur ink thickness
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Block 2: Curves, loops aur slant patterns
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Block 3: High-level signature structure
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Global pooling + Dense 128-D normalized embedding
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu", name="embedding_dense")(x)
    x = layers.Dropout(0.2)(x)
    embeddings = L2Normalize(name="l2_embedding")(x)

    return Model(inputs=inputs, outputs=embeddings, name="Shared_CNN_Backbone")


def build_siamese_model():
    """
    Complete Twin Siamese Network banata aur compile karta hai.
    """
    input_shape = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
    base_cnn = build_base_cnn(input_shape)

    input_a = layers.Input(shape=input_shape, name="reference_signature")
    input_b = layers.Input(shape=input_shape, name="questioned_signature")

    # Dono inputs ko aik hi shared CNN backbone se guzarein
    emb_a = base_cnn(input_a)
    emb_b = base_cnn(input_b)

    # Dono embeddings ke darmiyan Euclidean Distance nikalen
    distance = EuclideanDistance(name="euclidean_distance")([emb_a, emb_b])

    siamese_net = Model(
        inputs=[input_a, input_b],
        outputs=distance,
        name="Siamese_Signature_Verifier",
    )

    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    siamese_net.compile(optimizer=optimizer, loss=contrastive_loss)
    return siamese_net


def load_trained_siamese_model(model_path=SIAMESE_MODEL_PATH):
    """Disk se saved Siamese model load karta hai."""
    return keras.models.load_model(model_path)


def predict_siamese_pair(tensor_a, tensor_b, model=None):
    """
    Do preprocessed (128, 256, 1) signature tensors ke liye:
    1. Similarity Score (0.0 se 1.0 tak -> UI & Threshold ke liye)
    2. Raw Euclidean Distance
    return karta hai.
    """
    if model is None:
        model = load_trained_siamese_model()

    batch_a = np.expand_dims(tensor_a, axis=0)
    batch_b = np.expand_dims(tensor_b, axis=0)

    distance = float(model.predict([batch_a, batch_b], verbose=0)[0][0])
    # Distance ko smooth 0.0 - 1.0 similarity score mein convert karein (Distance 0 -> Similarity 1.0)
    similarity_score = float(np.exp(-distance))
    return similarity_score, distance