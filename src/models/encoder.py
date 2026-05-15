import tensorflow as tf

class Encoder(tf.keras.Model):
    """
    Encoder using DenseNet121
    """
    def __init__(self, embed_dim = 512):
        super().__init__()
        cnn_model = tf.keras.applications.DenseNet121(
            include_top=False,
            weights="imagenet",
            input_shape=(224, 224, 3)
        )
        cnn_model.trainable = False

        self.feature_extractor = tf.keras.Model(inputs=cnn_model.input, outputs=cnn_model.output)
        self.feature_extractor.trainable=False
        self.fc = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(embed_dim),
                tf.keras.layers.ReLU()
            ]
        )
        self.dropout = tf.keras.layers.Dropout(0.1)
        self.layer_norm = tf.keras.layers.LayerNormalization()

    def call(self, x, training=False):
        # x: (batch, 224, 224, 3)
        features = self.feature_extractor(x)

        # Flatten
        features = tf.reshape(features, (tf.shape(features)[0], -1, features.shape[-1]))
        
        out = self.fc(features)
        out = self.dropout(out, training=training)
        out = self.layer_norm(out)
        return out
