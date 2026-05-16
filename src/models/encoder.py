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
        self.positional_embedding = tf.keras.layers.Embedding(49, embed_dim)

    def call(self, x, training=False):
        # x: (batch, 224, 224, 3)
        features = self.feature_extractor(x)

        # Flatten
        features = tf.reshape(features, (tf.shape(features)[0], -1, features.shape[-1]))
        
        out = self.fc(features)

        positions = tf.range(start=0, limit=49, delta=1)
        pos_emb = self.positional_embedding(positions)

        out = out + pos_emb
        out = self.dropout(out, training=training)
        out = self.layer_norm(out)
        return out
