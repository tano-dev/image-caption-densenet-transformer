import tensorflow as tf
from src.models.encoder import Encoder
from src.models.transformer import Decoder

class ImageCaptionModel(tf.keras.Model):
    """
    Image Caption model.
    """

    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

        self.final_layer = tf.keras.layers.Dense(decoder.embedding.input_dim)
    
    def call(self, inputs, training=False, returning_attention=False):
        img_tensor = inputs["image"]
        target_seq = inputs["input_ids"]

        enc_output = self.encoder(img_tensor, training = training)
        look_ahead_mask = self.create_combined_mask(target_seq)
        dec_output, attention_weights = self.decoder(
            target_seq, 
            enc_output, 
            training=training, 
            look_ahead_mask=look_ahead_mask, 
            padding_mask=None 
        )

        predictions = self.final_layer(dec_output)

        if returning_attention:
            return predictions, attention_weights
        return predictions

    def create_combined_mask(self, target_seq):
        seq_len = tf.shape(target_seq)[1]
        
        look_ahead_mask = tf.linalg.band_part(tf.ones((seq_len, seq_len)), -1, 0)

        padding_mask = tf.cast(tf.math.not_equal(target_seq, 0), tf.float32)
        padding_mask = padding_mask[:, tf.newaxis, tf.newaxis, :] 

        combined_mask = look_ahead_mask * padding_mask
        return tf.cast(combined_mask, tf.bool)

