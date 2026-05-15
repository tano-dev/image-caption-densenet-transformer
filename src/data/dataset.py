import tensorflow as tf
from src.data.tokenizer import VietnameseTokenizer

class KTVICDataset:
    def __init__(self, tokenizer: VietnameseTokenizer, batch_size: int=32, img_size: tuple[int, int]=(224, 224)):
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.img_size = img_size

    def load_and_preprocess_image(self, img_path):
        img = tf.io.read_file(img_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, self.img_size)
        img = tf.cast(img, tf.float32)
        
        img = tf.keras.applications.densenet.preprocess_input(img)
        return img
    
    def prepare_dataset(self, df):
        img_paths = df["image"].values
        captions = df["caption"].values

        tokenized = self.tokenizer(list(captions))
        token_ids = tokenized["input_ids"]
        attention_masks = tokenized["attention_mask"]

        decoder_inputs = token_ids[:, :-1]
        decoder_targets = token_ids[:, 1:]
        attention_masks = attention_masks[:, :-1]

        dataset = tf.data.Dataset.from_tensor_slices((img_paths, decoder_inputs, attention_masks, decoder_targets))

        dataset = dataset.map(
            lambda p, i, m, t: (
                {
                "image": self.load_and_preprocess_image(p),
                "input_ids":i,
                "attention_mask": m
                },
                t
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=False
        )

        dataset = dataset.cache()
        dataset = dataset.shuffle(5000)
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
        return dataset