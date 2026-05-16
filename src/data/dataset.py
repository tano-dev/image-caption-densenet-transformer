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
    
    def augment_image(self, img):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, max_delta=0.2)
        return img
    
    def prepare_dataset(self, df, is_training=False):
        img_paths = df["image"].values
        captions = df["caption"].values

        tokenized = self.tokenizer(list(captions))
        token_ids = tokenized["input_ids"]
        attention_masks = tokenized["attention_mask"]

        decoder_inputs = token_ids[:, :-1]
        decoder_targets = token_ids[:, 1:]
        attention_masks = attention_masks[:, :-1]

        def map_fn(p, i, m, t):
            img = self.load_and_preprocess_image(p)
            if is_training: # Nếu là tập train thì áp dụng tăng cường ảnh
                img = self.augment_image(img)
            return {"image": img, "input_ids": i, "attention_mask": m}, t

        dataset = tf.data.Dataset.from_tensor_slices((img_paths, decoder_inputs, attention_masks, decoder_targets))
        dataset = dataset.map(
            map_fn,
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=False
        )

        dataset = dataset.shuffle(4096)
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
        return dataset