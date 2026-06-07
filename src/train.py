import tensorflow as tf
tf.keras.mixed_precision.set_global_policy('mixed_float16')

import argparse
import warnings
import sys
import os
# Đoạn mã giúp tìm thấy package 'src' khi chạy bằng nút Play
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

warnings.filterwarnings("ignore")
from pathlib import Path
from src.data.loader import load_ktvic_data
from src.data.tokenizer import VietnameseTokenizer
from src.data.dataset import KTVICDataset
from src.models import Encoder, Decoder, ImageCaptionModel

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True,
    reduction="none"
)

def masked_loss(y_true, y_pred) -> tf.Tensor:
    mask = tf.math.logical_not(tf.math.equal(y_true, 0))
    vocab_size = tf.shape(y_pred)[-1]

    y_true_one_hot = tf.one_hot(
        tf.cast(y_true, tf.int32),
        depth=vocab_size
    )

    loss_ = tf.keras.losses.categorical_crossentropy(
        y_true_one_hot,
        y_pred,
        from_logits=True,
        label_smoothing=0.1
    )

    mask = tf.cast(mask, dtype=loss_.dtype)
    loss_ *= mask

    return tf.reduce_sum(loss_) / tf.reduce_sum(mask)


def masked_accuracy(y_true, y_pred) -> tf.Tensor:
    mask = tf.math.logical_not(tf.math.equal(y_true, 0))

    y_pred_class = tf.argmax(y_pred, axis=-1)
    y_true = tf.cast(y_true, y_pred_class.dtype)

    matches = tf.math.equal(y_true, y_pred_class)

    mask = tf.cast(mask, dtype=matches.dtype)
    matches = matches & mask

    return (
        tf.reduce_sum(tf.cast(matches, tf.float32))
        / tf.reduce_sum(tf.cast(mask, tf.float32))
    )


class Configs:
    def __init__(self, args):
        self.DATA_DIR = args.data_dir
        self.SAVE_MODEL_DIR = args.save_model_dir
        self.DEBUG = args.debug

        self.BATCH_SIZE = args.batch_size
        self.LEARNING_RATE = args.lr

        self.D_MODEL = args.d_model
        self.DECODER_LAYERS = args.decoder_layers
        self.NUM_HEADS = args.num_heads
        self.DFF = args.dff

        self.MAX_SEQ_LEN = args.max_seq_len
        self.EPOCHS = 5 if self.DEBUG else args.epochs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # --- CẤU HÌNH THAM SỐ MẶC ĐỊNH (Sửa tại đây) ---
    # Thay đổi đường dẫn tới thư mục data và nơi lưu mô hình thực tế của bạn
    parser.add_argument("--data-dir", default="./data", type=str)
    parser.add_argument("--save-model-dir", default="./models", type=str)

    parser.add_argument("--debug", action="store_true")

    # Các siêu tham số (Hyperparameters) chạy mặc định
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)

    # Cấu trúc của mạng Transformer Decoder
    parser.add_argument("--d-model", default=256, type=int)
    parser.add_argument("--decoder-layers", default=4, type=int)
    parser.add_argument("--num-heads", default=8, type=int)
    parser.add_argument("--dff", default=1024, type=int)

    parser.add_argument("--max-seq-len", default=64, type=int)

    args = parser.parse_args()
    cfgs = Configs(args=args)

    print("# 1. Load the data\n")

    df_train, df_val, _, _ = load_ktvic_data(cfgs.DATA_DIR)

    tokenizer = VietnameseTokenizer(
        model_name="VietAI/vit5-base",
        max_len=cfgs.MAX_SEQ_LEN
    )

    vocab_size = tokenizer.vocab_size

    dataset_manager = KTVICDataset(
        tokenizer=tokenizer,
        batch_size=cfgs.BATCH_SIZE
    )

    train_ds = dataset_manager.prepare_dataset(
        df_train,
        is_training=True
    )

    val_ds = dataset_manager.prepare_dataset(df_val)

    print("# 2. Initialize model\n")

    encoder = Encoder(embed_dim=cfgs.D_MODEL)

    # Freeze DenseNet121
    encoder.feature_extractor.trainable = False

    decoder = Decoder(
        num_layers=cfgs.DECODER_LAYERS,
        d_model=cfgs.D_MODEL,
        num_heads=cfgs.NUM_HEADS,
        dff=cfgs.DFF,
        target_vocab_size=vocab_size,
        maximum_position_encoding=cfgs.MAX_SEQ_LEN,
        rate=0.3
    )

    model = ImageCaptionModel(encoder, decoder)

    print("# 3. Compile model\n")

    steps_per_epoch = len(df_train) // cfgs.BATCH_SIZE
    total_train_steps = steps_per_epoch * cfgs.EPOCHS

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=cfgs.LEARNING_RATE,
        decay_steps=total_train_steps,
        alpha=0.1
    )

    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=1e-4,
        global_clipnorm=1.0
    )

    model.compile(
        optimizer=optimizer,
        loss=masked_loss,
        metrics=[masked_accuracy]
    )

    # Build model
    for inputs, labels in train_ds.take(1):
        model(inputs, training=False)

    checkpoint_path = Path(cfgs.SAVE_MODEL_DIR) / "checkpoints"
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    checkpoint_file = checkpoint_path / "best_model.weights.h5"

    if checkpoint_file.exists():
        model.load_weights(str(checkpoint_file))
        print(f"[INFO] Loaded checkpoint from {checkpoint_file}")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_file),
            save_weights_only=True,
            save_best_only=True,
            monitor="val_loss",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            overwrite=True,
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.TensorBoard(
            log_dir="logs"
        )
    ]

    print("# 4. Training\n")

    history = model.fit(
        train_ds,
        epochs=cfgs.EPOCHS,
        validation_data=val_ds,
        callbacks=callbacks
    )

    print("Complete training process")