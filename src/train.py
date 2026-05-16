import tensorflow as tf
import argparse

from pathlib import Path
from src.data.loader import load_ktvic_data
from src.data.tokenizer import VietnameseTokenizer
from src.data.dataset import KTVICDataset
from src.models import Encoder, Decoder, ImageCaptionModel

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")

def masked_loss(y_true, y_pred) -> tf.Tensor:
    mask = tf.math.logical_not(tf.math.equal(y_true, 0))
    vocab_size = tf.shape(y_pred)[-1]
    y_true_one_hot = tf.one_hot(tf.cast(y_true, tf.int32), depth=vocab_size)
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
    
    return tf.reduce_sum(tf.cast(matches, tf.float32)) / tf.reduce_sum(tf.cast(mask, tf.float32))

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
    parser.add_argument("--data-dir", required=True, type=str)
    parser.add_argument("--save-model-dir", required=True, type=str)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--lr", required=True, type=float)
    parser.add_argument("--d-model", required=True, type=int)
    parser.add_argument("--decoder-layers", required=True, type=int)
    parser.add_argument("--num-heads", required=True, type=int)
    parser.add_argument("--dff", required=True, type=int)
    parser.add_argument("--max-seq-len", required=True, type=int)

    args = parser.parse_args()
    cfgs = Configs(args=args)

    print("# 1. Load the data\n")
    df_train, df_val, _, _ = load_ktvic_data(cfgs.DATA_DIR)

    tokenizer = VietnameseTokenizer(model_name="VietAI/vit5-base", max_len=args.max_seq_len)
    vocab_size = tokenizer.vocab_size

    dataset_manager = KTVICDataset(tokenizer=tokenizer, batch_size=cfgs.BATCH_SIZE)
    train_ds = dataset_manager.prepare_dataset(df_train, is_training=True)
    val_ds = dataset_manager.prepare_dataset(df_val)

    print("# 2. Initializing the model's architecture")
    encoder = Encoder(embed_dim=cfgs.D_MODEL)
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

    initial_epochs = 5
    steps_per_epoch = len(df_train) // cfgs.BATCH_SIZE
    # Đồng bộ hóa số bước decay khớp khít với thời gian chạy Stage 1
    stage1_train_steps = steps_per_epoch * initial_epochs
    warmup_steps = int(stage1_train_steps * 0.1)

    print(f"Stage 1 training steps across {initial_epochs} epochs: {stage1_train_steps}")

    print("# 3. Compile model\n")
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=1e-6, 
            decay_steps=stage1_train_steps,
            warmup_target=cfgs.LEARNING_RATE,
            warmup_steps=warmup_steps
        ),
        weight_decay=0.004,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-07,
        global_clipnorm=1.0 
    )
    model.compile(
        optimizer=optimizer,
        loss=masked_loss,
        metrics=[masked_accuracy]
    )

    for inputs, labels in train_ds.take(1):
        model(inputs, training=False)

    checkpoint_path = Path(cfgs.SAVE_MODEL_DIR) / "checkpoints"
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    checkpoint_file_stage1 = checkpoint_path / "model_stage1_best.weights.h5"
    checkpoint_file_stage2 = checkpoint_path / "model_stage2_best.weights.h5"

    if checkpoint_file_stage2.exists():
        model.load_weights(str(checkpoint_file_stage2))
        print(f"[INFO] Successfully loaded existing Stage 2 weights from {checkpoint_file_stage2}")
    elif checkpoint_file_stage1.exists():
        model.load_weights(str(checkpoint_file_stage1))
        print(f"[INFO] Successfully loaded existing Stage 1 weights from {checkpoint_file_stage1}")

    callbacks_stage1 = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_file_stage1),
            save_weights_only=True,
            save_best_only=True,
            monitor='val_loss',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir="logs/stage1")
    ]

    callbacks_stage2 = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_file_stage2),
            save_weights_only=True,
            save_best_only=True,
            monitor='val_loss',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir="logs/stage2")
    ]

    if cfgs.EPOCHS <= initial_epochs or cfgs.DEBUG:
        print("# 4. Train model (Standard Run)")
        history = model.fit(
            train_ds,
            epochs=cfgs.EPOCHS,
            validation_data=val_ds,
            callbacks=callbacks_stage1
        )
    else:
        print("# 4. Train model - Stage 1 (Frozen Encoder)")
        history1 = model.fit(
            train_ds,
            epochs=initial_epochs,
            validation_data=val_ds,
            callbacks=callbacks_stage1
        )

        if checkpoint_file_stage1.exists():
            print(f"[INFO] Loading best Stage 1 weights from {checkpoint_file_stage1} before fine-tuning...")
            model.load_weights(str(checkpoint_file_stage1))

        print(f"\n[INFO] Unfreezing the last dense block of DenseNet121 for fine-tuning...")
        feature_extractor = model.encoder.feature_extractor
        feature_extractor.trainable = True
        
        unfrozen_count = 0
        for layer in feature_extractor.layers:
            if "conv5" in layer.name or "block5" in layer.name:
                layer.trainable = True
                unfrozen_count += 1
            else:
                layer.trainable = False
                
        print(f"[INFO] Successfully unfroze {unfrozen_count} layers in 'conv5' block.")
        fine_tune_lr = 2e-5
        print(f"[INFO] Re-compiling the model with a small fine-tuning learning rate: {fine_tune_lr}")
        
        ft_optimizer = tf.keras.optimizers.AdamW(
            learning_rate=fine_tune_lr,
            weight_decay=0.004,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07,
            global_clipnorm=1.0 
        )
        model.compile(
            optimizer=ft_optimizer,
            loss=masked_loss,
            metrics=[masked_accuracy]
        )

        print("# 5. Train model - Stage 2 (Fine-tuning)")
        history2 = model.fit(
            train_ds,
            epochs=cfgs.EPOCHS,
            initial_epoch=initial_epochs,
            validation_data=val_ds,
            callbacks=callbacks_stage2
        )
    print("Complete training process")