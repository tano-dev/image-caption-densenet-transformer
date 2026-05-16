import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import tensorflow as tf
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from src.data.tokenizer import VietnameseTokenizer
from src.data.loader import load_ktvic_data
from src.models import Encoder, Decoder, ImageCaptionModel

def load_and_preprocess_image(image_path, target_size = (224, 224)):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, target_size)
    img = tf.cast(img, tf.float32)
    img = tf.keras.applications.densenet.preprocess_input(img)
    img = tf.expand_dims(img, axis=0)
    return img

def load_clean_image_for_plot(image_path, target_size = (224, 224)):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.cast(img, tf.float32) / 255.0
    return img.numpy()

def beam_search_caption(model, img_tensor, tokenizer, beam_width=3, max_len=40):
    enc_output = model.encoder(img_tensor, training=False)
    start_token = tokenizer.tokenizer.pad_token_id
    eos_token = tokenizer.tokenizer.eos_token_id

    final_completed = []
    beams = [([start_token], 0.0)]

    for _ in range(max_len):
        active_seqs = []
        active_scores = []

        for seq, score in beams:
            if seq[-1] == eos_token:
                final_completed.append((seq, score))
            else:
                active_seqs.append(seq)
                active_scores.append(score)

        if len(final_completed) >= beam_width or not active_seqs:
            break

        input_ids = tf.constant(active_seqs, dtype=tf.int32)
        look_ahead_mask = model.create_combined_mask(input_ids)

        num_active = len(active_seqs)
        batched_enc_output = tf.tile(enc_output, [num_active, 1, 1])

        dec_output, _ = model.decoder(
            input_ids,
            batched_enc_output,
            training=False,
            look_ahead_mask=look_ahead_mask,
            padding_mask=None
        )

        predictions = model.final_layer(dec_output)
        logits = predictions[:, -1, :]
        log_probs = tf.nn.log_softmax(logits)

        top_k_probs, top_k_ids = tf.math.top_k(log_probs, k=beam_width)
        top_k_probs = top_k_probs.numpy()
        top_k_ids = top_k_ids.numpy()

        all_candidates = []
        for idx in range(num_active):
            seq = active_seqs[idx]
            score = active_scores[idx]
            for i in range(beam_width):
                next_token = int(top_k_ids[idx, i])
                next_score = float(top_k_probs[idx, i])
                all_candidates.append((seq + [next_token], score + next_score))

        alpha = 0.7
        all_candidates.sort(key=lambda x: x[1] / (len(x[0]) ** alpha), reverse=True)
        beams = all_candidates[:beam_width - len(final_completed)]
        
        if not beams:
            break

    all_results = final_completed + beams
    all_results.sort(key=lambda x: x[1] / (len(x[0]) ** alpha), reverse=True)
    
    best_seq = all_results[0][0]
    caption = tokenizer.decode(best_seq)
    return caption

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-path", required=True, type=str)
    parser.add_argument("--data-dir", default=None, type=str)
    parser.add_argument("--weights-path", required=True, default="./data/output/checkpoints/model_best.weights.h5", type=str)
    parser.add_argument("--caption-save-path", required=True, default="./data/output/caption_images", type=str)
    parser.add_argument("--beam-width", default=3, type=int)
    parser.add_argument("--d-model", default=512, type=int)
    parser.add_argument("--decoder-layers", default=4, type=int)
    parser.add_argument("--num-heads", default=8, type=int)
    parser.add_argument("--dff", default=2048, type=int)
    parser.add_argument("--max-seq-len", default=40, type=int)

    args = parser.parse_args()

    save_dir = Path(args.caption_save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = VietnameseTokenizer(model_name="VietAI/vit5-base", max_len=args.max_seq_len)

    encoder = Encoder(embed_dim=args.d_model)
    decoder = Decoder(
        num_layers=args.decoder_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        dff=args.dff,
        target_vocab_size=tokenizer.vocab_size,
        maximum_position_encoding=args.max_seq_len
    )

    model = ImageCaptionModel(encoder, decoder)

    dummy_img = tf.zeros((1, 224, 224, 3))
    dummy_input_ids = tf.zeros((1, args.max_seq_len), dtype=tf.int32)
    dummy_attention_mask = tf.ones((1, args.max_seq_len), dtype=tf.int32)
    
    model({
        "image": dummy_img, 
        "input_ids": dummy_input_ids,
        "attention_mask": dummy_attention_mask
    }, training=False)

    weights_file = Path(args.weights_path)
    if weights_file.exists():
        model.load_weights(str(weights_file))
        print("Model is successfully loaded")
    else:
        raise FileNotFoundError(f"File {weights_file} does not exist")
    
    df_test_grouped = None
    if args.data_dir and Path(args.data_dir).exists():
        _, _, _, df_test_grouped = load_ktvic_data(args.data_dir)

    input_path = Path(args.image_path)
    if input_path.is_dir():
        extensions = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
        image_files = []
        for ext in extensions:
            image_files.extend(list(input_path.glob(ext)))
        print(f"{len(image_files)} images need to process")
    elif input_path.is_file():
        image_files = [input_path]
    else:
        raise FileNotFoundError(f"Invalid path: {input_path}")
    
    for idx, img_file in enumerate(image_files):
        print(f"[{idx+1}/{len(image_files)}] Processing image: {img_file.name}")

        try:
            img_tensor = load_and_preprocess_image(str(img_file))
            generated_caption = beam_search_caption(
                model=model,
                img_tensor=img_tensor,
                tokenizer=tokenizer,
                beam_width=args.beam_width,
                max_len=args.max_seq_len
            )

            print(f"Prediction: {generated_caption}")

            gt_captions = []
            if df_test_grouped is not None:
                matched_row = df_test_grouped[df_test_grouped["image"].apply(lambda x: Path(x).name == img_file.name)]
                if not matched_row.empty:
                    gt_captions = matched_row.iloc[0]["caption_list"]
                    print(f"Ground Truth: {gt_captions}")

            vis_img = load_clean_image_for_plot(str(img_file))
            plt.figure(figsize=(8, 8))
            plt.imshow(vis_img)
            
            title_text = f"Predict: {generated_caption}"
            if gt_captions:
                gt_text = "\n".join([f"GT {i+1}: {gt}" for i, gt in enumerate(gt_captions[:3])])
                title_text += f"\n\n{gt_text}"
                
            plt.title(title_text, fontsize=10, fontweight='bold', loc='left')
            plt.axis("off")

            output_file_path = save_dir / f"result_{img_file.stem}.png"
            plt.savefig(str(output_file_path), bbox_inches='tight', dpi=300)
            plt.close()

        except Exception as e:
            print(f"Error when processing file {img_file.name}: {e}")
            continue
    
    print("Complete captioning process")