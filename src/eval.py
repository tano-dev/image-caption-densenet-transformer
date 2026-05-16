import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import tensorflow as tf
import argparse
import h5py
from pathlib import Path
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from src.data.loader import load_ktvic_data
from src.data.tokenizer import VietnameseTokenizer
from src.models import Encoder, Decoder, ImageCaptionModel
from src.caption import load_and_preprocess_image, beam_search_caption


def get_vocab_size_from_weights(weights_path):
    try:
        with h5py.File(weights_path, "r") as f:
            vocab_size = None
            def visit_func(name, node):
                nonlocal vocab_size
                if isinstance(node, h5py.Dataset):
                    if "embedding" in name.lower() and len(node.shape) == 2:
                        vocab_size = node.shape[0]

            f.visititems(visit_func)
            return vocab_size
    except Exception as e:
        print(f"Can not read vocab_size from weights file: {e}")

def evaluate_model(model, tokenizer, test_df, beam_width, max_len):
    references = []
    hypotheses = []

    print(f"Inference and compute BLEU metric on {len(test_df)} test images")

    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="evaluating"):
        img_path = row["image"]
        refs = row["caption_list"]

        if not Path(img_path).exists():
            continue

        try:
            img_tensor = load_and_preprocess_image(img_path)
            pred_caption = beam_search_caption(
                model=model,
                img_tensor=img_tensor,
                tokenizer=tokenizer,
                beam_width=beam_width,
                max_len=max_len
            )

            hypotheses.append(pred_caption.split())
            references.append([ref.split() for ref in refs])

        except Exception as e:
            print(f"Error at image {img_path}: {e}")
            continue

    chencherry = SmoothingFunction().method1

    bleu1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0), smoothing_function=chencherry)
    bleu2 = corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0, 0), smoothing_function=chencherry)
    bleu3 = corpus_bleu(references, hypotheses, weights=(0.33, 0.33, 0.33, 0), smoothing_function=chencherry)
    bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=chencherry)

    print("Evaluated results in test (BLEU Scores)")
    print(f" BLEU-1: {bleu1:.4f}")
    print(f" BLEU-2: {bleu2:.4f}")
    print(f" BLEU-3: {bleu3:.4f}")
    print(f" BLEU-4: {bleu4:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, default="./data", type=str)
    parser.add_argument("--weights-path", required=True, default="./data/output/checkpoints/model_best.weights.h5", type=str)
    parser.add_argument("--beam-width", default=3, type=int)
    parser.add_argument("--d-model", default=512, type=int)
    parser.add_argument("--decoder-layers", default=4, type=int)
    parser.add_argument("--num-heads", default=8, type=int)
    parser.add_argument("--dff", default=2048, type=int)
    parser.add_argument("--max-seq-len", default=40, type=int)

    args = parser.parse_args()
    _, _, _, df_test_grouped = load_ktvic_data(args.data_dir)
    print("# 1. Initialize Tokenizer and test data")
    tokenizer = VietnameseTokenizer(model_name="VietAI/vit5-base", max_len=args.max_seq_len)

    expected_vocab_size = get_vocab_size_from_weights(args.weights_path)
    target_vocab_size = expected_vocab_size if expected_vocab_size else tokenizer.vocab_size

    print("# 2. Model")
    encoder = Encoder(embed_dim=args.d_model)
    decoder = Decoder(
        num_layers=args.decoder_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        dff=args.dff,
        target_vocab_size=target_vocab_size,
        maximum_position_encoding=args.max_seq_len
    )
    model = ImageCaptionModel(encoder, decoder)

    # Dummy 
    dummy_img = tf.zeros((1, 224, 224, 3))
    dummy_seq_len = args.max_seq_len - 1 
    dummy_input_ids = tf.zeros((1, dummy_seq_len), dtype=tf.int32)
    dummy_attention_mask = tf.ones((1, dummy_seq_len), dtype=tf.int32)

    model({"image": dummy_img, "input_ids": dummy_input_ids, "attention_mask": dummy_attention_mask}, training=False)

    weights_file = Path(args.weights_path)
    if weights_file.exists():
        model.load_weights(str(weights_file))
        print("Model's weights is successfully loaded")

    else:
        raise FileNotFoundError(f"Do not find the checkpoint at {weights_file}")
    
    evaluate_model(model, tokenizer, df_test_grouped, args.beam_width, args.max_seq_len)