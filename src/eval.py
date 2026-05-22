import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import tensorflow as tf
tf.keras.mixed_precision.set_global_policy('mixed_float16')
import argparse
import nltk

from pathlib import Path
from tqdm import tqdm
from nltk.translate.bleu_score import corpus_bleu
from rouge_score import rouge_scorer
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.cider.cider import Cider

from src.data.loader import load_ktvic_data
from src.data.tokenizer import VietnameseTokenizer
from src.models import Encoder, Decoder, ImageCaptionModel
from src.caption import load_and_preprocess_image, beam_search_caption

nltk.download('wordnet')
nltk.download('omw-1.4')


def evaluate_model(
    model,
    tokenizer,
    test_df,
    beam_width,
    max_len
):

    references_tokens = []
    hypotheses_tokens = []

    references_text = {}
    hypotheses_text = {}

    print(f"\nInference and compute metrics on {len(test_df)} test images")

    sample_idx = 0

    for _, row in tqdm(
        test_df.iterrows(),
        total=len(test_df),
        desc="Evaluating"
    ):

        img_path = row["image"]
        refs = row["caption_list"]

        if not Path(img_path).exists():
            continue

        try:

            img_tensor = load_and_preprocess_image(img_path)

            pred = beam_search_caption(
                model=model,
                img_tensor=img_tensor,
                tokenizer=tokenizer,
                beam_width=beam_width,
                max_len=max_len
            ).strip()

            refs = [r.strip() for r in refs]

            # BLEU
            references_tokens.append(
                [r.split() for r in refs]
            )

            hypotheses_tokens.append(
                pred.split()
            )

            # COCO metrics
            references_text[sample_idx] = refs
            hypotheses_text[sample_idx] = [pred]

            sample_idx += 1

        except Exception as e:
            print(f"Skip {img_path}: {e}")

    print("\nCompute metrics...")

    # =====================================
    # BLEU (NO SMOOTHING)
    # =====================================

    bleu1 = corpus_bleu(
        references_tokens,
        hypotheses_tokens,
        weights=(1, 0, 0, 0)
    )

    bleu2 = corpus_bleu(
        references_tokens,
        hypotheses_tokens,
        weights=(0.5, 0.5, 0, 0)
    )

    bleu3 = corpus_bleu(
        references_tokens,
        hypotheses_tokens,
        weights=(1/3, 1/3, 1/3, 0)
    )

    bleu4 = corpus_bleu(
        references_tokens,
        hypotheses_tokens,
        weights=(0.25, 0.25, 0.25, 0.25)
    )

    # =====================================
    # METEOR (COCO)
    # =====================================

    meteor = Meteor()

    meteor_score, _ = meteor.compute_score(
        references_text,
        hypotheses_text
    )

    # =====================================
    # ROUGE-L
    # average all refs
    # =====================================

    rouge = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=False
    )

    rouge_scores = []

    for idx in references_text:

        pred = hypotheses_text[idx][0]

        scores = []

        for ref in references_text[idx]:

            s = rouge.score(
                ref,
                pred
            )["rougeL"].fmeasure

            scores.append(s)

        rouge_scores.append(
            sum(scores) / len(scores)
        )

    rouge_l = sum(
        rouge_scores
    ) / len(
        rouge_scores
    )

    # =====================================
    # CIDEr
    # =====================================

    cider = Cider()

    cider_score, _ = cider.compute_score(
        references_text,
        hypotheses_text
    )

    # =====================================
    # PRINT
    # =====================================

    print("\n" + "=" * 60)

    print("FINAL RESULTS (paper style)")

    print("=" * 60)

    print(f"BLEU-1 : {bleu1*100:.1f}")
    print(f"BLEU-2 : {bleu2*100:.1f}")
    print(f"BLEU-3 : {bleu3*100:.1f}")
    print(f"BLEU-4 : {bleu4*100:.1f}")

    print("-" * 60)

    print(f"METEOR : {meteor_score*100:.1f}")
    print(f"ROUGE-L: {rouge_l*100:.1f}")
    print(f"CIDEr  : {cider_score*100:.1f}")

    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, default="./data", type=str)
    parser.add_argument("--weights-path", required=True, default="./data/output/checkpoints/model_best.weights.h5", type=str)
    parser.add_argument("--beam-width", default=5, type=int)
    parser.add_argument("--d-model", default=512, type=int)
    parser.add_argument("--decoder-layers", default=4, type=int)
    parser.add_argument("--num-heads", default=8, type=int)
    parser.add_argument("--dff", default=2048, type=int)
    parser.add_argument("--max-seq-len", default=40, type=int)

    args = parser.parse_args()
    
    print("# 1. Initialize Tokenizer and test data")
    _, _, _, df_test_grouped = load_ktvic_data(args.data_dir)
    tokenizer = VietnameseTokenizer(model_name="VietAI/vit5-base", max_len=args.max_seq_len)

    print("# 2. Model")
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

    # Dummy Pass
    dummy_img = tf.zeros((1, 224, 224, 3))
    dummy_input_ids = tf.zeros((1, args.max_seq_len), dtype=tf.int32)
    dummy_attention_mask = tf.ones((1, args.max_seq_len), dtype=tf.int32)

    model({"image": dummy_img, "input_ids": dummy_input_ids, "attention_mask": dummy_attention_mask}, training=False)

    weights_file = Path(args.weights_path)
    if weights_file.exists():
        model.load_weights(str(weights_file))
        print("Model's weights is successfully loaded")
    else:
        raise FileNotFoundError(f"Do not find the checkpoint at {weights_file}")
    
    evaluate_model(model, tokenizer, df_test_grouped, args.beam_width, args.max_seq_len)