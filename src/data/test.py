# src/data/test_data_pipeline.py

import tensorflow as tf

from src.data.loader import load_ktvic_data
from src.data.tokenizer import VietnameseTokenizer
from src.data.dataset import KTVICDataset


def main():

    print("\n========== LOAD DATA ==========\n")

    (
        df_train_raw,
        df_train_grouped,
        df_test_raw,
        df_test_grouped
    ) = load_ktvic_data("data")

    print("Train raw:", len(df_train_raw))
    print("Train grouped:", len(df_train_grouped))

    print("\nSample caption:")
    print(df_train_raw.iloc[0]["caption"])

    # =====================================================
    # Tokenizer
    # =====================================================

    print("\n========== TOKENIZER ==========\n")

    tokenizer = VietnameseTokenizer()

    sample_texts = [
        df_train_raw.iloc[0]["caption"],
        df_train_raw.iloc[1]["caption"]
    ]

    tokenized = tokenizer(sample_texts)

    print("Input IDs shape:")
    print(tokenized["input_ids"].shape)

    print("\nAttention mask shape:")
    print(tokenized["attention_mask"].shape)

    print("\nDecoded sample:")
    print(
        tokenizer.decode(
            tokenized["input_ids"][0]
        )
    )

    # =====================================================
    # Dataset
    # =====================================================

    print("\n========== DATASET ==========\n")

    dataset_builder = KTVICDataset(
        tokenizer=tokenizer,
        batch_size=4
    )

    train_dataset = dataset_builder.prepare_dataset(
        df_train_raw.head(32)
    )

    sample_batch = next(iter(train_dataset))

    inputs, targets = sample_batch

    print("\nImage batch shape:")
    print(inputs["image"].shape)

    print("\nDecoder input shape:")
    print(inputs["input_ids"].shape)

    print("\nAttention mask shape:")
    print(inputs["attention_mask"].shape)

    print("\nTargets shape:")
    print(targets.shape)

    # =====================================================
    # Check sample
    # =====================================================

    print("\n========== SAMPLE TOKENS ==========\n")

    sample_input_ids = inputs["input_ids"][0]

    sample_target_ids = targets[0]

    print("Decoder input:")
    print(
        tokenizer.decode(sample_input_ids)
    )

    print("\nDecoder target:")
    print(
        tokenizer.decode(sample_target_ids)
    )

    print("\n========== SUCCESS ==========\n")


if __name__ == "__main__":
    main()
