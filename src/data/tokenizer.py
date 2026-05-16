from transformers import AutoTokenizer

class VietnameseTokenizer:
    def __init__(self, model_name="VietAI/vit5-base", max_len=40):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_len = max_len
        self.vocab_size = self.tokenizer.vocab_size

    def __call__(self, texts):
        return self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="tf"
        )

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)