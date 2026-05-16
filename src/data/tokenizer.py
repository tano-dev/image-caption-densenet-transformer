from transformers import T5Tokenizer

class VietnameseTokenizer:
    def __init__(self, model_name = "VietAI/vit5-base", max_len: int = 40):
        self.tokenizer = T5Tokenizer.from_pretrained(model_name, use_fast=False)
        self.max_len = max_len
        self.vocab_size = self.tokenizer.vocab_size

    def __call__(self, texts):

        outputs = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="tf"
        )
        return outputs
    
    def decode(self, token_ids):
        if hasattr(token_ids, "numpy"):
            token_ids = token_ids.numpy()

        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True
        )

    @property
    def pad_token_id(self):
        return self.tokenizer.pad_token_id

    @property
    def bos_token_id(self):
        return self.tokenizer.bos_token_id

    @property
    def eos_token_id(self):
        return self.tokenizer.eos_token_id
    
