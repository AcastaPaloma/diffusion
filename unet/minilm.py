"""The browser's text encoder: int8 all-MiniLM-L6-v2 (ONNX), keeping every token's vector.

Training and the browser use the same model file, so their text features match.
Only numpy, tokenizers and onnxruntime are needed (no torch).
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "minilm"
DATA_DIR = ROOT / "data" / "packed"
TOKENS_PATH = DATA_DIR / "text_tokens.npy"  # (num_texts + 1, MAX_TOKENS, 384) float16
MASK_PATH = DATA_DIR / "text_mask.npy"      # (num_texts + 1, MAX_TOKENS) bool; the last row is ""

TEXT_DIM = 384
MAX_TOKENS = 20  # the longest caption in the dataset is 19 tokens, including [CLS] and [SEP]
PREFIX = "pixel art icon of a "  # constant in the dataset, so it carries no information


def strip_prefix(text):
    return text[len(PREFIX):] if text.startswith(PREFIX) else text


class MiniLMEncoder:
    def __init__(self, model_dir=MODEL_DIR, max_tokens=MAX_TOKENS):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        self.tokenizer.enable_padding(length=max_tokens, pad_id=0, pad_token="[PAD]")
        self.session = ort.InferenceSession(
            str(Path(model_dir) / "model_quantized.onnx"), providers=["CPUExecutionProvider"]
        )
        self.input_names = [i.name for i in self.session.get_inputs()]

    def encode(self, texts):
        """List of strings -> tokens (B, MAX_TOKENS, 384) float32, mask (B, MAX_TOKENS) bool.

        mask is True for real tokens, False for padding.
        """
        encodings = self.tokenizer.encode_batch([strip_prefix(text) for text in texts])
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        tokens = self.session.run(None, feed)[0]
        return tokens.astype(np.float32), mask.astype(bool)
