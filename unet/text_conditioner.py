"""Frozen CLIP text encoder: captions -> (B, MAX_LENGTH, 512) context for the U-Net."""
import torch
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer

MODEL_NAME = "openai/clip-vit-base-patch32"
MAX_LENGTH = 77  # CLIP's context length, including the start and end tokens
PREFIX = "pixel art icon of a "  # constant in the dataset, so it carries no information


class TextConditioner(nn.Module):
    def __init__(self, device="cpu", max_length=MAX_LENGTH):
        super().__init__()
        self.max_length = max_length
        self.tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)
        self.encoder = CLIPTextModel.from_pretrained(MODEL_NAME).to(device).eval()
        self.encoder.requires_grad_(False)

    def tokenize(self, captions):
        """List of strings -> token ids, shape (B, max_length)."""
        captions = [caption.removeprefix(PREFIX) for caption in captions]
        return self.tokenizer(
            captions,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).input_ids

    @torch.no_grad()
    def forward(self, captions):
        """List of strings -> one feature vector per token, shape (B, max_length, 512)."""
        input_ids = self.tokenize(captions).to(self.encoder.device)
        return self.encoder(input_ids=input_ids).last_hidden_state


if __name__ == "__main__":
    conditioner = TextConditioner()
    context = conditioner(["red potion bottle", "pixel art icon of a iron sword"])
    print(context.shape)  # torch.Size([2, 77, 512])
