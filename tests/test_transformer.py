import pytest
import torch

from nano_transformer import Transformer
from layer import MultiHeadAttention, PositionalEncoding


def test_transformer_forward_returns_decoder_logits():
    model = Transformer(
        src_vocab_size=32,
        tgt_vocab_size=40,
        d_model=16,
        num_heads=4,
        num_layers=1,
        d_ff=32,
        max_len=8,
        dropout=0.0,
    )
    model.eval()

    src = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    tgt = torch.tensor([[1, 2, 0], [3, 4, 5]])

    logits = model(src, tgt)

    assert logits.shape == (2, 3, 40)
    assert torch.isfinite(logits).all()


def test_positional_encoding_supports_odd_model_width():
    encoding = PositionalEncoding(d_model=7, max_len=4, dropout=0.0)
    output = encoding(torch.zeros(2, 4, 7))

    assert output.shape == (2, 4, 7)


def test_attention_rejects_incompatible_head_count():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(d_model=10, num_heads=3)
