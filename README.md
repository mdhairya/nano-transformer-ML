# Nano Transformer for PyTorch

A small, readable implementation of the original encoder-decoder Transformer from *Attention Is All You Need*, built from fundamental PyTorch operations.

The project is designed as an educational reference: attention, positional encoding, feed-forward layers, masking, and encoder-decoder composition remain visible instead of being hidden behind a high-level Transformer API.

## Features

- Multi-head self-attention and encoder-decoder cross-attention
- Sinusoidal positional encoding
- Padding and causal decoder masks
- CPU, CUDA, and Apple Silicon MPS device selection in the example trainer
- Installable Python package with a small regression test suite

## Installation

```bash
git clone https://github.com/mdhairya/nano-transformer-ML.git
cd nano-transformer-ML
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

python -m pip install -e ".[dev]"
```

## Usage

Run the included one-step smoke-training example:

```bash
python train.py --vocab_size 128 --d_model 64 --num_heads 4 --num_layers 2
```

The trainer uses generated token IDs. It is a functional forward/backward example, not a pretrained model or a language-model training recipe.

Use the package in Python:

```python
import torch
from nano_transformer import Transformer

model = Transformer(
    src_vocab_size=1_000,
    tgt_vocab_size=1_000,
    d_model=128,
    num_heads=4,
    num_layers=2,
    d_ff=512,
)

source = torch.randint(1, 1_000, (2, 12))
target = torch.randint(1, 1_000, (2, 10))
logits = model(source, target)
print(logits.shape)  # torch.Size([2, 10, 1000])
```

## Architecture

```mermaid
flowchart LR
    S[Source tokens] --> SE[Source embedding + positions]
    SE --> ENC[Encoder blocks]
    T[Target tokens] --> TE[Target embedding + positions]
    TE --> DEC[Decoder blocks]
    ENC --> DEC
    DEC --> OUT[Linear vocabulary projection]
```

`model.py` composes the encoder and decoder stacks. `layer.py` contains positional encoding, attention, feed-forward, encoder, and decoder components.

## Testing

```bash
python -m pytest -q
```

The tests cover forward-pass shapes, finite logits, odd-width positional encodings, and invalid attention head configurations. GitHub Actions runs the same suite on every push to `main` and every pull request.

## Limitations

- No tokenizer, dataset loader, checkpoint format, or production inference CLI is included.
- The trainer intentionally uses random data for a quick smoke test.
- Padding token ID `0` is reserved by the mask generation logic.

## License

No license file is currently declared. Review and add a license before distributing this project for reuse.
