# Tiny LLM - Shakespeare Text Generator
# Paul Seet, December 2025

A minimal GPT-style transformer built from scratch in PyTorch. Trained on Shakespeare's complete works to generate text in Elizabethan style.

## Example Output

```
ROMEO:
You will wash the fire-angling branching heaven in here
Now grace of the first of the pettited and thy barber,
That thou shalt be put to call the speak.
```

**Temperature 0.7** - More conservative, follows training patterns closely  
**Temperature 1.3** - More creative but less coherent

## Features

- **Pure PyTorch implementation** - Built from fundamentals, no high-level abstractions
- **Transformer architecture** - Multi-head self-attention, position encodings, residual connections
- **CPU-optimized training** - Large batch sizes (256) leveraging high RAM
- **~354K parameters** - Small enough to train in 2-3 hours on CPU

## Architecture

```
Input (64 chars)
    
Token Embedding (96d) + Position Embedding
    
3x Transformer Blocks:
  - Multi-Head Attention (3 heads × 32d)
  - Feed-Forward Network (96 to 384 and back to 96)
  - Layer Normalization + Residuals
    
Output Projection: Next Character Probabilities
```

**Model Stats:**
- Layers: 3 transformer blocks
- Attention heads: 3 (32 dimensions each)
- Embedding size: 96 dimensions
- Context window: 64 tokens
- Vocabulary: 65 unique characters
- Total parameters: 354,401

## Training Results

- **Training time:** 2.4 hours (5 epochs on CPU)
- **Final training loss:** 1.31
- **Final validation loss:** 1.54
- **Hardware:** CPU with 128GB RAM

Key observation: Validation loss plateaued at epoch 3, indicating early stopping would prevent overfitting.

## Quick Start

### Installation

```bash
git clone https://github.com/paulseet/tiny_llm.git
cd tiny_llm
pip install torch numpy matplotlib tqdm
```

### Training

Open and run the Jupyter notebook:
```bash
jupyter notebook pseet_tiny_llm.ipynb
```

### Generate Text

```python
from model import TinyLLM

# Load trained model
model = TinyLLM.load('tiny_llm_cpu_optimized.pt')

# Generate text
text = generate_text(
    model, 
    start_text="JULIET:", 
    max_tokens=200, 
    temperature=0.8
)
print(text)
```

## Key methodologies

**Transformers from scratch:**
- Implemented self-attention mechanism with causal masking
- Understanding of Q, K, V projections and scaled dot-product attention
- Role of positional encodings in sequence modeling

**Training dynamics:**
- Validation loss plateaued at epoch 3, suggesting early stopping would prevent overfitting
- Large batch sizes (256) work well with sufficient RAM on CPU
- Temperature significantly affects generation quality

**Optimization:**
- CPU training viable for small models with proper batch sizing
- Character-level tokenization simpler but requires longer sequences
- Gradient descent on 354K parameters converges in ~2 hours

## Key Implementation Details

**Multi-Head Attention:**
Each attention head learns different patterns in the text:
- Head 1: Character patterns and common sequences
- Head 2: Word boundaries and punctuation
- Head 3: Long-range dependencies and style

**Temperature Control:**
- `0.7` - Conservative, follows training data closely
- `1.0` - Balanced creativity and coherence
- `1.3` - More creative but loses grammatical structure

## Project Structure

```
tiny_llm/
├── pseet_tiny_llm.ipynb       # Main training notebook with full documentation
├── requirements.txt           # Libraries needed 
├── tiny_llm_cpu_optimized.pt  # Trained model 
└── README.md                  # This file
```

## Future Improvements

- Add learning rate scheduling
- Implement byte-pair encoding (BPE) tokenization
- Increase context window (64 → 256 tokens)
- Experiment with beam search for generation
- Add perplexity metrics for evaluation
- Train on larger/more diverse datasets
- Implement gradient clipping for training stability

## Technical Details

**Built with:**
- PyTorch 2.3.0
- Python 3.12
- NumPy, Matplotlib, tqdm

**Dataset:**
- Tiny Shakespeare (~1.1M characters)
- 90/10 train/validation split
- Character-level tokenization

**Inspired by:**
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Vaswani et al.
- [nanoGPT](https://github.com/karpathy/nanoGPT) - Andrej Karpathy

## Requirements

```
torch>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
tqdm>=4.65.0
```

## License

MIT License - feel free to use for learning!

## Acknowledgments

- Dataset from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn)
- Transformer architecture based on "Attention Is All You Need"

---

**Note:** This is an educational implementation I wrote to understand transformers from first principles. It's not meant for production use.
