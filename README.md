# LLM From Scratch in NumPy (Project 26)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/llm-from-scratch-numpy/blob/main/notebook.ipynb)

## The layman story
Imagine teaching a child to finish sentences by showing the same short story many times and, after every wrong guess, nudging thousands of tiny dials. That is this project: a miniature language model reads characters, guesses the next character, measures its error, and adjusts its dials (weights) with backpropagation written by hand in NumPy. No framework hides the maths.

**Why is it used?** Every large language model is this idea at enormous scale: tokenise text, let attention decide which earlier tokens matter, predict the next token, repeat. Building the tiny version proves you understand the engine, not just the API.

**Where else is it usable?** The same pattern powers code completion, search ranking, recommendation sequences, time-series forecasting with transformers, and on-device text models where a framework is too heavy.

**How Nitin can explain he worked on it:** "I built a character-level transformer from scratch in NumPy — tokenizer, causal self-attention, manual backpropagation for every weight matrix, Adam optimisation, loss tracking and sampling-based generation. I can derive the softmax Jacobian and explain why the causal mask matters, because I implemented and gradient-tested them."

## Architecture
- `CharTokenizer`: character vocabulary plus BPE-lite merge learning (frequent-pair merges shown for inspection; the model trains at character level for transparency).
- `TinyTransformer`: token + position embeddings, single-head causal self-attention, residual connections, tanh MLP, output head. Manual gradients for all parameters, Adam updates.
- Training on a small original corpus written for this project; generation by temperature sampling.

Related work by the same author: see the `nn-zero-to-hero` repository for neural-network foundations that lead into this project.

## Run it
```bash
pip install -r requirements.txt
python src/demo.py
python -m unittest discover -s tests -v
```
Offline, no paid APIs, standard library plus NumPy only.

## Inspiration credit
Topic inspired by the Instagram @jaggs.hq "30 AI Projects" list, credited as reference only. All code, corpus text and explanations here are original; no third-party code was copied.
