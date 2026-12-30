# micrograd, from scratch

A tiny autograd engine and a small neural net on top of it, in plain Python. I built it to see what `loss.backward()` really does.

Inspired by [Karpathy's micrograd](https://github.com/karpathy/micrograd).

- `engine.py`: a `Value` holds a number, remembers how it was computed and sends the gradients back
- `nn.py`: neurons, layers and an MLP made of `Value`s

The tests compare the gradients with PyTorch. That's how I found the bugs in my first version.

## Run it

```sh
pip install -r requirements.txt
python demo.py     # trains a small MLP
python -m pytest
```
