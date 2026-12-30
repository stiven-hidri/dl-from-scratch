import random

from micrograd.nn import MLP

# about 1 random start in 10 gets stuck, this one doesn't
random.seed(42)

EPOCHS = 2000
LR = 0.1

x = [1.0, 2.0, 3.0]
labels = [1.0, 1.0, 1.0, 0.0, 0.0]
network = MLP(3, [10, 10, 5])

for i in range(EPOCHS):
    pred = network(x)
    loss = network.mse_loss(pred=pred, labels=labels)

    network.zero_grad()
    loss.backward()

    for p in network.parameters():
        p.data += -LR * p.grad

    if i % 200 == 0:
        print(f"step {i}: loss {loss}")

print(f"prediction: {pred}")
print(f"target:     {labels}")
