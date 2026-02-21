import random
import math

# ============================
# Helper Functions
# ============================

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_derivative(output):
    return output * (1 - output)

def mse_loss(pred, target):
    return (pred - target) ** 2

# ============================
# Linear Layer
# ============================

class Linear:
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size

        # Initialize weights and biases
        self.weights = [
            [random.uniform(-1, 1) for _ in range(output_size)]
            for _ in range(input_size)
        ]
        self.bias = [random.uniform(-1, 1) for _ in range(output_size)]

        # Gradients
        self.input = []
        self.grad_weights = [
            [0 for _ in range(output_size)]
            for _ in range(input_size)
        ]
        self.grad_bias = [0 for _ in range(output_size)]

    def forward(self, x):
        self.input = x
        output = []

        for j in range(self.output_size):
            total = self.bias[j]
            for i in range(self.input_size):
                total += x[i] * self.weights[i][j]
            output.append(total)

        return output

    def backward(self, grad_output, learning_rate):
        grad_input = [0 for _ in range(self.input_size)]

        for j in range(self.output_size):
            for i in range(self.input_size):
                self.grad_weights[i][j] = self.input[i] * grad_output[j]
                grad_input[i] += self.weights[i][j] * grad_output[j]

            self.grad_bias[j] = grad_output[j]

        # Update weights
        for i in range(self.input_size):
            for j in range(self.output_size):
                self.weights[i][j] -= learning_rate * self.grad_weights[i][j]

        for j in range(self.output_size):
            self.bias[j] -= learning_rate * self.grad_bias[j]

        return grad_input

# ============================
# Activation Layer
# ============================

class Sigmoid:
    def __init__(self):
        self.output = []

    def forward(self, x):
        self.output = [sigmoid(v) for v in x]
        return self.output

    def backward(self, grad_output):
        return [
            grad_output[i] * sigmoid_derivative(self.output[i])
            for i in range(len(self.output))
        ]

# ============================
# Neural Network
# ============================

class NeuralNetwork:
    def __init__(self):
        self.fc1 = Linear(2, 4)
        self.act1 = Sigmoid()
        self.fc2 = Linear(4, 1)
        self.act2 = Sigmoid()

    def forward(self, x):
        out = self.fc1.forward(x)
        out = self.act1.forward(out)
        out = self.fc2.forward(out)
        out = self.act2.forward(out)
        return out

    def backward(self, pred, target, learning_rate):
        grad_loss = [2 * (pred[0] - target)]

        grad = self.act2.backward(grad_loss)
        grad = self.fc2.backward(grad, learning_rate)
        grad = self.act1.backward(grad)
        self.fc1.backward(grad, learning_rate)

# ============================
# XOR Dataset
# ============================

X = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

Y = [0, 1, 1, 0]

# ============================
# Training
# ============================

def train():
    nn = NeuralNetwork()
    epochs = 10000
    lr = 0.1

    for epoch in range(epochs):
        total_loss = 0

        for x, y in zip(X, Y):
            pred = nn.forward(x)
            loss = mse_loss(pred[0], y)
            total_loss += loss

            nn.backward(pred, y, lr)

        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss:.4f}")

    print("\nFinal Predictions:")
    for x in X:
        pred = nn.forward(x)
        print(f"{x} -> {round(pred[0], 4)}")


if __name__ == "__main__":
    train()
