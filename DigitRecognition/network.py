import numpy as np

class Network:

    def __init__(self,layers):
        self.layer_count = len(layers)
        self.W = []
        self.b = []

        for i in range(0, len(layers) - 1):
                self.W.append(np.random.default_rng().standard_normal((layers[i+1], layers[i])) * np.sqrt(2 / layers[i]))
                self.b.append(np.zeros((layers[i + 1], 1))) 

        # Momentum weights and bias
        self.M_W = [np.zeros_like(w) for w in self.W] 
        self.M_b = [np.zeros_like(b) for b in self.b]
        # Adam optimizer variables
        self.V_W = [np.zeros_like(w) for w in self.W]
        self.V_b = [np.zeros_like(b) for b in self.b]
        self.t = 0


    def ReLU(self,x):
        return np.maximum(0,x)
    
    def der_ReLU(self,x):
        return np.where(x < 0, 0, 1)

    def softmax(self,x):
        exp_x = np.exp(x - np.max(x, axis=0, keepdims=True))
        return exp_x / np.sum(exp_x, axis=0, keepdims=True)

    def forward_propogation(self, input_matrix):
        self.Z = [None] * self.layer_count
        self.A = [None] * self.layer_count

        self.Z[0] = input_matrix
        self.A[0] = input_matrix

        for i in range(1, self.layer_count):
            self.Z[i] = self.W[i - 1] @ self.A[i - 1] + self.b[i - 1]

            if i == self.layer_count - 1:
                self.A[i] = self.softmax(self.Z[i])
            else:
                self.A[i] = self.ReLU(self.Z[i])

        # Returning calculated output
        return self.A[-1]

    def backward_propogation(self, output_matrix):
        sample_count = output_matrix.shape[1]

        self.dW = [None] * (self.layer_count - 1)
        self.db = [None] * (self.layer_count - 1)

        dZ = self.A[-1] - output_matrix 

        for i in range(self.layer_count - 2,-1,-1):
            self.dW[i] = (dZ @ self.A[i].T) / sample_count 
            self.db[i] = np.sum(dZ, axis=1, keepdims=True) / sample_count

            if i > 0:
                dZ = (self.W[i].T @ dZ) * self.der_ReLU(self.Z[i])

    def update_parameters(self, learning_rate, beta, gamma = 0.999, epsilon = 1e-20, optimizer = "momentum"):
        self.t += 1

        for i in range(0,self.layer_count - 1):

            # Stochastic Gradient Descent + Momentum
            if optimizer.lower() == "momentum":
                self.M_W[i] = beta * self.M_W[i] + (1 - beta) * self.dW[i]
                self.M_b[i] = beta * self.M_b[i] + (1 - beta) * self.db[i]

                self.W[i] = self.W[i] - learning_rate * self.M_W[i]
                self.b[i] = self.b[i] - learning_rate * self.M_b[i]

            # Adam Optimizer
            elif optimizer.lower() == "adam":
                self.M_W[i] = beta * self.M_W[i] + (1 - beta) * self.dW[i]
                self.M_b[i] = beta * self.M_b[i] + (1 - beta) * self.db[i]
                self.V_W[i] = gamma * self.V_W[i] + (1 - gamma) * np.power(self.dW[i],2)
                self.V_b[i] = gamma * self.V_b[i] + (1 - gamma) * np.power(self.db[i],2)

                M_W_tilda = self.M_W[i] / (1 - np.power(beta,self.t))
                M_b_tilda = self.M_b[i] / (1 - np.power(beta,self.t))
                V_W_tilda = self.V_W[i] / (1 - np.power(gamma,self.t))
                V_b_tilda = self.V_b[i] / (1 - np.power(gamma,self.t))

                self.W[i] = self.W[i] - learning_rate * (M_W_tilda / (np.sqrt(V_W_tilda) + epsilon))
                self.b[i] = self.b[i] - learning_rate * (M_b_tilda / (np.sqrt(V_b_tilda) + epsilon))

            else:
                raise ValueError(f"Unsupported optimizer: '{optimizer}'. Choose 'momentum' or 'adam'.")
            

            


