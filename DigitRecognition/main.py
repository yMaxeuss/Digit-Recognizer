import numpy as np
import pandas as pd
from network import Network

train_data = pd.read_csv("DigitRecognition/train.csv")
train_data = np.array(train_data)
np.random.shuffle(train_data)

# m input count (42000), n pixel count (input node count)
m , n = train_data.shape
n -= 1
# seperating train and test data
m -= 8400

model = Network(layers=[n,128,64,10])

input_test = train_data[m: , 1:].T / 255
output_test = np.eye(10)[train_data[m: , 0].flatten()].T

def loss_function(calculated_output,real_output):
    calculated_output = np.clip(calculated_output, 1e-15, 1 - 1e-15)
    return -np.sum(real_output * np.log(calculated_output)) / real_output.shape[1]

def get_accuracy(calculated_output,real_output):
    calculated = np.argmax(calculated_output, axis=0)
    real = np.argmax(real_output, axis=0)
    return np.mean(calculated == real)

def train_model():
    epoches = 20
    batch_size = 64
    optimizer = "adam"
    learning_rate = 0.25 if optimizer == "momentum" else 0.001 # 0.001 for adam optimizer
    beta = 0.9
    gamma = 0.999
    epsilon = 1e-20

    for epoch in range(0,epoches):
        for i in range(0,m,batch_size):
            input_train = train_data[i:i+batch_size,1:].T / 255
            output_train = np.eye(10)[train_data[i:i+batch_size , 0].flatten()].T

            model.forward_propogation(input_train)
            model.backward_propogation(output_train)
            model.update_parameters(learning_rate, beta, gamma, epsilon, optimizer)

        learning_rate *= 0.85

        print(f"Epoch: {epoch + 1}")
        test_model()

def test_model():  
    calculated_output = model.forward_propogation(input_test)
    # Real loss and accuracy on the test data
    print(f"Loss: {loss_function(calculated_output,output_test):.2f} / Accuracy: {get_accuracy(calculated_output,output_test):.4f}")    

if __name__ == "__main__":
    train_model()