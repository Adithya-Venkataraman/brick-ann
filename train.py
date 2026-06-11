import torch
import torch.nn as nn
from model import HousingPriceANN
from data import load_data
import os

def train_model(epochs=100, lr=0.01):
    print("CWD:", os.getcwd())
    print("TRAINING STARTED")

    X_train, X_test, y_train, y_test = load_data()
    model = HousingPriceANN()

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        preds = model(X_train)
        loss = criterion(preds, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss {loss.item():.4f}")

    print("TRAINING FINISHED")
    torch.save(model.state_dict(), "model.pth")
    print("MODEL SAVED")

    return model, X_test, y_test

if __name__ == "__main__":
    train_model()
