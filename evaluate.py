import torch
import torch.nn as nn
from train import train_model
from sklearn.metrics import r2_score
def evaluate_model():
    model,X_test,y_test=train_model()
    model.eval()
    with torch.no_grad():
        predictions = model(X_test).numpy()
        y_true = y_test.numpy()
    MSE=nn.MSELoss()
    RMSE=torch.sqrt(MSE(torch.tensor(predictions),torch.tensor(y_true)))
    print("RMSE:",RMSE.item())
    r2 = r2_score(y_true, predictions)
    print("R² score:", r2)

if __name__=="__main__":
    evaluate_model()