import config 
import optuna 
#import numpy as np 
import torch 
import torch.nn as nn 
from torch.utils.data import TensorDataset, DataLoader 
from sklearn.metrics import average_precision_score 

random_state = config.RANDOM_SEED 
n_trials = config.NUM_TRIALS
max_epochs = config.MAX_EPOCHS

class MLPNet(nn.Module): 
    
    def __init__(self, input_dim, hidden_dim, num_layers, dropout_rate): 
        super(MLPNet, self).__init__() 
        layers = [] 
        in_dim = input_dim 

        for _ in range(num_layers): 
            layers.append(nn.Linear(in_dim, hidden_dim)) 
            layers.append(nn.BatchNorm1d(hidden_dim)) 
            layers.append(nn.ReLU()) 
            layers.append(nn.Dropout(dropout_rate)) 
            in_dim = hidden_dim 

        layers.append(nn.Linear(hidden_dim, 1)) 
        layers.append(nn.Sigmoid()) 
        self.network = nn.Sequential(*layers) 

    def forward(self, x): 
        return self.network(x).squeeze(-1) 

def build_mlp_model(input_dim, hidden_dim, num_layers, dropout_rate): 
    """Instancia o modelo MLP em PyTorch.""" 
    torch.manual_seed(random_state) 
    return MLPNet(input_dim, hidden_dim, num_layers, dropout_rate) 

def optimize_mlp(X_train, y_train, X_val, y_val, n_trials=n_trials, max_epochs=max_epochs, random_state=random_state): 
    """ Executa a otimização de hiperparâmetros do MLP via Optuna focando em maximizar a PR-AUC. 
    As faixas de busca são fundamentadas na literatura (Jiang 2021, Dablander 2023, Deng 2023). """ 
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    input_dim = X_train.shape[1] 

    # Conversão de dados para tensores do PyTorch 
    X_tr_t = torch.tensor(X_train, dtype=torch.float32) 
    y_tr_t = torch.tensor(y_train, dtype=torch.float32) 
    X_va_t = torch.tensor(X_val, dtype=torch.float32) 

    best_model = None 
    best_score = float("-inf") 

    def objective(trial): 
        nonlocal best_model, best_score 

        params = { 
            'num-layers': trial.suggest_int('num-layers', 1, 3), #Discreto
            'hidden-dim': trial.suggest_categorical('hidden-dim', [32, 64, 128, 256, 512]), #Discreto
            'dropout': trial.suggest_float('dropout', 0.0, 0.5), #Contínuo
            'lr': trial.suggest_float('lr', 1e-4, 1e-2, log=True), #Contínuo
            'weight-decay': trial.suggest_float('weight-decay', 1e-6, 1e-2, log=True), #Contínuo
            'batch-size': trial.suggest_categorical('batch-size', [32, 64, 128, 256]) #Discreto
        } 

        train_dataset = TensorDataset(X_tr_t, y_tr_t) 
        train_loader = DataLoader(train_dataset, batch_size=params['batch-size'], shuffle=True) 

        model = build_mlp_model(input_dim, params['hidden-dim'], params['num-layers'], params['dropout']).to(device) 

        criterion = nn.BCELoss() 
        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight-decay']) 

        
        # Loop de treinamento
        model.train()
        for epoch in range(max_epochs):
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        # Avaliação no conjunto de validação
        model.eval()
        with torch.no_grad():
            val_probs = model(X_va_t.to(device)).cpu().numpy()

        score = float(average_precision_score(y_val, val_probs))

        if score > best_score:
            best_score = score
            best_model = model

        return score

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    if best_model is None:
        raise RuntimeError("A otimização do MLP não produziu um modelo válido.")

    return best_model, study.best_params

