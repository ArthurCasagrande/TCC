import config 
#import numpy as np 
import optuna 
from sklearn.metrics import average_precision_score 
import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from torch_geometric.loader import DataLoader 
from torch_geometric.nn import GINEConv, global_add_pool

random_state = config.RANDOM_SEED 
n_trials = config.NUM_TRIALS
max_epochs = config.MAX_EPOCHS

class GINNet(nn.Module): 
    """Arquitetura da Graph Isomorphism Network (GIN) em PyTorch Geometric.""" 
    def __init__(self, in_channels, hidden_dim, num_layers, train_eps, dropout_rate): 
        super(GINNet, self).__init__() 
        self.convs = nn.ModuleList() 
        self.batch_norms = nn.ModuleList() 
        self.dropout_rate = dropout_rate 

        # Primeira camada convolucional com atributos das arestas
        mlp_initial = nn.Sequential( 
            nn.Linear(in_channels, hidden_dim), 
            nn.BatchNorm1d(hidden_dim), 
            nn.ReLU(), 
            nn.Linear(hidden_dim, hidden_dim), 
        ) 
        self.convs.append(
            GINEConv(mlp_initial, train_eps=train_eps, edge_dim=2)
        )
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim)) 

        # Camadas intermediárias 
        for _ in range(num_layers - 1): 
            mlp = nn.Sequential( 
                nn.Linear(hidden_dim, hidden_dim), 
                nn.BatchNorm1d(hidden_dim), 
                nn.ReLU(), 
                nn.Linear(hidden_dim, hidden_dim), 
            ) 
            self.convs.append(GINEConv(mlp, train_eps=train_eps, edge_dim=2))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim)) 

        # Cabeçote de classificação final (MLP pós-pooling) 
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2) 
        self.fc2 = nn.Linear(hidden_dim // 2, 1) 

    def forward(self, data): 
        x, edge_index, edge_attr, batch = (
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch,
        )

        for conv, bn in zip(self.convs, self.batch_norms): 
            x = conv(x, edge_index, edge_attr)
            x = bn(x) 
            x = F.relu(x) 
            x = F.dropout(x, p=self.dropout_rate, training=self.training) 

        # Agregação global por soma (Readout / Global Pooling recomendado para GIN) 
        x = global_add_pool(x, batch) 

        # Camadas densas finais 
        x = F.relu(self.fc1(x)) 
        x = F.dropout(x, p=self.dropout_rate, training=self.training) 
        x = torch.sigmoid(self.fc2(x)) 
        
        return x.squeeze(-1)

def build_gin_model(in_channels, hidden_dim, num_layers, train_eps, dropout_rate):
    """Instancia o modelo GIN.""" 

    torch.manual_seed(random_state) 
    return GINNet(in_channels, hidden_dim, num_layers, train_eps, dropout_rate) 

def optimize_gin(train_graphs, val_graphs, n_trials=n_trials, max_epochs=max_epochs, random_state=random_state): 
    """Executa a otimização de hiperparâmetros da GIN via Optuna focando na PR-AUC.
    As faixas de busca são fundamentadas na literatura (Xu 2019, Dablander 2023, Adamczyk 2022). """ 
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    if not train_graphs:
        raise ValueError("O conjunto de treino da GIN não contém grafos.")
    if not val_graphs:
        raise ValueError("O conjunto de validação da GIN não contém grafos.")
    in_channels = train_graphs[0].num_node_features
    
    best_model = None 
    best_score = float('-inf') 
    
    def objective(trial): 
        nonlocal best_model, best_score 
        
        params = { 
            'num_layers': trial.suggest_int('num_layers', 2, 4, step=1), #Discreto
            'hidden_dim': trial.suggest_categorical('hidden_dim', [32, 64, 128]), #Discreto
            'train_eps': trial.suggest_categorical('train_eps', [True, False]), #Discreto
            'dropout': trial.suggest_float('dropout', 0.1, 0.5), #Contínuo
            'lr': trial.suggest_float('lr', 1e-4, 3e-3, log=True), #Contínuo
            'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True), #Contínuo
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]) #Discreto
        }

        train_loader = DataLoader(train_graphs, batch_size=params['batch_size'], shuffle=True ) 
        
        model = build_gin_model(
            in_channels, 
            params['hidden_dim'], 
            params['num_layers'], 
            params['train_eps'], 
            params['dropout']).to(device) 
        
        criterion = nn.BCELoss() 
        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay']) 
        
        # Loop de treinamento 
        model.train() 
        for epoch in range(max_epochs): 
            for batch in train_loader: 
                batch = batch.to(device) 
                optimizer.zero_grad() 
                out = model(batch) 
                loss = criterion(out, batch.y.float()) 
                loss.backward() 
                optimizer.step() 

        # Avaliação no conjunto de validação 
        val_probs, val_targets = predict_gin(
            model, val_graphs, batch_size=params['batch_size']
        )
        score = float(average_precision_score(val_targets, val_probs)) 
        
        if score > best_score: 
            best_score = score 
            best_model = model 
            
        return score 

    sampler = optuna.samplers.TPESampler(seed=random_state) 
    study = optuna.create_study(direction='maximize', sampler=sampler) 
    study.optimize(objective, n_trials=n_trials) 

    if best_model is None: 
        raise RuntimeError('A otimização da GIN não produziu um modelo válido.') 

    return best_model, study.best_params


def predict_gin(model, graphs, batch_size=128):
    """Retorna probabilidades e rótulos na mesma ordem dos grafos recebidos."""
    if not graphs:
        raise ValueError("O conjunto de grafos para inferência está vazio.")

    device = next(model.parameters()).device
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    probabilities = []
    targets = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            probabilities.extend(model(batch).cpu().tolist())
            targets.extend(batch.y.reshape(-1).cpu().tolist())

    return probabilities, targets
