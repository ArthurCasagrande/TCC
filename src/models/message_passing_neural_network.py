import config 
import numpy as np 
import optuna 
from sklearn.metrics import average_precision_score 
import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from torch_geometric.loader import DataLoader 
from torch_geometric.nn import NNConv, global_mean_pool 

random_state = config.RANDOM_SEED 
n_trials = config.NUM_TRIALS
max_epochs = config.MAX_EPOCHS

class MPNNNet(nn.Module): 
    """Arquitetura da Message Passing Neural Network (MPNN) em PyTorch Geometric.""" 
    
    def __init__( self, node_in_dim, edge_in_dim, hidden_dim, edge_dim, num_layers, dropout_rate, ):
        super(MPNNNet, self).__init__() 
        self.convs = nn.ModuleList() 
        self.dropout_rate = dropout_rate 

        # Projeção inicial do vetor do nó de entrada 
        self.node_emb = nn.Linear(node_in_dim, hidden_dim) 

        # Construção dos operadores NNConv com MLPs de arestas dedicados 
        in_d = hidden_dim 
        for _ in range(num_layers): 
            edge_network = nn.Sequential( 
                nn.Linear(edge_in_dim, edge_dim), 
                nn.ReLU(), 
                nn.Linear(edge_dim, in_d * hidden_dim), 
            ) 
            self.convs.append(NNConv(in_d, hidden_dim, nn=edge_network, aggr='mean')) 

        # Cabeçote de classificação final (MLP pós-pooling) 
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2) 
        self.fc2 = nn.Linear(hidden_dim // 2, 1) 

    def forward(self, data): 
        x, edge_index, edge_attr, batch = ( 
            data.x, data.edge_index, data.edge_attr, data.batch 
        ) 

        x = F.relu(self.node_emb(x)) 

        for conv in self.convs: 
            x = conv(x, edge_index, edge_attr) 

        x = F.relu(x) 
        x = F.dropout(x, p=self.dropout_rate, training=self.training) 

        # Agregação global (Readout / Global Pooling) 
        x = global_mean_pool(x, batch) 

        # Camadas densas finais 
        x = F.relu(self.fc1(x)) 
        x = F.dropout(x, p=self.dropout_rate, training=self.training) 
        x = torch.sigmoid(self.fc2(x)) 

        return x.squeeze(-1)

def build_mpnn_model(node_in_dim, edge_in_dim, hidden_dim, edge_dim, num_layers, dropout_rate):
    """Instancia o modelo MPNN.""" 
    
    torch.manual_seed(random_state) 
    return MPNNNet(node_in_dim, edge_in_dim, hidden_dim, edge_dim, num_layers, dropout_rate) 

def optimize_mpnn(train_graphs, val_graphs, n_trials=n_trials, max_epochs=max_epochs, random_state=random_state): 
    """Executa a otimização de hiperparâmetros da MPNN via Optuna focando na PR-AUC. As faixas de busca são fundamentadas na literatura (Gilmer 2017, Jiang 2021, Vishwakarma 2024). """ 
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    node_in_dim = train_graphs.num_node_features 
    edge_in_dim = (train_graphs.num_edge_features if train_graphs.num_edge_features > 0 else 1) 

    best_model = None 
    best_score = float('-inf') 

    def objective(trial): 
        nonlocal best_model, best_score 

        params = { 
            'num_layers': trial.suggest_int('num_layers', 2, 5), 
            'hidden_dim': trial.suggest_categorical('hidden_dim', [32, 64, 128, 256]), 
            'edge_dim': trial.suggest_categorical('edge_dim', [32, 64, 128, 256]), 
            'dropout': trial.suggest_float('dropout', 0.0, 0.5), 
            'lr': trial.suggest_float('lr', 1e-4, 1e-2, log=True), 
            'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True), 
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]) 
        }

        train_loader = DataLoader(train_graphs, batch_size=params['batch_size'], shuffle=True ) 
        val_loader = DataLoader(val_graphs, batch_size=params['batch_size'], shuffle=False ) 
        
        model = build_mpnn_model(
            node_in_dim, 
            edge_in_dim, 
            params['hidden_dim'], 
            params['edge_dim'], 
            params['num_layers'], 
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
        model.eval()
        val_probs = []
        val_targets = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                probs = model(batch)
                val_probs.extend(probs.cpu().numpy())
                val_targets.extend(batch.y.cpu().numpy())
        score = float(average_precision_score(val_targets, val_probs))
        
        if score > best_score:
            best_score = score
            best_model = model

        return score

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    if best_model is None:
        raise RuntimeError('A otimização da MPNN não produziu um modelo válido.')

    return best_model, study.best_params