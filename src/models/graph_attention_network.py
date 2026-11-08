import config 
import numpy as np 
import optuna 
from sklearn.metrics import average_precision_score 
import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from torch_geometric.loader import DataLoader 
from torch_geometric.nn import GATConv, global_mean_pool 

random_state = config.RANDOM_SEED 
n_trials = config.NUM_TRIALS
max_epochs = config.MAX_EPOCHS

class GATNet(nn.Module): 
    """Arquitetura da Graph Attention Network (GAT) em PyTorch Geometric.""" 

    def __init__(self, in_channels, hidden_dim, num_layers, heads, dropout_rate): 
        super(GATNet, self).__init__() 
        self.convs = nn.ModuleList() 
        self.dropout_rate = dropout_rate 

        # Primeira camada convolucional 
        self.convs.append( GATConv(in_channels, hidden_dim, heads=heads, concat=True) ) 

        # Camadas intermediárias 
        for _ in range(num_layers - 2): 
            self.convs.append( GATConv( hidden_dim * heads, hidden_dim, heads=heads, concat=True ) ) 

        # Última camada convolucional (média das cabeças de atenção) 
        self.convs.append( GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=False) ) 

        # Cabeçote de classificação final (MLP pós-pooling) 
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2) 
        self.fc2 = nn.Linear(hidden_dim // 2, 1) 

    def forward(self, data): 
        x, edge_index, batch = data.x, data.edge_index, data.batch 

        for conv in self.convs[:-1]: 
            x = conv(x, edge_index) 
            x = F.elu(x) 
            x = F.dropout(x, p=self.dropout_rate, training=self.training) 

        # Aplica a última camada convolucional 
        x = self.convs[-1](x, edge_index) 
        x = F.elu(x) 

        # Agregação global (Readout / Global Pooling) 
        x = global_mean_pool(x, batch) 

        # Camadas densas finais 
        x = F.relu(self.fc1(x)) 
        x = F.dropout(x, p=self.dropout_rate, training=self.training) 
        x = torch.sigmoid(self.fc2(x)) 

        return x.squeeze(-1) 

def build_gat_model(in_channels, hidden_dim, num_layers, heads, dropout_rate ): 
    """Instancia o modelo GAT.""" 
    
    torch.manual_seed(random_state) 
    return GATNet(in_channels, hidden_dim, num_layers, heads, dropout_rate) 

def optimize_gat(train_graphs, val_graphs, n_trials=n_trials, max_epochs=max_epochs, random_state=random_state ):
    """Executa a otimização de hiperparâmetros da GAT via Optuna focando na PR-AUC. 
    As faixas de busca são fundamentadas na literatura (Jiang 2021, Veličković 2018, Cai 2022). """ 
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    in_channels = train_graphs[0].num_node_features 
    
    best_model = None 
    best_score = float('-inf')

    def objective(trial): 
        nonlocal best_model, best_score 
        
        params = { 
            'num_layers': trial.suggest_int('num_layers', 2, 5), 
            'hidden_dim': trial.suggest_categorical( 'hidden_dim', [32, 64, 128, 256] ), 
            'heads': trial.suggest_categorical('heads', [2, 4, 8]), 
            'dropout': trial.suggest_float('dropout', 0.0, 0.5), 
            'lr': trial.suggest_float('lr', 1e-4, 1e-2, log=True), 
            'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True ), 
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128])
        } 
        
        train_loader = DataLoader(train_graphs, batch_size=params['batch_size'], shuffle=True) 
        val_loader = DataLoader(val_graphs, batch_size=params['batch_size'], shuffle=False ) 
        
        model = build_gat_model(
            in_channels, 
            params['hidden_dim'], 
            params['num_layers'], 
            params['heads'], 
            params['dropout']).to(device)
        
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'] )
        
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
        raise RuntimeError('A otimização da GAT não produziu um modelo válido.') 
    
    return best_model, study.best_params