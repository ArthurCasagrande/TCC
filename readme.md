# Predição de atividade molecular

Projeto de TCC para comparar modelos de aprendizado de máquina na triagem de moléculas com atividade experimental contra HIV e SARS-CoV-2. O pipeline baixa e prepara os datasets, audita os dados, otimiza e avalia modelos, registra recursos computacionais e gera tabelas e gráficos para análise dos resultados.

## Modelos e datasets

| Modelo | Representação molecular |
| --- | --- |
| XGBoost | Fingerprint ECFP4 (2048 bits) |
| MLP | Fingerprint ECFP4 (2048 bits) |
| GIN | Grafo molecular (GINE) |

Datasets: `HIV` e `SARSCoV2_InVitro` (SARS-CoV-2 In Vitro). Os dados são divididos em treino, validação e teste pelo método scaffold, nas proporções 80/10/10.

## Hardware e tempos de referência

Os experimentos foram executados em uma máquina com **Intel Core i5-7300HQ** (4 núcleos/4 threads), **16 GiB de RAM** e **NVIDIA GeForce GTX 1050** (4 GiB de VRAM), com PyTorch 2.4.1 + CUDA 12.1. Os tempos abaixo são aproximados e correspondem ao experimento completo, com 3 runs e 12 trials por run:

| Modelo | HIV | SARS-CoV-2 In Vitro |
| --- | ---: | ---: |
| GIN | 4 h | 6 min |
| MLP | 35 min | 2 min |
| XGBoost | 7 min | 1 min |

Os tempos variam conforme a carga do sistema e o ambiente de execução; servem apenas como referência para esta máquina.

## Requisitos

Use Python e instale as dependências em um ambiente virtual. No exemplo abaixo, o ambiente do projeto é `venv`:

```bash
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
```

Para executar modelos na GPU, o PyTorch instalado deve ser compatível com a versão de CUDA e o hardware disponíveis.

## Pipeline

Execute as etapas nesta ordem:

1. **Preparar os dados.** Baixa os datasets, cria as divisões e gera fingerprints, grafos e metadados alinhados às moléculas em `data/processed/`.
2. **Auditar os dados.** Exibe contagens, distribuição de classes, qualidade dos SMILES/rótulos, duplicatas e quantidades após o pré-processamento.
3. **Executar os experimentos.** Para cada combinação de modelo e dataset, faz busca de hiperparâmetros usando treino e validação, treina o modelo final em treino + validação e avalia uma única vez no teste. Por padrão, cada experimento tem 3 runs, 12 trials por run e até 60 épocas por trial de MLP/GIN. Os resultados finais de generalização são as métricas no teste.
4. **Consolidar resultados.** Seleciona uma execução concluída para cada combinação modelo/dataset e gera as tabelas e gráficos agregados.

### 1. Preparação e auditoria

```bash
./venv/bin/python prepare_data.py
./venv/bin/python -m src.analysis.dataset_audit
```

A auditoria pode ser limitada a um dataset:

```bash
./venv/bin/python -m src.analysis.dataset_audit --dataset HIV
```

### 2. Experimentos

Execute os seis experimentos (os argumentos são `--model xgb|mlp|gin` e `--dataset HIV|SARSCoV2_InVitro`):

```bash
./venv/bin/python main.py --model xgb --dataset HIV
./venv/bin/python main.py --model mlp --dataset HIV
./venv/bin/python main.py --model gin --dataset HIV
./venv/bin/python main.py --model xgb --dataset SARSCoV2_InVitro
./venv/bin/python main.py --model mlp --dataset SARSCoV2_InVitro
./venv/bin/python main.py --model gin --dataset SARSCoV2_InVitro
```

Parâmetros como número de runs, trials e limite de épocas podem ser alterados com `--runs`, `--trials` e `--max-epochs`. Para ativar o MedianPruner em MLP/GIN, use `--median-pruner`; para desativá-lo explicitamente, use `--no-median-pruner`.

Cada experimento cria uma pasta em `results/experiments/<dataset>/<modelo>/<id>/`, contendo logs, hiperparâmetros, modelo treinado, predições de teste, métricas e CSVs-fonte para relatórios. Os CSVs-fonte são gerados automaticamente ao concluir o experimento.

### 3. Tabelas e gráficos agregados

Copie os três CSVs-fonte de **uma execução escolhida para cada uma das seis combinações** para `results/experiments/report_inputs/`. Cada pasta de experimento contém os CSVs de tabela preditiva, custo computacional e dados das curvas PR. O agregador espera exatamente uma execução por combinação.

```bash
mkdir -p results/experiments/report_inputs
# Copie os três CSVs-fonte de cada uma das seis pastas de experimento escolhidas.
./venv/bin/python -m src.analysis.aggregate_experiment_reports
```

As tabelas consolidadas e os gráficos vetoriais SVG/PDF são salvos em `results/experiments/aggregated_reports/`. A tabela de custo separa tempo e picos de memória por fase (otimização, treino definitivo e inferência). Os gráficos de trade-off comparam AP com tempo de treino, tempo de otimização + treino e os picos máximos de RAM e VRAM entre as fases do pipeline. Também são gerados comparação de PR-AUC e curvas Precisão-Revocação para ambos os datasets.

Para gerar novamente os CSVs-fonte de um experimento já concluído:

```bash
./venv/bin/python -m src.analysis.experiment_report \
  --experiment-dir results/experiments/<dataset>/<modelo>/<id>
```
