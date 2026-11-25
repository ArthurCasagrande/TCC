Para consolidar os resultados finais, copie os CSVs das seis combinações para results/experiments/report_inputs/ e execute ./venv-local/bin/python -m src.analysis.aggregate_experiment_reports. As tabelas e gráficos SVG/PDF serão salvos em results/experiments/aggregated_reports/

./venv-local/bin/python main.py --model mlp --dataset SARSCoV2_InVitro --no-median-pruner


Duração dos experimentos:
- GIN + HIV: 4h
- MLP + HIV: 35m
- XGB + HIV: 7m

- GIN + COV: 6m
- MLP + COV: 2m
- XGB + COV: 1m