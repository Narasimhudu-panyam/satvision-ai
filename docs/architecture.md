# Architecture notes

The `satvision_ai` package contains framework-independent data and evaluation code. Future model code can live in separate modules with explicit dataset, model, and metric interfaces; this phase has no training framework dependency. The command-line scripts are thin entry points. This layout leaves room for later research experiments and service integrations without adding FastAPI, Next.js, MLflow, Docker, or model-training systems now.
