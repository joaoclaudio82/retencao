# Sistema de Previsão de Retenção de Estudantes

Projeto em Python que gera dados sintéticos de alunos em cursos online, treina modelos de Machine Learning para prever retenção e disponibiliza resultados (métricas, gráficos e artefatos) seguindo organização em camadas MVC (Model-View-Controller).

---

## 📂 Estrutura do Projeto

```
retencao/
├── app/
│   ├── controllers/           # Camada de controle (fluxo do pipeline)
│   │   └── training_controller.py
│   ├── api/                   # Definições de schemas e rotas FastAPI
│   │   ├── __init__.py
│   │   ├── routes.py
│   │   └── schemas.py
│   ├── models/                # Camada de modelo (dados, processamento, treino, avaliação, persistência)
│   │   ├── data.py
│   │   ├── preprocessing.py
│   │   ├── training.py
│   │   ├── evaluation.py
│   │   └── persistence.py
│   └── views/                 # Camada de visualização (console e gráficos)
│       ├── console.py
│       └── plotter.py
├── api/
│   └── main.py                # Instancia a FastAPI e registra as rotas
├── model3.py                  # Ponto de entrada do pipeline
├── requirements.txt           # Dependências
└── README.md                  # Este arquivo
```

- **Controllers:** Orquestram o pipeline completo (gerar dados → preparar → treinar → avaliar → salvar).
- **Models:** Implementam lógica de domínio: geração de dados sintéticos, pré-processamento (`ColumnTransformer`, `SMOTENC`), treinamento com `GridSearchCV`, avaliação, cálculo de importância e persistência dos artefatos.
- **Views:** Camada de saída. `ConsoleView` formata mensagens no terminal; `PlotView` gera e salva gráficos (`feature_importance.png`, `roc_curve.png`).

---

## 🚀 Como Executar

1. **Criar ambiente virtual (opcional, recomendado)**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. **Instalar dependências**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Rodar pipeline padrão**
   ```powershell
   python model3.py
   ```

4. **Parâmetros disponíveis**
   ```powershell
   python model3.py --n-samples 5000 --model random_forest --test-size 0.3 --output-dir artefatos --skip-plots
   ```

   | Parâmetro        | Descrição                                                     | Default        |
   |------------------|---------------------------------------------------------------|----------------|
   | `--n-samples`    | Quantidade de registros sintéticos gerados                     | `5000`         |
   | `--model`        | Modelo a ser treinado (`logistic` ou `random_forest`)          | `logistic`     |
   | `--test-size`    | Proporção do conjunto de teste                                 | `0.2`          |
   | `--output-dir`   | Diretório onde artefatos e datasets são salvos                 | `models`       |
   | `--skip-plots`   | Se presente, pula a geração de gráficos                        | *(desabilitado)* |

---

## 🛰️ Executando a API FastAPI

O projeto inclui uma API REST para treinar modelos sob demanda e gerar previsões (single ou batch).

1. **Instalar dependências (caso ainda não tenha feito)**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Ativar ambiente virtual**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. **Subir o servidor**
   ```powershell
   uvicorn api.main:app --reload
   ```

4. **Documentação interativa**
   - Acesse `http://127.0.0.1:8000/docs` para testar os endpoints (Swagger UI).
   - Outra opção é `http://127.0.0.1:8000/redoc`.

### Endpoints principais

| Método / Rota            | Descrição                                                                 |
|--------------------------|---------------------------------------------------------------------------|
| `POST /api/train`        | Executa o pipeline completo (gera dados, treina, avalia e salva artefatos)|
| `POST /api/predict/single` | Recebe um registro e devolve probabilidade + classe prevista              |
| `POST /api/predict/batch`  | Processa múltiplos registros e retorna a lista de previsões               |

> Observação: por padrão o modelo salvo em `models/retention_model_v2.pkl` é utilizado. Você pode informar outro caminho via `model_path` nas rotas de predição.

### Exemplos de payload

```json
POST /api/train
{
  "n_samples": 2000,
  "model": "random_forest",
  "test_size": 0.25,
  "output_dir": "models_api",
  "skip_plots": true
}
```

```json
POST /api/predict/single
{
  "data": {
    "idade": 28,
    "genero": "Masculino",
    "regiao": "Sudeste",
    "horas_estudo_semana": 10.5,
    "posts_forum": 2,
    "progresso_curso": 65.0,
    "media_quiz": 72.0,
    "dias_login_mes": 18,
    "videos_assistidos": 25,
    "exercicios_concluidos": 38
  }
}
```

---

## 📊 Saídas Geradas
Ao término, o pipeline informa tudo pelo console e grava arquivos no diretório especificado:

- `retention_model_v2.pkl`: pipeline completo (pré-processamento + modelo) em pickle.
- `model_metrics.json`: métricas em formato JSON.
- `student_data.csv`: dataset sintético utilizado no treinamento/avaliação.
- `feature_importance.png`: gráfico de importância das variáveis (quando habilitado).
- `roc_curve.png`: curva ROC (quando habilitado).

---

## 🧠 Como o Pipeline Funciona
1. **Geração de Dados** (`app/models/data.py`): cria informações demográficas, acadêmicas e de engajamento com correlações realistas, além da variável alvo (`retido`).
2. **Preparação** (`app/models/preprocessing.py`): separa treino/teste, identifica colunas numéricas/categóricas e constrói transformações com `ColumnTransformer + OneHotEncoder` e reamostragem (`SMOTENC` quando há categorias).
3. **Treinamento** (`app/models/training.py`): utiliza `GridSearchCV` com validação cruzada para encontrar o melhor modelo (`LogisticRegression` ou `RandomForest`), retornando métricas e features geradas.
4. **Avaliação** (`app/models/evaluation.py`): calcula Accuracy, Precision, Recall, F1, ROC AUC, Balanced Accuracy e MCC, além de matriz de confusão e relatório de classificação.
5. **Visualização** (`app/views`): formata mensagens no console e grava gráficos.
6. **Persistência** (`app/models/persistence.py`): salva modelo, métricas e dataset para reuso.

---

## ✅ Exemplo de Execução
```powershell
python model3.py --n-samples 500 --model logistic --skip-plots --output-dir output_test
```

Saída resumida (alterará conforme random seed e parâmetros):
```
SISTEMA DE PREVISÃO DE RETENÇÃO DE ESTUDANTES
...
Treinamento concluído: LOGISTIC
Melhores parâmetros: {'classifier__C': 0.01, 'classifier__max_iter': 1000, ...}
ROC AUC (Grid Search): 0.9215
ROC AUC (Cross-Validation): 0.9215 (+/- 0.0306)
...
Arquivos gerados:
  - Modelo: output_test\retention_model_v2.pkl
  - Métricas: output_test\model_metrics.json
  - Dataset: output_test\student_data.csv
```

---

## 📌 Observações
- Emojis foram removidos da saída para evitar erros de codificação no PowerShell (`cp1252`). Caso utilize um terminal UTF-8, é possível reintroduzi-los.
- O pipeline usa dados sintéticos; adaptações serão necessárias para dados reais (limpeza, tratamento de outliers, ajustes de hiperparâmetros etc.).
- `SMOTENC` só é aplicado quando há colunas categóricas; caso contrário, o pipeline recorre ao `SMOTE` padrão.

---

## 📄 Licença
Você é livre para modificar e utilizar este código em projetos próprios. Se publicá-lo, lembre-se de referenciar este repositório. Bom aprendizado! 😊

