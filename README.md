# Classificação do nível de torra de grãos de café com filtros de Gabor

Projeto Final da disciplina de Processamento de Imagens.

## Equipe

- João Flávio Loureiro Silva

## Links

- Repositório com o código: https://github.com/flaviojfl/classificacao-torra-cafe
- Vídeo de apresentação: [PREENCHER]
- Dataset: https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224

## Abordagem

Abordagem clássica (extração de características e classificação) para separar
grãos de café em quatro classes: Green, Light, Medium e Dark.

1. **Filtros de Gabor:** 4 orientações e 3 comprimentos de onda (4, 8 e 16 px),
   aplicados aos canais L\*, a\* e b\*. De cada magnitude são extraídos a média
   e o desvio padrão (72 características).
2. **Momentos de cor:** média, desvio padrão e assimetria de cada canal
   (9 características).
3. **Classificadores:** SVM (kernels linear e RBF, com padronização) e Random
   Forest.
4. **Seleção:** busca em grade com validação cruzada estratificada de 5 partes
   somente no treino, métrica F1 macro e semente 42.

Foram comparados dois conjuntos de características: só Gabor (72) e Gabor com
momentos de cor (81).

## Dataset

Coffee Bean Dataset Resized (224 x 224), licença CC BY-SA 4.0, com 1600
arquivos (1200 em `train` e 400 em `test`). As 400 imagens de teste também
estavam na pasta de treino. Essas cópias e 6 repetidas internas são removidas
pelo notebook, restando 794 para treino e 400 para teste. O dataset não faz
parte do repositório.

## Resultados no conjunto de teste

Precisão, recall e F1 são médias macro.

| Classificador | Características | F1 validação | Acurácia | Precisão | Recall | F1 |
|---|---|---|---|---|---|---|
| SVM | Gabor | 99,25% | 99,25% | 99,27% | 99,25% | 99,25% |
| Random Forest | Gabor | 97,49% | 98,75% | 98,77% | 98,75% | 98,75% |
| SVM | Gabor + cor | 99,87% | 99,50% | 99,51% | 99,50% | 99,50% |
| Random Forest | Gabor + cor | 98,87% | 98,25% | 98,28% | 98,25% | 98,25% |

Modelo escolhido pela validação cruzada: SVM (RBF, C=10, gamma=0,01) com Gabor
e momentos de cor, com **acurácia de 99,50%** no teste. As matrizes de confusão
estão no notebook. A checagem de repetidas só detecta cópias exatas.

## Como executar

1. Abra `projeto_cafe.ipynb` no Google Colab.
2. Selecione **Ambiente de execução > Executar tudo**.
3. O dataset é baixado pelo próprio notebook com `kagglehub`. Não precisa de GPU.

Testes locais (opcional, no PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
```

## Arquivos

- `projeto_cafe.ipynb`: código completo e resultados.
- `tests/test_notebook.py`: testes das funções do notebook.
- `requirements.txt`: dependências para os testes locais.
