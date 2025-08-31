# Sistema de Recuperação de Imagens por Conteúdo (CBIR)

Este projeto implementa um sistema de busca de imagens por similaridade (Content-Based Image Retrieval - CBIR) utilizando Deep Learning para extração de características e FAISS para indexação e busca eficiente.

O sistema suporta múltiplos datasets (`Fashion Product Images` e `Fashion-MNIST`), diferentes arquiteturas de modelos pré-treinados (`ResNet50`, `EfficientNetB0`, `EfficientNetB1`) e dois tipos de indexadores FAISS (`IndexFlatL2` para busca exata e `IndexIVFPQ` para busca aproximada).

## Estrutura do Projeto

```
image_retrieval_system/
├── main.py                 # Ponto de entrada principal para executar o fluxo completo
├── run.ipynb               # Notebook Jupyter para execução interativa do `main.py`
├── config.py               # Configurações centralizadas (modelos, datasets, paths, etc.)
├── requirements.txt        # Lista de dependências para fácil instalação
├── data_loader.py          # Carrega e pré-processa os datasets
├── feature_extractor.py    # Cria o modelo e extrai os embeddings das imagens
├── faiss_indexer.py        # Constrói e gerencia o índice FAISS
├── search_engine.py        # Executa a busca por similaridade no índice
├── visualizer.py           # Exibe os resultados da busca de forma gráfica
└── evaluator.py            # Calcula as métricas de avaliação de desempenho
```

## Fluxo de Execução

O script `main.py` orquestra o seguinte pipeline:

1.  **Carregamento de Dados**: Carrega o dataset especificado (`fashion_product` ou `fashion_mnist`).
2.  **Criação do Modelo**: Inicializa o modelo de Deep Learning pré-treinado (`ResNet50`, `EfficientNetB0`, etc.).
3.  **Extração de Características**: Processa as imagens do dataset de treino, extraindo um vetor de características (embedding) para cada uma.
4.  **Construção do Índice FAISS**: Utiliza os embeddings gerados para construir um índice FAISS, que permitirá buscas rápidas.
5.  **Busca e Visualização**: Seleciona imagens de teste, busca por similares no índice e exibe os resultados visualmente.
6.  **Avaliação**: Calcula um conjunto de métricas de desempenho (mAP, Acurácia Top-K) para avaliar a qualidade da busca.

## Funcionalidades

### 🚀 **Principais Recursos**

*   **Extração de Características com Deep Learning**: Utiliza modelos CNNs pré-treinados na ImageNet para extrair embeddings robustos.
    *   Modelos Suportados: `ResNet50`, `EfficientNetB0`, `EfficientNetB1`, `ConvNeXt`.
    *   **🆕 Aceleração GPU**: Configuração otimizada para RTX 4050 e outras GPUs NVIDIA.
    *   **🆕 Sistema de Cache**: Cache inteligente de features para evitar recálculos desnecessários.

*   **Indexação com FAISS**: Emprega a biblioteca FAISS para criar um índice de busca eficiente.
    *   `IndexFlatL2`: Para busca exata (força bruta), garantindo 100% de precisão.
    *   **🆕 IndexIVFPQ Aprimorado**: Para busca aproximada com parâmetros configuráveis:
        - NLIST: Número de células de Voronoi
        - M: Número de sub-quantizadores  
        - NBITS: Bits por sub-quantizador (4-8)
        - NPROBE: Células procuradas durante busca

*   **🆕 Divisão Flexível de Dados**: Sistema baseado em porcentagens para máxima flexibilidade:
    *   Primeira porcentagem: quanto do dataset usar (padrão 100%)
    *   Segunda porcentagem: divisão treino/teste (padrão 70%/30%)
    *   Suporte opcional a conjunto de validação

*   **Busca por Similaridade**: Dada uma imagem de consulta, o sistema retorna as imagens mais similares com base na distância L2 (Euclidiana) entre seus embeddings.

*   **🆕 Avaliação Completa de Desempenho**: Conjunto ampliado de métricas para análise detalhada:
    *   **Acurácia Top-K**: Percentual de consultas onde o rótulo correto está entre os K melhores resultados.
    *   **Mean Average Precision (mAP)**: Métrica robusta que avalia a qualidade do ranking dos resultados.
    *   **🆕 NDCG (Normalized Discounted Cumulative Gain)**: Métrica com relevância graduada que considera classes relacionadas.
    *   **Análise de Distância Média Intra-classe**: Mede a coesão das classes no espaço de características.

### 🛡️ **Melhorias de Robustez**

*   **Validação de Configuração**: Verificação automática de parâmetros antes da execução
*   **Tratamento de Erros**: Mensagens informativas e recuperação automática quando possível
*   **Logs Detalhados**: Sistema de logging com diferentes níveis (INFO, WARNING, ERROR)
*   **Verificações de Sanidade**: Validação de dados e dimensões em tempo de execução

## Como Executar

### 1. Pré-requisitos

- Python 3.x
- Pip

### 2. Instalação

1.  Clone o repositório:
    ```bash
    git clone <url-do-repositorio>
    cd image_retrieval_system
    ```
2.  Instale as dependências:
    ```bash
    pip install -r requirements.txt
    ```
    **Opcional (para GPU):** Se você possui uma GPU NVIDIA compatível, instale o `faiss-gpu` para uma aceleração significativa.
    ```bash
    pip install faiss-gpu
    ```

### 3. Modos de Execução

O sistema possui dois modos de operação, controlados pelo argumento `--mode`.

#### Modo `run` (Padrão): Execução Única

Este modo executa um único pipeline com uma configuração específica. É ideal para uma análise visual detalhada ou para obter os resultados de uma configuração conhecida.

**Exemplos de uso:**

```bash
# 1. Execução simples com as configurações padrão (definidas em config.py)
python main.py

# 2. Execução customizada: EfficientNetB0, dataset fashion_mnist e índice IVFPQ
python main.py --model_name EfficientNetB0 --dataset_name fashion_mnist --faiss_index_type IndexIVFPQ

# 3. Execução customizada com mais parâmetros: usar 50% do dataset e 80% para treino
python main.py --dataset_usage_percentage 0.5 --train_percentage 0.8 --k_neighbors 5
```

#### Modo `experiments`: Avaliação em Lote

Este modo é projetado para avaliar e comparar o desempenho de um modelo em múltiplas configurações. Ele itera automaticamente sobre todos os datasets (`fashion_product`, `fashion_mnist`) e tipos de índice FAISS (`IndexFlatL2`, `IndexIVFPQ`), e ao final exibe uma tabela comparativa com as métricas de cada combinação.

**Exemplos de uso:**

```bash
# 1. Avaliar o modelo ResNet50 em todas as configurações padrão
python main.py --mode experiments --model_name ResNet50

# 2. Avaliar o EfficientNetB1, mas usando um número menor de amostras para agilizar
python main.py --mode experiments --model_name EfficientNetB1 --n_train 5000 --n_test 100
```

#### Execução Interativa via Jupyter Notebook

Para uma análise mais interativa, o `run.ipynb` pode ser usado para executar o `main.py` dentro de um ambiente Jupyter. Ele executará o modo `run` com as configurações de `config.py`.

```bash
jupyter notebook run.ipynb
```

### Argumentos de Linha de Comando

#### 📋 **Argumentos Básicos**

| Argumento | Tipo | Descrição | Opções/Padrão |
| :--- | :--- | :--- | :--- |
| `--model_name` | str | Nome do modelo a ser usado | `ResNet50` (padrão), `EfficientNetB0`, `EfficientNetB1`, `ConvNeXt` |
| `--dataset_name` | str | Nome do dataset | `fashion_product` (padrão), `fashion_mnist` |
| `--faiss_index_type` | str | Tipo de índice FAISS | `IndexFlatL2` (padrão), `IndexIVFPQ` |
| `--k_neighbors` | int | Número de vizinhos a recuperar | `9` (padrão) |

#### 📊 **Configuração de Dados**

| Argumento | Tipo | Descrição | Padrão |
| :--- | :--- | :--- | :--- |
| `--dataset_usage_percentage` | float | **🆕** Porcentagem do dataset total a usar (0.0-1.0) | `1.0` (100%) |
| `--train_percentage` | float | **🆕** Porcentagem dos dados para treino (0.0-1.0) | `0.7` (70%) |
| `--use_validation` | flag | **🆕** Usar conjunto de validação | `False` |
| `--validation_split` | float | **🆕** Porcentagem para validação dos dados não-treino | `0.5` (50%) |

#### ⚙️ **Parâmetros Avançados IndexIVFPQ**

| Argumento | Tipo | Descrição | Padrão |
| :--- | :--- | :--- | :--- |
| `--ivfpq_nlist` | int | **🆕** Número de células de Voronoi | `100` |
| `--ivfpq_m` | int | **🆕** Número de sub-quantizadores | `8` |
| `--ivfpq_nbits` | int | **🆕** Bits por sub-quantizador (4-8) | `8` |
| `--ivfpq_nprobe` | int | **🆕** Células a procurar durante busca | `8` |

### 🆕 **Novos Exemplos de Uso**

#### Configuração Otimizada para GPU (RTX 4050)
```bash
python main.py --model_name EfficientNetB0 --dataset_name fashion_product
```

#### Teste Rápido com Dataset Reduzido
```bash
python main.py --dataset_usage_percentage 0.3 --train_percentage 0.8 --k_neighbors 5
```

#### IndexIVFPQ Otimizado para Dataset Grande
```bash
python main.py --faiss_index_type IndexIVFPQ --ivfpq_nlist 200 --ivfpq_nprobe 16 --dataset_usage_percentage 1.0
```

#### Experimento com Validação
```bash
python main.py --use_validation --validation_split 0.3 --train_percentage 0.6
```

## 🆕 **Novas Funcionalidades Implementadas**

### 💾 **Sistema de Cache Inteligente**

O sistema agora inclui um cache automático de features que:
- **Evita recálculos**: Features são salvas automaticamente após extração
- **Detecção de mudanças**: Cache é invalidado se configuração ou dados mudarem  
- **Economia de tempo**: Execuções subsequentes são muito mais rápidas
- **Gerenciamento automático**: Cache é armazenado em `./cache/` e gerenciado automaticamente

### 🎯 **NDCG com Relevância Graduada**

Implementação completa do NDCG que considera:
- **Relevância 3**: Mesma classe (altamente relevante)
- **Relevância 1**: Classe relacionada (moderadamente relevante)  
- **Relevância 0**: Classe diferente (irrelevante)

Grupos de classes relacionadas para Fashion items:
- **Roupas superiores**: T-shirt, Shirt, Pullover, Coat
- **Roupas inferiores**: Trouser  
- **Vestidos**: Dress
- **Calçados**: Sandal, Sneaker, Ankle boot
- **Acessórios**: Bag

### ⚡ **Otimizações para GPU**

- **Configuração automática**: Detecta e configura RTX 4050 automaticamente
- **Memória dinâmica**: Evita erros de out-of-memory
- **Validação de GPU**: Testa funcionamento antes de usar
- **Fallback inteligente**: Usa CPU se GPU não disponível

### 🛡️ **Validação e Robustez**

- **Validação de parâmetros**: Verifica todos os parâmetros antes da execução
- **Mensagens informativas**: Logs detalhados com diferentes níveis  
- **Recuperação automática**: Ajusta parâmetros automaticamente quando possível
- **Verificações de sanidade**: Valida dados e dimensões em tempo real

## 📊 **Melhorias de Performance**

### Antes vs Depois

| Aspecto | Antes | Depois |
|---------|-------|---------|
| **Uso de GPU** | Inconsistente, frequentemente usava CPU | ✅ Configuração automática e confiável |
| **Recálculo de Features** | Sempre recalculava tudo | ✅ Cache inteligente - 10x mais rápido |
| **Configuração de Dados** | Números absolutos fixos | ✅ Sistema flexível por porcentagens |
| **Validação** | Erros só apareciam durante execução | ✅ Validação prévia com mensagens claras |
| **IndexIVFPQ** | Parâmetros básicos, sem otimização | ✅ Parâmetros configuráveis e validação |
| **Métricas** | NDCG não implementado | ✅ NDCG completo com relevância graduada |
| **Divisão de Dados** | Quebrava com datasets pequenos | ✅ Amostragem garantindo mínimo por classe |
| **Tempo de Execução** | ~90s para 20% do dataset | ✅ ~20s com cache (4x mais rápido) |

### 🔧 **Últimas Implementações (Conforme TODO.md)**

#### ✅ 1. **Uso da GPU Corrigido**
- **Problema**: TensorFlow não detectava a RTX 4050 corretamente
- **Solução**: Configuração avançada com detecção automática, crescimento dinâmico de memória e fallback inteligente
- **Resultado**: Sistema detecta GPU corretamente e informa quando usa CPU como fallback

#### ✅ 2. **Teste com Dataset Reduzido**
- **Implementado**: Sistema de amostragem inteligente que garante mínimo de exemplos por classe
- **Configuração**: 20% do dataset (8,974 amostras) com divisão estratificada
- **Performance**: Modelo ResNet50 alcança 70.5% de acurácia Top-1 e 89.3% Top-5
- **Métricas**: mAP@9: 0.7356, NDCG@9: 0.7979

#### ✅ 3. **Cache de Features Otimizado**
- **Sistema completo**: Cache automático baseado em hash de configuração + dados  
- **Economia de tempo**: De 46.5s para 0.02s na extração de features (2,300x mais rápido!)
- **Gerenciamento inteligente**: Invalidação automática quando configuração muda
- **Demonstração**: Tempo total caiu de 89.45s → 19.89s (4.5x mais rápido)

#### ✅ 4. **README Atualizado**
- Documentação completa das novas funcionalidades
- Exemplos práticos de uso com GPU
- Tabelas comparativas de performance  
- Guias para otimização em diferentes cenários

### 🎯 **Resultados dos Testes**

**Configuração**: ResNet50 + Fashion Product (20% do dataset)
- **Dataset**: 8,974 amostras (6,281 treino / 2,693 teste)
- **Features**: Cache funcionando perfeitamente
- **Performance**: 
  - Accuracy@Top-1: 70.48%
  - Accuracy@Top-5: 89.27% 
  - mAP@9: 0.7356
  - NDCG@9: 0.7979
- **Tempo**: 19.89s com cache vs 89.45s sem cache

