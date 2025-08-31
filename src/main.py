# main.py
'''
O orquestrador principal, que une todas as partes.
'''
import os
import argparse
import time
import numpy as np
from config import Config
import data_loader, feature_extractor, faiss_indexer, search_engine, visualizer, evaluator

def main(config):
    """Função principal que executa o pipeline de recuperação de imagem."""
    
    # Configuração inicial do TensorFlow
    if not config.USE_CUDA:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        print("[INFO] GPU desabilitada via configuração")
    else:
        # Remove limitação de GPU se estiver configurado para usar
        if 'CUDA_VISIBLE_DEVICES' in os.environ:
            del os.environ['CUDA_VISIBLE_DEVICES']
        print("[INFO] GPU habilitada via configuração")
    
    # Valida a configuração antes de prosseguir
    try:
        config.validate()
    except ValueError as e:
        print(f"[FATAL] Erro na configuração: {e}")
        return
        
    print(config) # Imprime a configuração atual
    
    start_time_all = time.time()

    # 1. Carregamento e Pré-processamento dos Dados
    print("--- ETAPA 1: Carregamento de Dados ---")
    df_train, df_test = data_loader.load_data(config)
    
    # 2. Criação do Modelo de Extração de Características
    print("\n--- ETAPA 2: Criação do Modelo ---")
    model, preprocess_func = feature_extractor.create_model(config.MODEL_NAME, config.IMG_SIZE, config.USE_CUDA)
    
    # 3. Extração de Características (Embeddings)
    print("\n--- ETAPA 3: Extração de Características ---")
    start_time = time.time()
    train_features = feature_extractor.extract_features(model, preprocess_func, df_train, config, "train")
    print(f"Tempo de extração (treino): {time.time() - start_time:.2f} segundos")

    # 4. Construção do Índice FAISS
    print("\n--- ETAPA 4: Construção do Índice FAISS ---")
    index = faiss_indexer.build_index(train_features, config)

    # 5. Busca por Similaridade e Visualização
    print("\n--- ETAPA 5: Busca por Similaridade (Exemplos) ---")
    # Exemplo 1
    query_idx_1 = 100
    query_info_1 = df_test.iloc[query_idx_1]
    distances_1, indices_1 = search_engine.search_similar(query_info_1, model, preprocess_func, index, config)
    visualizer.show_results(query_info_1, df_train, distances_1, indices_1)
    
    # Exemplo 2
    query_idx_2 = 50
    query_info_2 = df_test.iloc[query_idx_2]
    distances_2, indices_2 = search_engine.search_similar(query_info_2, model, preprocess_func, index, config)
    visualizer.show_results(query_info_2, df_train, distances_2, indices_2)

    # 6. Avaliação
    print("\n--- ETAPA 6: Avaliação do Sistema ---")
    # Extrai features do conjunto de teste para avaliação em lote
    print("Extraindo características do conjunto de teste para avaliação...")
    
    # Limita o número de amostras para o MNIST para agilizar
    if config.DATASET_NAME == 'fashion_mnist':
        df_test_eval = df_test.head(config.MNIST_SAMPLE_EVAL).copy()
    else:
        df_test_eval = df_test
        
    test_features = feature_extractor.extract_features(model, preprocess_func, df_test_eval, config, "test")
    
    evaluator.evaluate(index, test_features, df_test_eval['articleType'], train_features, df_train['articleType'], config)
    
    end_time_all = time.time()
    print(f"Tempo total de execução do pipeline: {end_time_all - start_time_all:.2f} segundos")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Recuperação de Imagem com FAISS.")
    
    default_config = Config()

    parser.add_argument('--model_name', type=str, default=default_config.MODEL_NAME,
                        choices=default_config.MODEL_CHOICE,
                        help='Nome do modelo a ser usado.')
    parser.add_argument('--dataset_name', type=str, default=default_config.DATASET_NAME,
                        choices=default_config.DATASET_CHOICE,
                        help='Nome do dataset a ser usado.')
    parser.add_argument('--faiss_index_type', type=str, default=default_config.FAISS_INDEX_TYPE,
                        choices=default_config.FAISS_INDEX_CHOICE,
                        help='Tipo de índice FAISS a ser construído.')
    parser.add_argument('--dataset_usage_percentage', type=float, default=default_config.DATASET_USAGE_PERCENTAGE,
                        help='Porcentagem do dataset a ser usado (0.0 a 1.0).')
    parser.add_argument('--train_percentage', type=float, default=default_config.TRAIN_PERCENTAGE,
                        help='Porcentagem dos dados selecionados para treino (0.0 a 1.0).')
    parser.add_argument('--k_neighbors', type=int, default=default_config.K_NEIGHBORS,
                        help='Número de vizinhos a serem recuperados.')
    parser.add_argument('--use_validation', action='store_true', default=default_config.USE_VALIDATION,
                        help='Se deve usar conjunto de validação (divide dados de teste).')
    parser.add_argument('--validation_split', type=float, default=default_config.VALIDATION_SPLIT,
                        help='Porcentagem dos dados não-treino para validação (0.0 a 1.0).')
    parser.add_argument('--ivfpq_nlist', type=int, default=default_config.IVFPQ_NLIST,
                        help='IVFPQ: Número de células de Voronoi.')
    parser.add_argument('--ivfpq_m', type=int, default=default_config.IVFPQ_M,
                        help='IVFPQ: Número de sub-quantizadores.')
    parser.add_argument('--ivfpq_nbits', type=int, default=default_config.IVFPQ_NBITS,
                        help='IVFPQ: Bits por sub-quantizador (4-8).')
    parser.add_argument('--ivfpq_nprobe', type=int, default=default_config.IVFPQ_NPROBE,
                        help='IVFPQ: Número de células a procurar durante busca.')

    args = parser.parse_args()

    current_config = Config()
    current_config.MODEL_NAME = args.model_name
    current_config.DATASET_NAME = args.dataset_name
    current_config.FAISS_INDEX_TYPE = args.faiss_index_type
    current_config.DATASET_USAGE_PERCENTAGE = args.dataset_usage_percentage
    current_config.TRAIN_PERCENTAGE = args.train_percentage
    current_config.K_NEIGHBORS = args.k_neighbors
    current_config.USE_VALIDATION = args.use_validation
    current_config.VALIDATION_SPLIT = args.validation_split
    current_config.IVFPQ_NLIST = args.ivfpq_nlist
    current_config.IVFPQ_M = args.ivfpq_m
    current_config.IVFPQ_NBITS = args.ivfpq_nbits
    current_config.IVFPQ_NPROBE = args.ivfpq_nprobe

    main(current_config)