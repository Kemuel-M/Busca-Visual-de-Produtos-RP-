# src/search_engine.py
'''
Contém a lógica para realizar uma busca.
'''

import time
import numpy as np
from data_loader import preprocess_image

def search_similar(query_info, model, preprocess_func, index, config):
    """
    Busca por k imagens similares a uma imagem de consulta.
    
    Args:
        query_info (pd.Series): Linha do dataframe contendo a info da imagem de consulta.
        model: O modelo extrator de características.
        preprocess_func: A função de pré-processamento do modelo.
        index: O índice FAISS.
        config: O objeto de configuração.

    Returns:
        Tuple: (distâncias, índices) dos vizinhos mais próximos.
    """
    # Determina a fonte da imagem
    image_source = query_info['image_path'] if 'image_path' in query_info else query_info['image_data']

    # Extrai características da imagem de consulta
    query_img_np = np.array([preprocess_image(image_source, config.IMG_SIZE)])
    query_features = model.predict(preprocess_func(query_img_np), verbose=0)
    query_features_norm = query_features / np.linalg.norm(query_features, axis=1, keepdims=True)

    # Realiza a busca
    start_time = time.time()
    distances, indices = index.search(query_features_norm.astype('float32'), config.K_NEIGHBORS)
    end_time = time.time()

    print(f"Busca por {config.K_NEIGHBORS} vizinhos concluída em {end_time - start_time:.5f} segundos.")
    return distances[0], indices[0]