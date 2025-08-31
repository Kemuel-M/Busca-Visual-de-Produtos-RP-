# src/feature_extractor.py
'''
Responsável pela lógica do modelo de Deep Learning.
'''

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.applications import (
    EfficientNetB0, 
    EfficientNetB1, 
    ResNet50, 
    ConvNeXtTiny
)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Input
from tqdm import tqdm
from data_loader import preprocess_image
from feature_cache import feature_cache

from multiprocessing import Pool
from functools import partial
import psutil # Biblioteca para pegar número de cores


def create_model(model_name, img_size, use_cuda=True):
    """Cria o modelo de extração de características e a função de pré-processamento."""
    
    # Configuração avançada da GPU
    if use_cuda:
        # Remove limitações anteriores do CUDA
        import os
        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        
        # Lista GPUs disponíveis
        gpus = tf.config.list_physical_devices('GPU')
        print(f"\n[INFO] GPUs físicas detectadas: {len(gpus)}")
        
        if gpus:
            try:
                # Configura todas as GPUs com crescimento de memória
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                    print(f"[INFO] GPU configurada: {gpu.name}")
                
                # Define estratégia de colocação (permite GPU e CPU)
                tf.config.experimental.set_device_policy('warn_on_unplaced_ops')
                
                # Teste mais robusto da GPU
                print("[INFO] Testando funcionalidade da GPU...")
                with tf.device('/GPU:0'):
                    # Teste com operação mais complexa
                    test_matrix = tf.random.normal([1000, 1000])
                    result = tf.linalg.matmul(test_matrix, test_matrix)
                    print(f"[INFO] ✓ Teste GPU bem-sucedido - dispositivo: {result.device}")
                    print(f"[INFO] ✓ Resultado shape: {result.shape}")
                    
                # Verifica dispositivos lógicos
                logical_gpus = tf.config.list_logical_devices('GPU')
                print(f"[INFO] ✓ GPUs lógicas disponíveis: {len(logical_gpus)}")
                    
            except Exception as e:
                print(f"[WARNING] Erro na configuração da GPU: {e}")
                print("[WARNING] Tentando continuar - TensorFlow decidirá dispositivo...")
        else:
            print("\n[WARNING] Nenhuma GPU física encontrada.")
            print("[INFO] Verificando se drivers CUDA estão instalados...")
            print(f"[INFO] TensorFlow build com CUDA: {tf.test.is_built_with_cuda()}")
    else:
        # Força uso da CPU
        print("\n[INFO] GPU desabilitada por configuração.")
        tf.config.set_visible_devices([], 'GPU')

    K.set_image_data_format('channels_last')
    
    input_shape = (img_size[0], img_size[1], 3)

    print(f"\n[DEBUG] create_model: Tentando criar o modelo '{model_name}'.")
    print(f"[DEBUG] create_model: Keras image_data_format definido como: '{K.image_data_format()}'")
    print(f"[DEBUG] create_model: Shape de entrada definido para: {input_shape}")

    if model_name in ['EfficientNetB0', 'EfficientNetB1']:
        preprocess_func = tf.keras.applications.efficientnet.preprocess_input
    elif model_name == 'ResNet50':
        preprocess_func = tf.keras.applications.resnet.preprocess_input
    elif model_name == 'ConvNeXt':
        preprocess_func = tf.keras.applications.convnext.preprocess_input
    else:
        raise ValueError(f"Modelo '{model_name}' não suportado.")
    
    print(f"[DEBUG] create_model: Tensor de entrada explícito criado com shape: {input_shape}")

    if model_name == 'EfficientNetB0':
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'EfficientNetB1':
        base_model = EfficientNetB1(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == 'ConvNeXt':
        base_model = ConvNeXtTiny(weights='imagenet', include_top=False, input_shape=input_shape)
    else:
        raise ValueError(f"Modelo '{model_name}' não suportado.")

    
    # ETAPA 2: Construir a "cabeça" do seu modelo em cima da saída do modelo base.
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    
    # ETAPA 3: Criar o modelo final. A entrada é a entrada do modelo base, e a saída é a sua camada de pooling.
    model = Model(inputs=base_model.input, outputs=x)
    
    print(f"[DEBUG] create_model: Modelo construído com sucesso.")
    print(f"[DEBUG] create_model: Shape de entrada do modelo final: {model.input_shape}")
    print(f"[DEBUG] create_model: Shape de saída do modelo final: {model.output_shape}")
    
    return model, preprocess_func

# O resto do arquivo (função extract_features) permanece o mesmo
def extract_features_old(model, preprocess_func, df, config, dataset_type="train", use_cache=True):
    """
    Extrai características (embeddings) de um dataframe de imagens.
    
    Args:
        model: Modelo de deep learning
        preprocess_func: Função de pré-processamento
        df: Dataframe com imagens
        config: Configuração
        dataset_type: 'train', 'test', ou 'val'
        use_cache: Se deve usar sistema de cache
    
    Returns:
        Array numpy com features normalizadas
    """
    # Tenta carregar do cache primeiro
    if use_cache:
        cached_features = feature_cache.load_features(config, df, dataset_type)
        if cached_features is not None:
            return cached_features
    
    print(f"\n[INFO] Extraindo features para dataset '{dataset_type}'")
    num_images = len(df)
    features = []
    
    image_source_col = 'image_path' if 'image_path' in df.columns else 'image_data'

    # Configuração inteligente do dispositivo
    gpus_available = tf.config.list_physical_devices('GPU')
    logical_gpus = tf.config.list_logical_devices('GPU')
    
    # Decide o dispositivo com base na disponibilidade real
    if config.USE_CUDA and len(logical_gpus) > 0:
        device = '/GPU:0'
        print(f"[INFO] ✓ Usando GPU para extração: {gpus_available[0].name}")
        print(f"[INFO] ✓ GPUs lógicas: {len(logical_gpus)}")
    else:
        device = '/CPU:0'  
        print(f"[INFO] Usando CPU para extração (GPU não disponível)")

    # Estratégia de processamento otimizada
    print(f"[INFO] Processando {num_images} imagens em batches de {config.BATCH_SIZE}")
    
    for i in tqdm(range(0, num_images, config.BATCH_SIZE), desc=f"Extraindo Features ({dataset_type})"):
        batch_df = df.iloc[i : i + config.BATCH_SIZE]
        
        # Pré-processamento em CPU (mais eficiente para I/O)
        batch_images_preprocessed = [preprocess_image(src, config.IMG_SIZE) for src in batch_df[image_source_col]]
        batch_images_np = np.array(batch_images_preprocessed)
        
        # Aplica função de pré-processamento específica do modelo
        batch_ready_for_model = preprocess_func(batch_images_np)
        
        # Força o uso do dispositivo escolhido para inferência
        with tf.device(device):
            # Converte para tensor TensorFlow se usando GPU para melhor performance
            if config.USE_CUDA and len(logical_gpus) > 0:
                batch_tensor = tf.constant(batch_ready_for_model, dtype=tf.float32)
                batch_features = model(batch_tensor, training=False).numpy()  # Mais rápido que predict
            else:
                batch_features = model.predict(batch_ready_for_model, verbose=0)
                
        features.append(batch_features)

    features = np.vstack(features)
    
    norm_features = features / np.linalg.norm(features, axis=1, keepdims=True)
    
    # Salva no cache para uso futuro
    if use_cache:
        feature_cache.save_features(norm_features, config, df, dataset_type)
    
    return norm_features



def extract_features(model, preprocess_func, df, config, dataset_type="train", use_cache=True):
    """
    Extrai características (embeddings) de um dataframe de imagens de forma otimizada para CPU.
    """
    if use_cache:
        cached_features = feature_cache.load_features(config, df, dataset_type)
        if cached_features is not None:
            return cached_features
    
    print(f"\n[INFO] Extraindo features para dataset '{dataset_type}' (Otimizado para CPU)")
    num_images = len(df)
    features = []
    
    image_source_col = 'image_path' if 'image_path' in df.columns else 'image_data'

    # Define o dispositivo como CPU, já que não há GPU
    device = '/CPU:0'  
    print(f"[INFO] Usando CPU para extração.")

    # --- OTIMIZAÇÃO: CONFIGURA O PROCESSAMENTO PARALELO ---
    # Usa a maioria dos núcleos disponíveis, deixando alguns livres para o sistema
    num_workers = max(1, psutil.cpu_count(logical=False) - 2)
    print(f"[INFO] Usando {num_workers} processos para pré-processamento de imagens.")
    
    # Cria uma "piscina" de processos que será reutilizada
    with Pool(processes=num_workers) as pool:
        print(f"[INFO] Processando {num_images} imagens em lotes de {config.BATCH_SIZE}")
        
        for i in tqdm(range(0, num_images, config.BATCH_SIZE), desc=f"Extraindo Features ({dataset_type})"):
            batch_df = df.iloc[i : i + config.BATCH_SIZE]
            
            # --- OTIMIZAÇÃO: PRÉ-PROCESSAMENTO PARALELO ---
            # "congela" o argumento img_size para a função preprocess_image
            preprocess_with_size = partial(preprocess_image, img_size=config.IMG_SIZE)
            
            # Pega a lista de caminhos ou dados de imagem do lote
            image_sources = batch_df[image_source_col].tolist()

            # Mapeia a função de pré-processamento para todos os processos da piscina
            # Esta é a etapa que agora roda em paralelo
            batch_images_preprocessed = pool.map(preprocess_with_size, image_sources)
            
            # O resto do código continua como antes
            batch_images_np = np.array(batch_images_preprocessed)
            batch_ready_for_model = preprocess_func(batch_images_np)
            
            with tf.device(device):
                # Otimização 2: Chamar o modelo diretamente pode ser mais rápido que .predict()
                batch_tensor = tf.constant(batch_ready_for_model, dtype=tf.float32)
                batch_features = model(batch_tensor, training=False).numpy()
                    
            features.append(batch_features)

    features = np.vstack(features)
    norm_features = features / np.linalg.norm(features, axis=1, keepdims=True)
    
    if use_cache:
        feature_cache.save_features(norm_features, config, df, dataset_type)
    
    return norm_features
