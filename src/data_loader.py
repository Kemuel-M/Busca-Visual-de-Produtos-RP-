# src/data_loader.py
'''
Este módulo lida exclusivamente com o carregamento e pré-processamento dos dados.
'''

import os
import kagglehub
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import fashion_mnist
from PIL import Image

def load_data(config):
    """Função principal que carrega os dados com base na configuração."""
    if config.DATASET_NAME == 'fashion_product':
        return _load_fashion_product_data(config)
    elif config.DATASET_NAME == 'fashion_mnist':
        return _load_fashion_mnist_data(config)
    else:
        raise ValueError(f"Dataset '{config.DATASET_NAME}' não é suportado.")

def _split_data(df, config):
    """
    Realiza a amostragem e divisão do dataset de forma estratificada.
    
    1. Seleciona uma porcentagem do dataset total (`DATASET_USAGE_PERCENTAGE`),
       mantendo o balanceamento das classes.
    2. Divide os dados selecionados em conjuntos de treino e teste (`TRAIN_PERCENTAGE`),
       também de forma estratificada.
    3. Opcionalmente, divide os dados de teste em teste e validação.
    """
    print(f"\n[INFO] Configuração de divisão dos dados:")
    print(f"  - Dataset usage: {config.DATASET_USAGE_PERCENTAGE*100:.1f}%")
    print(f"  - Train percentage: {config.TRAIN_PERCENTAGE*100:.1f}%")
    print(f"  - Test percentage: {(1-config.TRAIN_PERCENTAGE)*100:.1f}%")
    if hasattr(config, 'USE_VALIDATION') and config.USE_VALIDATION:
        test_split = (1 - config.TRAIN_PERCENTAGE) * (1 - config.VALIDATION_SPLIT)
        val_split = (1 - config.TRAIN_PERCENTAGE) * config.VALIDATION_SPLIT
        print(f"  - Validation percentage: {val_split*100:.1f}%")
        print(f"  - Final test percentage: {test_split*100:.1f}%")

    # 1. Amostragem balanceada do dataset completo garantindo mínimo por classe
    if config.DATASET_USAGE_PERCENTAGE < 1.0:
        # Para garantir divisão estratificada, cada classe deve ter pelo menos 2 exemplos
        # então usamos um mínimo de exemplos por classe
        min_samples_per_class = max(2, int(1 / config.DATASET_USAGE_PERCENTAGE) if config.DATASET_USAGE_PERCENTAGE > 0 else 2)
        
        def sample_with_minimum(group):
            n_samples = max(min_samples_per_class, int(len(group) * config.DATASET_USAGE_PERCENTAGE))
            return group.sample(n=min(n_samples, len(group)), random_state=42)
        
        df_sampled = df.groupby('articleType', group_keys=False).apply(sample_with_minimum).reset_index(drop=True)
        print(f"[INFO] Usando {len(df_sampled)} de {len(df)} amostras ({len(df_sampled)/len(df)*100:.1f}%)")
        print(f"[INFO] Mínimo de {min_samples_per_class} exemplos por classe garantido")
    else:
        df_sampled = df
        print(f"[INFO] Usando todo o dataset: {len(df_sampled)} amostras")

    # 2. Divisão em treino e não-treino de forma estratificada
    if config.TRAIN_PERCENTAGE < 1.0:
        df_train, df_non_train = train_test_split(
            df_sampled,
            train_size=config.TRAIN_PERCENTAGE,
            random_state=42,
            stratify=df_sampled['articleType']
        )
        
        # 3. Opcionalmente, divide não-treino em teste e validação
        if hasattr(config, 'USE_VALIDATION') and config.USE_VALIDATION and len(df_non_train) > 10:
            df_test, df_val = train_test_split(
                df_non_train,
                train_size=(1 - config.VALIDATION_SPLIT),
                random_state=42,
                stratify=df_non_train['articleType']
            )
            print(f"[INFO] Divisão final: {len(df_train)} treino, {len(df_test)} teste, {len(df_val)} validação")
            return df_train.reset_index(drop=True), df_test.reset_index(drop=True), df_val.reset_index(drop=True)
        else:
            df_test = df_non_train
            
    else:
        df_train = df_sampled
        # Cria um df de teste vazio se o treino for 100%
        df_test = pd.DataFrame(columns=df_sampled.columns)

    print(f"[INFO] Divisão final: {len(df_train)} treino, {len(df_test)} teste")
    return df_train.reset_index(drop=True), df_test.reset_index(drop=True)

def _load_fashion_product_data(config):
    """Carrega e prepara o dataset 'Fashion Product Images' do Kaggle."""
    try:
        print("Baixando e preparando o dataset 'Fashion Product Images'...")
        path = kagglehub.dataset_download(config.KAGGLE_DATASET_PATH)
        
        styles_path = os.path.join(path, "styles.csv")
        images_dir = os.path.join(path, "images")
        
        # Verifica se os arquivos existem
        if not os.path.exists(styles_path):
            raise FileNotFoundError(f"Arquivo styles.csv não encontrado em: {styles_path}")
        if not os.path.exists(images_dir):
            raise FileNotFoundError(f"Diretório de imagens não encontrado: {images_dir}")
            
        df = pd.read_csv(styles_path, on_bad_lines='skip')
        
        if len(df) == 0:
            raise ValueError("Dataset vazio após carregar CSV")
        
        print(f"[INFO] Dataset carregado: {len(df)} amostras iniciais")

        df['image_path'] = df.apply(lambda row: os.path.join(images_dir, str(row['id']) + ".jpg"), axis=1)
        initial_count = len(df)
        df = df[df['image_path'].apply(os.path.exists)].reset_index(drop=True)
        missing_images = initial_count - len(df)
        
        if missing_images > 0:
            print(f"[WARNING] {missing_images} imagens não encontradas, restaram {len(df)} amostras")

        if len(df) == 0:
            raise ValueError("Nenhuma imagem encontrada no dataset")

        # Filtra classes com poucos exemplos para garantir que a divisão estratificada funcione
        value_counts = df['articleType'].value_counts()
        to_remove = value_counts[value_counts < 2].index
        if len(to_remove) > 0:
            print(f"[INFO] Removendo {len(to_remove)} classes com menos de 2 exemplos")
            df = df[~df['articleType'].isin(to_remove)]
        
        if len(df) == 0:
            raise ValueError("Nenhum dado restou após filtragem de classes")

        df_train, df_test = _split_data(df, config)

        print(f"[INFO] Dataset pronto: {len(df_train)} amostras de treino, {len(df_test)} de teste.")
        return df_train, df_test
        
    except Exception as e:
        print(f"[ERROR] Erro ao carregar dataset Fashion Product: {e}")
        raise

def _load_fashion_mnist_data(config):
    """Carrega e prepara o dataset 'Fashion-MNIST'."""
    try:
        print("Carregando e preparando o dataset 'Fashion-MNIST'...")
        (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
        
        # Valida dados carregados
        if len(x_train) == 0 or len(x_test) == 0:
            raise ValueError("Dados do Fashion-MNIST estão vazios")
        
        print(f"[INFO] Fashion-MNIST carregado: {len(x_train)} treino + {len(x_test)} teste = {len(x_train) + len(x_test)} total")
        
        # Combina os dados de treino e teste para uma divisão unificada
        x_full = np.concatenate((x_train, x_test))
        y_full = np.concatenate((y_train, y_test))
        
        df_full = pd.DataFrame({'image_data': list(x_full), 'articleType': y_full})

        class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                       'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
        df_full['articleType'] = df_full['articleType'].apply(lambda x: class_names[x])
        
        # Verifica se todas as classes estão presentes
        unique_classes = df_full['articleType'].nunique()
        print(f"[INFO] {unique_classes} classes únicas encontradas")
        
        if unique_classes != len(class_names):
            print(f"[WARNING] Esperadas {len(class_names)} classes, encontradas {unique_classes}")
        
        df_train, df_test = _split_data(df_full, config)
        
        print(f"[INFO] Dataset pronto: {len(df_train)} amostras de treino, {len(df_test)} de teste.")
        return df_train, df_test
        
    except Exception as e:
        print(f"[ERROR] Erro ao carregar dataset Fashion-MNIST: {e}")
        raise

# (O restante do arquivo permanece o mesmo)
debug_counter = {'count': 0}

def preprocess_image(image_input, img_size):
    """Pré-processa uma única imagem (path ou array) para o modelo."""
    if isinstance(image_input, str): 
        img = Image.open(image_input).convert('RGB')
    else: 
        img = Image.fromarray(image_input).convert('RGB')
        
    img = img.resize(img_size)
    img_array = np.array(img)
    
    if debug_counter['count'] < 3:
        print(f"[DEBUG] preprocess_image: Shape da imagem após conversão para RGB e resize: {img_array.shape}")
        debug_counter['count'] += 1

    return img_array
