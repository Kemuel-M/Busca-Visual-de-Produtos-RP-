# src/feature_cache.py
"""
Sistema de cache para features extraídas.
Evita recalcular features quando a configuração não mudou.
"""

import os
import pickle
import hashlib
import numpy as np
from typing import Optional, Dict, Any

class FeatureCache:
    """Gerencia cache de features extraídas."""
    
    def __init__(self, cache_dir: str = "cache"):
        """
        Inicializa o sistema de cache.
        
        Args:
            cache_dir: Diretório onde salvar os arquivos de cache
        """
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
    def _generate_cache_key(self, config, df_info: Dict[str, Any]) -> str:
        """
        Gera uma chave única baseada na configuração e dados.
        
        Args:
            config: Objeto de configuração
            df_info: Informações sobre o dataframe (tamanho, hash dos caminhos, etc.)
            
        Returns:
            String única para identificar este conjunto de features
        """
        # Extrai configurações relevantes para features
        config_data = {
            'MODEL_NAME': config.MODEL_NAME,
            'IMG_SIZE': config.IMG_SIZE,
            'DATASET_NAME': config.DATASET_NAME,
            'DATASET_USAGE_PERCENTAGE': config.DATASET_USAGE_PERCENTAGE,
            'TRAIN_PERCENTAGE': config.TRAIN_PERCENTAGE,
            'BATCH_SIZE': config.BATCH_SIZE,
        }
        
        # Combina configuração com informações do dataset
        cache_data = {**config_data, **df_info}
        
        # Cria hash MD5 da combinação
        cache_str = str(sorted(cache_data.items()))
        cache_hash = hashlib.md5(cache_str.encode()).hexdigest()
        
        return cache_hash
    
    def _get_dataframe_info(self, df) -> Dict[str, Any]:
        """
        Extrai informações do dataframe para usar na chave de cache.
        
        Args:
            df: Dataframe com os dados
            
        Returns:
            Dicionário com informações relevantes
        """
        info = {
            'length': len(df),
            'columns': sorted(df.columns.tolist()),
        }
        
        # Para fashion_product, usa hash dos caminhos das imagens
        if 'image_path' in df.columns:
            paths = df['image_path'].tolist()
            paths_str = ''.join(sorted(paths))
            info['paths_hash'] = hashlib.md5(paths_str.encode()).hexdigest()[:10]
        
        # Para fashion_mnist, usa hash das labels (assume que dados são estáveis)
        elif 'articleType' in df.columns:
            labels = df['articleType'].tolist()
            labels_str = ''.join(sorted(map(str, labels)))
            info['labels_hash'] = hashlib.md5(labels_str.encode()).hexdigest()[:10]
            
        return info
    
    def _get_cache_filepath(self, cache_key: str, dataset_type: str) -> str:
        """
        Gera o caminho completo do arquivo de cache.
        
        Args:
            cache_key: Chave única do cache
            dataset_type: 'train', 'test', ou 'val'
            
        Returns:
            Caminho do arquivo de cache
        """
        filename = f"features_{dataset_type}_{cache_key}.pkl"
        return os.path.join(self.cache_dir, filename)
    
    def save_features(self, features: np.ndarray, config, df, dataset_type: str = "train"):
        """
        Salva features no cache.
        
        Args:
            features: Array numpy com as features
            config: Configuração usada para extrair as features
            df: Dataframe correspondente
            dataset_type: Tipo do dataset ('train', 'test', 'val')
        """
        try:
            df_info = self._get_dataframe_info(df)
            cache_key = self._generate_cache_key(config, df_info)
            cache_filepath = self._get_cache_filepath(cache_key, dataset_type)
            
            cache_data = {
                'features': features,
                'config_info': {
                    'MODEL_NAME': config.MODEL_NAME,
                    'IMG_SIZE': config.IMG_SIZE,
                    'DATASET_NAME': config.DATASET_NAME,
                },
                'df_info': df_info,
                'dataset_type': dataset_type,
                'feature_shape': features.shape
            }
            
            with open(cache_filepath, 'wb') as f:
                pickle.dump(cache_data, f)
                
            print(f"[CACHE] Features salvas: {cache_filepath}")
            print(f"[CACHE] Shape: {features.shape}, Tipo: {dataset_type}")
            
        except Exception as e:
            print(f"[CACHE WARNING] Erro ao salvar cache: {e}")
    
    def load_features(self, config, df, dataset_type: str = "train") -> Optional[np.ndarray]:
        """
        Carrega features do cache se existirem e forem válidas.
        
        Args:
            config: Configuração atual
            df: Dataframe correspondente
            dataset_type: Tipo do dataset ('train', 'test', 'val')
            
        Returns:
            Array numpy com features ou None se não encontradas/inválidas
        """
        try:
            df_info = self._get_dataframe_info(df)
            cache_key = self._generate_cache_key(config, df_info)
            cache_filepath = self._get_cache_filepath(cache_key, dataset_type)
            
            if not os.path.exists(cache_filepath):
                print(f"[CACHE] Cache não encontrado: {dataset_type}")
                return None
                
            with open(cache_filepath, 'rb') as f:
                cache_data = pickle.load(f)
            
            # Valida se o cache é compatível
            if (cache_data['df_info'] == df_info and 
                cache_data['dataset_type'] == dataset_type and
                len(cache_data['features']) == len(df)):
                
                print(f"[CACHE] Features carregadas do cache: {dataset_type}")
                print(f"[CACHE] Shape: {cache_data['feature_shape']}")
                return cache_data['features']
            else:
                print(f"[CACHE] Cache inválido, será recalculado: {dataset_type}")
                return None
                
        except Exception as e:
            print(f"[CACHE WARNING] Erro ao carregar cache: {e}")
            return None
    
    def clear_cache(self):
        """Remove todos os arquivos de cache."""
        try:
            for filename in os.listdir(self.cache_dir):
                if filename.startswith('features_') and filename.endswith('.pkl'):
                    filepath = os.path.join(self.cache_dir, filename)
                    os.remove(filepath)
                    print(f"[CACHE] Removido: {filename}")
        except Exception as e:
            print(f"[CACHE WARNING] Erro ao limpar cache: {e}")
    
    def list_cache_files(self):
        """Lista arquivos de cache existentes."""
        try:
            cache_files = [f for f in os.listdir(self.cache_dir) 
                          if f.startswith('features_') and f.endswith('.pkl')]
            
            if cache_files:
                print(f"[CACHE] Arquivos encontrados ({len(cache_files)}):")
                for f in sorted(cache_files):
                    filepath = os.path.join(self.cache_dir, f)
                    size_mb = os.path.getsize(filepath) / (1024 * 1024)
                    print(f"  - {f} ({size_mb:.1f} MB)")
            else:
                print("[CACHE] Nenhum arquivo de cache encontrado")
                
        except Exception as e:
            print(f"[CACHE WARNING] Erro ao listar cache: {e}")

# Instância global para facilitar uso
feature_cache = FeatureCache()