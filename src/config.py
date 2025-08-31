# src/config.py
'''
Aqui centralizamos todas as configurações para que sejam fáceis de alterar sem precisar mexer na lógica do código.
'''

class Config:
    """
    Classe que encapsula todas as configurações do projeto.
    Permite fácil acesso e modificação dos parâmetros.
    """
    # --- Configurações Gerais ---
    USE_CUDA = True  # Define se deve usar GPU (se disponível)
    GPU_MEMORY_GROWTH = True  # Crescimento dinâmico de memória GPU
    FORCE_GPU_USAGE = True  # Força tentativa de uso da GPU mesmo se houver avisos

    # --- Configurações do Dataset ---
    DATASET_CHOICE = ['fashion_mnist', 'fashion_product']
    DATASET_NAME = DATASET_CHOICE[1]

    # Configs para o 'fashion_product'
    KAGGLE_DATASET_PATH = "paramaggarwal/fashion-product-images-small"
    DATASET_USAGE_PERCENTAGE = 1.0  # Porcentagem do dataset total a ser usado (1.0 = 100%)
    TRAIN_PERCENTAGE = 0.7  # Porcentagem dos dados selecionados para treino (0.7 = 70%)
    # O restante (1 - TRAIN_PERCENTAGE) será dividido entre teste e validação
    USE_VALIDATION = False  # Se True, divide dados de teste: 50% teste, 50% validação
    VALIDATION_SPLIT = 0.5  # Porcentagem dos dados não-treino para validação

    # Configs para o 'fashion_mnist'
    MNIST_SAMPLE_EVAL = 1000 # Amostras para avaliação (para agilizar)

    # --- Configurações do Modelo e Imagem ---
    MODEL_CHOICE = ['ResNet50', 'EfficientNetB0', 'EfficientNetB1', 'ConvNeXt']
    MODEL_NAME = MODEL_CHOICE[0]

    # O tamanho da imagem é definido dinamicamente com base no dataset
    @property
    def IMG_SIZE(self):
        return (120, 120) if self.DATASET_NAME == 'fashion_product' else (72, 72)

    # --- Configurações de Extração e Busca ---
    BATCH_SIZE = 128
    K_NEIGHBORS = 9 # Número de vizinhos a serem recuperados na busca

    # --- Configurações do Índice FAISS ---
    FAISS_INDEX_CHOICE = ['IndexFlatL2', 'IndexIVFPQ']
    FAISS_INDEX_TYPE = FAISS_INDEX_CHOICE[0]
    
    # Parâmetros para IndexIVFPQ
    IVFPQ_NLIST = 100  # Número de células de Voronoi
    IVFPQ_M = 8      # Número de sub-quantizadores
    IVFPQ_NBITS = 8  # Bits por sub-quantizador (4-8 típicos)
    IVFPQ_NPROBE = 8  # Número de células a procurar durante busca (1-nlist)
    
    def validate(self):
        """Valida as configurações para evitar erros durante execução."""
        errors = []
        warnings = []
        
        # Validações básicas
        if not (0.0 < self.DATASET_USAGE_PERCENTAGE <= 1.0):
            errors.append(f"DATASET_USAGE_PERCENTAGE deve estar entre 0.0 e 1.0, valor atual: {self.DATASET_USAGE_PERCENTAGE}")
        
        if not (0.0 < self.TRAIN_PERCENTAGE <= 1.0):
            errors.append(f"TRAIN_PERCENTAGE deve estar entre 0.0 e 1.0, valor atual: {self.TRAIN_PERCENTAGE}")
            
        if hasattr(self, 'USE_VALIDATION') and self.USE_VALIDATION:
            if not (0.0 < self.VALIDATION_SPLIT < 1.0):
                errors.append(f"VALIDATION_SPLIT deve estar entre 0.0 e 1.0, valor atual: {self.VALIDATION_SPLIT}")
        
        if self.K_NEIGHBORS <= 0:
            errors.append(f"K_NEIGHBORS deve ser positivo, valor atual: {self.K_NEIGHBORS}")
            
        if self.BATCH_SIZE <= 0:
            errors.append(f"BATCH_SIZE deve ser positivo, valor atual: {self.BATCH_SIZE}")
        
        if self.MODEL_NAME not in self.MODEL_CHOICE:
            errors.append(f"MODEL_NAME deve ser um de {self.MODEL_CHOICE}, valor atual: {self.MODEL_NAME}")
            
        if self.DATASET_NAME not in self.DATASET_CHOICE:
            errors.append(f"DATASET_NAME deve ser um de {self.DATASET_CHOICE}, valor atual: {self.DATASET_NAME}")
            
        if self.FAISS_INDEX_TYPE not in self.FAISS_INDEX_CHOICE:
            errors.append(f"FAISS_INDEX_TYPE deve ser um de {self.FAISS_INDEX_CHOICE}, valor atual: {self.FAISS_INDEX_TYPE}")
        
        # Validações de IndexIVFPQ
        if self.FAISS_INDEX_TYPE == 'IndexIVFPQ':
            if self.IVFPQ_NLIST <= 0:
                errors.append(f"IVFPQ_NLIST deve ser positivo, valor atual: {self.IVFPQ_NLIST}")
            if self.IVFPQ_M <= 0:
                errors.append(f"IVFPQ_M deve ser positivo, valor atual: {self.IVFPQ_M}")
            if not (4 <= self.IVFPQ_NBITS <= 8):
                errors.append(f"IVFPQ_NBITS deve estar entre 4 e 8, valor atual: {self.IVFPQ_NBITS}")
            if not (1 <= self.IVFPQ_NPROBE <= self.IVFPQ_NLIST):
                errors.append(f"IVFPQ_NPROBE deve estar entre 1 e NLIST ({self.IVFPQ_NLIST}), valor atual: {self.IVFPQ_NPROBE}")
        
        # Avisos
        if self.DATASET_USAGE_PERCENTAGE < 0.1:
            warnings.append(f"DATASET_USAGE_PERCENTAGE muito baixo ({self.DATASET_USAGE_PERCENTAGE*100:.1f}%), pode afetar qualidade dos resultados")
        
        if self.TRAIN_PERCENTAGE > 0.9:
            warnings.append(f"TRAIN_PERCENTAGE muito alto ({self.TRAIN_PERCENTAGE*100:.1f}%), conjunto de teste pode ser pequeno")
        
        # Exibe resultados da validação
        if errors:
            print("\n[ERROR] Configuração inválida:")
            for error in errors:
                print(f"  - {error}")
            raise ValueError("Configuração contém erros. Corrija antes de continuar.")
        
        if warnings:
            print("\n[WARNING] Avisos de configuração:")
            for warning in warnings:
                print(f"  - {warning}")
        
        print("[INFO] Configuração validada com sucesso")
        return True

    def __str__(self):
        """Retorna uma representação em string das configurações para fácil visualização."""
        config_str = "--- Configurações Atuais ---\n"
        # Usamos vars(self) para obter os atributos da instância
        attrs = {**self.__class__.__dict__, **self.__dict__}
        for attr, value in attrs.items():
            if not attr.startswith('__') and not callable(value) and not isinstance(value, property):
                config_str += f"{attr}: {getattr(self, attr)}\n"
        return config_str

# Instância padrão que pode ser importada em outros módulos
default_config = Config()
