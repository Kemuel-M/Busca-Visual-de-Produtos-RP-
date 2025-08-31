# src/faiss_indexer.py
'''
Lida com a criação e o gerenciamento do índice FAISS.
'''

import faiss
import numpy as np

def build_index(features, config):
    """Constrói um índice FAISS a partir dos vetores de características."""
    try:
        # Validações iniciais
        if features is None or len(features) == 0:
            raise ValueError("Features estão vazias ou None")
        
        if len(features.shape) != 2:
            raise ValueError(f"Features devem ter 2 dimensões, recebidas: {features.shape}")
        
        dimension = features.shape[1]
        num_vectors = features.shape[0]
        features = features.astype('float32')

        print(f"\n[INFO] Construindo índice FAISS do tipo '{config.FAISS_INDEX_TYPE}'")
        print(f"[INFO] Vetores: {num_vectors}, Dimensão: {dimension}")
        
        # Validações específicas do FAISS
        if dimension <= 0:
            raise ValueError(f"Dimensão deve ser positiva, recebida: {dimension}")
            
        if num_vectors < config.K_NEIGHBORS:
            print(f"[WARNING] Número de vetores ({num_vectors}) menor que K_NEIGHBORS ({config.K_NEIGHBORS})")
            print(f"[WARNING] Reduzindo K_NEIGHBORS para {num_vectors - 1}")
            config.K_NEIGHBORS = max(1, num_vectors - 1)

        # Se a GPU estiver disponível e configurada para uso, cria um índice de GPU
        if config.USE_CUDA and faiss.get_num_gpus() > 0:
            print(f"FAISS detectou {faiss.get_num_gpus()} GPUs. Usando a GPU 0.")
            res = faiss.StandardGpuResources()  # Recursos padrão da GPU
            
            if config.FAISS_INDEX_TYPE == 'IndexFlatL2':
                # Cria um índice de CPU primeiro
                cpu_index = faiss.IndexFlatL2(dimension)
                # Move o índice para a GPU
                index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                print("Usando busca exata com IndexFlatL2 na GPU.")
                index.add(features)
                
            elif config.FAISS_INDEX_TYPE == 'IndexIVFPQ':
                nlist = config.IVFPQ_NLIST
                m = config.IVFPQ_M
                nbits = config.IVFPQ_NBITS
                nprobe = config.IVFPQ_NPROBE
                
                # Validações específicas do IndexIVFPQ
                if dimension % m != 0:
                    raise ValueError(f"A dimensão do vetor ({dimension}) deve ser um múltiplo de 'm' ({m}) para IndexIVFPQ.")
                
                if nlist > num_vectors:
                    print(f"[WARNING] NLIST ({nlist}) maior que número de vetores ({num_vectors})")
                    nlist = max(1, num_vectors // 4)  # Ajuste heurístico
                    print(f"[WARNING] Ajustando NLIST para {nlist}")
                    # Ajusta também nprobe se necessário
                    if nprobe > nlist:
                        nprobe = min(nprobe, nlist)
                        print(f"[WARNING] Ajustando NPROBE para {nprobe}")
                
                if num_vectors < nlist * 10:
                    print(f"[WARNING] Poucos vetores para treinar IndexIVFPQ eficientemente")
                    print(f"[WARNING] Recomendado: pelo menos {nlist * 10} vetores, atual: {num_vectors}")
                
                # O quantizador roda na CPU
                quantizer = faiss.IndexFlatL2(dimension)
                
                # O índice IVFPQ é criado na CPU primeiro com parâmetros melhorados
                cpu_index = faiss.IndexIVFPQ(quantizer, dimension, nlist, m, nbits)
                cpu_index.nprobe = nprobe  # Define número de células a procurar
                
                # Move o índice para a GPU
                index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                
                print(f"[INFO] Usando busca aproximada com IndexIVFPQ na GPU:")
                print(f"[INFO]   - NLIST: {nlist} células")
                print(f"[INFO]   - M: {m} sub-quantizadores") 
                print(f"[INFO]   - NBITS: {nbits} bits por sub-quantizador")
                print(f"[INFO]   - NPROBE: {nprobe} células procuradas na busca")
                print("[INFO] Treinando o índice...")
                index.train(features)
                print("[INFO] Adicionando vetores ao índice...")
                index.add(features)
                
            else:
                raise ValueError(f"Tipo de índice FAISS '{config.FAISS_INDEX_TYPE}' não é suportado na GPU.")
                
        # Fallback para CPU se a GPU não estiver disponível ou não for solicitada
        else:
            print("Usando CPU para o índice FAISS.")
            if config.FAISS_INDEX_TYPE == 'IndexFlatL2':
                index = faiss.IndexFlatL2(dimension)
                print("Usando busca exata com IndexFlatL2.")
                index.add(features)
                
            elif config.FAISS_INDEX_TYPE == 'IndexIVFPQ':
                nlist = config.IVFPQ_NLIST
                m = config.IVFPQ_M
                nbits = config.IVFPQ_NBITS
                nprobe = config.IVFPQ_NPROBE
                
                # Mesmas validações da versão GPU
                if dimension % m != 0:
                    raise ValueError(f"A dimensão do vetor ({dimension}) deve ser um múltiplo de 'm' ({m}) para IndexIVFPQ.")
                
                if nlist > num_vectors:
                    print(f"[WARNING] NLIST ({nlist}) maior que número de vetores ({num_vectors})")
                    nlist = max(1, num_vectors // 4)
                    print(f"[WARNING] Ajustando NLIST para {nlist}")
                    # Ajusta também nprobe se necessário
                    if nprobe > nlist:
                        nprobe = min(nprobe, nlist)
                        print(f"[WARNING] Ajustando NPROBE para {nprobe}")
                
                if num_vectors < nlist * 10:
                    print(f"[WARNING] Poucos vetores para treinar IndexIVFPQ eficientemente")
                    print(f"[WARNING] Recomendado: pelo menos {nlist * 10} vetores, atual: {num_vectors}")
                    
                quantizer = faiss.IndexFlatL2(dimension)
                index = faiss.IndexIVFPQ(quantizer, dimension, nlist, m, nbits)
                index.nprobe = nprobe  # Define número de células a procurar
                
                print(f"[INFO] Usando busca aproximada com IndexIVFPQ na CPU:")
                print(f"[INFO]   - NLIST: {nlist} células")
                print(f"[INFO]   - M: {m} sub-quantizadores") 
                print(f"[INFO]   - NBITS: {nbits} bits por sub-quantizador")
                print(f"[INFO]   - NPROBE: {nprobe} células procuradas na busca")
                print("[INFO] Treinando o índice...")
                index.train(features)
                print("[INFO] Adicionando vetores ao índice...")
                index.add(features)
                
            else:
                raise ValueError(f"Tipo de índice FAISS '{config.FAISS_INDEX_TYPE}' não é suportado.")

            # Verifica se o índice foi construído corretamente
            if index.ntotal != num_vectors:
                print(f"[WARNING] Esperados {num_vectors} vetores, índice contém {index.ntotal}")

            print(f"[INFO] Índice construído com sucesso. Total de vetores: {index.ntotal}")
            return index
        
    except Exception as e:
        print(f"[ERROR] Erro ao construir índice FAISS: {e}")
        raise

