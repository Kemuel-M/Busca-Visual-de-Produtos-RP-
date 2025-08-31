# src/evaluator.py
'''
Responsável pela avaliação do sistema de recuperação de imagens.
'''

import numpy as np
import pandas as pd
from tqdm import tqdm

def _calculate_ap(query_label, retrieved_labels):
    """Calcula a Precisão Média (AP) para uma única consulta."""
    hits = 0
    precision_sum = 0
    for i, label in enumerate(retrieved_labels):
        if label == query_label:
            hits += 1
            precision_sum += hits / (i + 1)
    
    if hits == 0:
        return 0.0
    return precision_sum / hits

def mean_average_precision(faiss_index, test_features, test_labels, train_labels, config):
    """Calcula o Mean Average Precision (mAP)."""
    print(f"\nCalculando mAP@{config.K_NEIGHBORS} para {len(test_labels)} amostras...")
    
    aps = []
    _, all_indices = faiss_index.search(test_features.astype('float32'), config.K_NEIGHBORS)

    for i in tqdm(range(len(test_labels)), desc="Calculando mAP"):
        query_label = test_labels.iloc[i]
        retrieved_labels = train_labels.iloc[all_indices[i]].tolist()
        ap = _calculate_ap(query_label, retrieved_labels)
        aps.append(ap)
        
    map_score = np.mean(aps)
    print(f"mAP@{config.K_NEIGHBORS}: {map_score:.4f}")
    return map_score

def top_k_accuracy(faiss_index, test_features, test_labels, train_labels, k):
    """Calcula a acurácia Top-K."""
    _, indices = faiss_index.search(test_features.astype('float32'), k)
    
    correct_predictions = 0
    for i in range(len(test_labels)):
        query_label = test_labels.iloc[i]
        retrieved_labels = train_labels.iloc[indices[i]].tolist()
        if query_label in retrieved_labels:
            correct_predictions += 1
            
    accuracy = (correct_predictions / len(test_labels)) * 100
    return accuracy

def average_distance_analysis(train_features, train_labels):
    """Analisa a distância média intra-classe."""
    print("\nAnalisando a distância média intra-classe...")
    
    labels_s = pd.Series(train_labels)
    unique_labels = labels_s.unique()
    avg_distances = []

    for label in tqdm(unique_labels, desc="Análise de Distância"):
        class_indices = labels_s[labels_s == label].index
        class_features = train_features[class_indices]
        
        if len(class_features) > 1:
            sample_size = min(len(class_features), 100)
            if len(class_features) > sample_size:
                sample_indices = np.random.choice(len(class_features), sample_size, replace=False)
                class_features = class_features[sample_indices]

            sum_sq = np.sum(class_features**2, axis=1)
            dist_sq = sum_sq[:, np.newaxis] + sum_sq[np.newaxis, :] - 2 * np.dot(class_features, class_features.T)
            dist_sq = np.maximum(dist_sq, 0)
            distances = np.sqrt(dist_sq)
            
            upper_tri_indices = np.triu_indices(len(distances), k=1)
            if len(upper_tri_indices[0]) > 0:
                avg_dist = np.mean(distances[upper_tri_indices])
                avg_distances.append(avg_dist)

    if not avg_distances:
        print("Não foi possível calcular a distância média (nenhuma classe com mais de 1 membro?).")
        return 0.0

    overall_avg_dist = np.mean(avg_distances)
    print(f"Distância média intra-classe (L2): {overall_avg_dist:.4f}")
    return overall_avg_dist

def _dcg_at_k(r, k):
    """Calcula o DCG (Discounted Cumulative Gain) at k."""
    r = np.asarray(r)[:k]
    if r.size:
        return r[0] + np.sum(r[1:] / np.log2(np.arange(2, r.size + 1)))
    return 0.0

def _ndcg_at_k(r, k):
    """Calcula o NDCG (Normalized DCG) at k."""
    dcg = _dcg_at_k(r, k)
    idcg = _dcg_at_k(sorted(r, reverse=True), k)
    if idcg == 0:
        return 0.0
    return dcg / idcg

def ndcg(faiss_index, test_features, test_labels, train_labels, config):
    """
    Calcula o NDCG (Normalized Discounted Cumulative Gain) com relevância graduada.
    
    Sistema de relevância usado:
    - Mesma classe: relevância 3 (altamente relevante)
    - Classe relacionada: relevância 1 (moderadamente relevante) 
    - Classe diferente: relevância 0 (irrelevante)
    """
    print(f"\nCalculando NDCG@{config.K_NEIGHBORS} com relevância graduada...")
    
    # Define grupos de classes relacionadas (para fashion items)
    related_groups = {
        # Roupas superiores
        'tops': ['T-shirt/top', 'Shirt', 'Pullover', 'Coat'],
        # Roupas inferiores  
        'bottoms': ['Trouser'],
        # Vestidos
        'dresses': ['Dress'],
        # Calçados
        'footwear': ['Sandal', 'Sneaker', 'Ankle boot'],
        # Acessórios
        'accessories': ['Bag']
    }
    
    def get_relevance_score(query_label, retrieved_label):
        """Calcula score de relevância entre duas classes."""
        if query_label == retrieved_label:
            return 3  # Mesma classe - altamente relevante
        
        # Encontra o grupo da classe de consulta
        query_group = None
        for group, classes in related_groups.items():
            if query_label in classes:
                query_group = group
                break
        
        # Se a classe recuperada está no mesmo grupo, é moderadamente relevante
        if query_group:
            for group, classes in related_groups.items():
                if group == query_group and retrieved_label in classes:
                    return 1  # Classe relacionada
        
        return 0  # Classe não relacionada - irrelevante
    
    ndcg_scores = []
    _, all_indices = faiss_index.search(test_features.astype('float32'), config.K_NEIGHBORS)
    
    for i in tqdm(range(len(test_labels)), desc="Calculando NDCG"):
        query_label = test_labels.iloc[i]
        retrieved_labels = train_labels.iloc[all_indices[i]].tolist()
        
        # Calcula scores de relevância para cada item recuperado
        relevance_scores = [
            get_relevance_score(query_label, retrieved_label)
            for retrieved_label in retrieved_labels
        ]
        
        # Calcula NDCG
        ndcg_score = _ndcg_at_k(relevance_scores, config.K_NEIGHBORS)
        ndcg_scores.append(ndcg_score)
    
    mean_ndcg = np.mean(ndcg_scores)
    print(f"NDCG@{config.K_NEIGHBORS}: {mean_ndcg:.4f}")
    
    # Estatísticas adicionais
    print(f"  - NDCG mínimo: {np.min(ndcg_scores):.4f}")
    print(f"  - NDCG máximo: {np.max(ndcg_scores):.4f}")
    print(f"  - NDCG mediano: {np.median(ndcg_scores):.4f}")
    print(f"  - Desvio padrão: {np.std(ndcg_scores):.4f}")
    
    return mean_ndcg

def evaluate(faiss_index, test_features, test_labels, train_features, train_labels, config):
    """Executa todas as avaliações e imprime um relatório."""
    print("\n--- AVALIAÇÃO COMPLETA DO SISTEMA ---")
    
    metrics = {}
    
    print("Calculando Acurácia Top-K...")
    k_values = [1, 5, 10]
    for k in k_values:
        if k <= config.K_NEIGHBORS:
            acc = top_k_accuracy(faiss_index, test_features, test_labels, train_labels, k)
            metrics[f'Accuracy@Top-{k}'] = acc
            print(f"  Acurácia@Top-{k}: {acc:.2f}%")

    map_score = mean_average_precision(faiss_index, test_features, test_labels, train_labels, config)
    metrics['mAP'] = map_score

    avg_dist = average_distance_analysis(train_features, train_labels)
    metrics['Avg_Intra_Class_Dist'] = avg_dist
    
    ndcg_score = ndcg(faiss_index, test_features, test_labels, train_labels, config)
    metrics['NDCG'] = ndcg_score
    
    print("\n--- Relatório Final de Métricas ---")
    for name, value in metrics.items():
        print(f"{name:<25}: {value:.4f}")
        
    return metrics