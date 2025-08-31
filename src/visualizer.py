# src/visualizer.py
'''
Módulo para plotar os resultados.
'''

import matplotlib.pyplot as plt
from PIL import Image

def show_results(query_info, df_train, distances, indices):
    """Visualiza a imagem de consulta e os resultados recuperados."""
    k = len(indices)
    query_label = query_info['articleType']
    
    plt.figure(figsize=(15, 5))

    # Imagem de Consulta
    ax = plt.subplot(2, (k // 2) + 1, 1)
    
    if 'image_path' in query_info:
        query_img = Image.open(query_info['image_path'])
    else: # MNIST
        query_img = Image.fromarray(query_info['image_data'])

    plt.imshow(query_img, cmap='gray' if 'image_data' in query_info else None)
    plt.title(f"Consulta:\n{query_label}")
    plt.axis('off')

    # Imagens Recuperadas
    for i, (idx, dist) in enumerate(zip(indices, distances)):
        retrieved_info = df_train.iloc[idx]
        retrieved_label = retrieved_info['articleType']
        
        ax = plt.subplot(2, (k // 2) + 1, i + 2)
        
        if 'image_path' in retrieved_info:
            retrieved_img = Image.open(retrieved_info['image_path'])
        else: # MNIST
            retrieved_img = Image.fromarray(retrieved_info['image_data'])
        
        plt.imshow(retrieved_img, cmap='gray' if 'image_data' in retrieved_info else None)

        color = 'green' if retrieved_label == query_label else 'red'
        ax.spines['bottom'].set_color(color); ax.spines['top'].set_color(color)
        ax.spines['right'].set_color(color); ax.spines['left'].set_color(color)
        ax.set_xticks([]); ax.set_yticks([])
        plt.title(f"{i+1}. {retrieved_label}\nDist: {dist:.2f}")

    plt.tight_layout()
    plt.show()