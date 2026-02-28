# src/rag/dia2_4_test_retrieval.py
"""
OBJETIVO: Probar que el sistema RAG funciona correctamente
¿QUÉ HACE?: Buscas "ResNet" y el sistema te devuelve los fragmentos más relevantes
¿CÓMO?: Convierte tu pregunta en embedding → busca vectores similares → devuelve textos
"""

import numpy as np
import json
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Cargar modelo (para convertir queries en embeddings)
print("📥 Cargando modelo...")
model = SentenceTransformer('all-MiniLM-L6-v2')
model = model.to('cpu')
print("✅ Modelo cargado\n")

# Cargar índice FAISS
print("📂 Cargando índice FAISS...")
index_file = Path('data/embeddings/faiss.index')
index = faiss.read_index(str(index_file))
print(f"✅ Índice con {index.ntotal} vectores\n")

# Cargar metadata (para saber qué texto corresponde a cada vector)
metadata_file = Path('data/embeddings/metadata.json')
with open(metadata_file, 'r', encoding='utf-8') as f:
    metadata = json.load(f)

# Función de búsqueda
def search(query, top_k=5):
    """
    Busca los top_k fragmentos más relevantes para la query
    
    query: tu pregunta (ej: "ResNet")
    top_k: cuántos resultados quieres (default: 5)
    """
    # 1. Convertir query en embedding
    query_embedding = model.encode([query], convert_to_numpy=True)
    
    # 2. Buscar en FAISS (devuelve distancias y índices)
    distances, indices = index.search(query_embedding.astype('float32'), top_k)
    
    # 3. Obtener los chunks correspondientes
    results = []
    for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        chunk = metadata[idx]
        results.append({
            'rank': i + 1,
            'paper': chunk['paper'],
            'category': chunk['category'],
            'distance': float(dist),  # Menor = más similar
            'text': chunk['text'][:200] + "..."  # Primeros 200 chars
        })
    
    return results

# PRUEBAS
print("=" * 70)
print("🧪 TESTS DEL SISTEMA RAG")
print("=" * 70)

# Test 1: ResNet
print("\n📌 TEST 1: ¿Qué es ResNet?\n")
results = search("ResNet skip connections residual learning", top_k=3)

for r in results:
    print(f"#{r['rank']} - {r['paper']} (distancia: {r['distance']:.2f})")
    print(f"   {r['text']}")
    print()

# Test 2: Transformers
print("\n📌 TEST 2: ¿Qué es Attention en Transformers?\n")
results = search("attention mechanism transformer", top_k=3)

for r in results:
    print(f"#{r['rank']} - {r['paper']} (distancia: {r['distance']:.2f})")
    print(f"   {r['text']}")
    print()

# Test 3: GANs
print("\n📌 TEST 3: ¿Cómo funcionan las GANs?\n")
results = search("generative adversarial networks GAN", top_k=3)

for r in results:
    print(f"#{r['rank']} - {r['paper']} (distancia: {r['distance']:.2f})")
    print(f"   {r['text']}")
    print()

print("=" * 70)
print("✅ SISTEMA RAG FUNCIONANDO CORRECTAMENTE")
print("=" * 70)
print("\n🎉 DÍA 2 COMPLETADO\n")