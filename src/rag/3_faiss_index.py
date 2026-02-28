# src/rag/dia2_3_faiss_index.py
"""
OBJETIVO: Crear base de datos vectorial para búsqueda rápida
¿POR QUÉ?: Para encontrar chunks relevantes en milisegundos
"""

import numpy as np
import json
import faiss
from pathlib import Path

# Cargar embeddings
embeddings_file = Path('data/embeddings/embeddings.npy')
metadata_file = Path('data/embeddings/metadata.json')

print("📂 Cargando embeddings...")
embeddings = np.load(embeddings_file)
print(f"✅ Shape: {embeddings.shape}")

with open(metadata_file, 'r', encoding='utf-8') as f:
    metadata = json.load(f)

# Crear índice FAISS
print("\n🔨 Creando índice FAISS...")
dimension = embeddings.shape[1]  # 384
index = faiss.IndexFlatL2(dimension)  # L2 = distancia euclidiana

# Añadir embeddings al índice
index.add(embeddings.astype('float32'))

print(f"✅ Índice creado con {index.ntotal} vectores")

# Guardar índice
index_file = Path('data/embeddings/faiss.index')
faiss.write_index(index, str(index_file))

print(f"\n💾 Índice guardado: {index_file}")
print(f"   Tamaño: {index_file.stat().st_size / 1e6:.1f} MB")
print("\n✅ FAISS index completado")