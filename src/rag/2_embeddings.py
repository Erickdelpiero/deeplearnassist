# src/rag/dia2_2_embeddings.py
"""
OBJETIVO: Convertir cada chunk de texto en un vector de 384 números
¿POR QUÉ?: Para poder buscar semánticamente (por significado, no por palabras exactas)
HARDWARE: Usará tu GTX 960 si está disponible
"""

import json
import torch
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Configuración
chunks_file = Path('data/chunks.json')
output_dir = Path('data/embeddings')
output_dir.mkdir(exist_ok=True)

# Cargar chunks
print("📂 Cargando chunks...")
with open(chunks_file, 'r', encoding='utf-8') as f:
    chunks = json.load(f)

print(f"✅ {len(chunks)} chunks cargados\n")

# Detectar device (GPU o CPU)
#device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = 'cpu'  # Forzar CPU
print(f"🖥️  Device: {device}")

if device == 'cuda':
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB\n")
else:
    print("⚠️  GPU no disponible, usando CPU (más lento)\n")

# Cargar modelo de embeddings
print("📥 Cargando modelo all-MiniLM-L6-v2 (80MB)...")
model = SentenceTransformer('all-MiniLM-L6-v2')
model = model.to(device)
print("✅ Modelo cargado\n")

# Extraer solo los textos
texts = [chunk['text'] for chunk in chunks]

# Generar embeddings
print(f"🔢 Generando embeddings...")
print(f"   Batch size: 8 (optimizado para GTX 960)")

embeddings = model.encode(
    texts,
    batch_size=8,  # Pequeño para tu VRAM
    show_progress_bar=True,
    device=device,
    convert_to_numpy=True
)

print(f"\n✅ Shape: {embeddings.shape}")  # Debe ser (num_chunks, 384)

# Guardar embeddings
embeddings_file = output_dir / 'embeddings.npy'
np.save(embeddings_file, embeddings)

# Guardar metadata (para saber qué chunk corresponde a cada embedding)
metadata_file = output_dir / 'metadata.json'
with open(metadata_file, 'w', encoding='utf-8') as f:
    json.dump(chunks, f, indent=2, ensure_ascii=False)

print(f"\n💾 Guardado:")
print(f"   Embeddings: {embeddings_file}")
print(f"   Metadata: {metadata_file}")
print(f"   Tamaño: {embeddings_file.stat().st_size / 1e6:.1f} MB")
print("\n✅ Embeddings completados")