"""
src/rag/build_vectorstore.py
Construye vectorstore FAISS con embeddings de papers
USA LANGCHAIN para chunking inteligente.
"""

import os
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from tqdm import tqdm
import logging

# --- NUEVA IMPORTACIÓN ---
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStoreBuilder:
    def __init__(
        self, 
        texts_dir="data/processed",
        vectorstore_dir="data/vectorstore",
        model_name="BAAI/bge-large-en-v1.5",
        chunk_size=1500, # En CARACTERES, no palabras
        chunk_overlap=200 # En CARACTERES
    ):
        self.texts_dir = Path(texts_dir)
        self.vectorstore_dir = Path(vectorstore_dir)
        self.model_name = model_name
        
        # --- CAMBIO: CONFIGURAR EL SPLITTER INTELIGENTE ---
        # Usamos el splitter de Langchain para respetar párrafos
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""] # Prioriza párrafos
        )
        
        # Crear directorios
        (self.vectorstore_dir / "faiss_index").mkdir(parents=True, exist_ok=True)
        
        # Cargar modelo de embeddings
        logger.info(f"🔤 Cargando modelo de embeddings: {model_name}")
        self.encoder = SentenceTransformer(model_name)
    
    # --- CAMBIO: LA FUNCIÓN ANTIGUA 'chunk_text' HA SIDO ELIMINADA ---

    def process_texts(self):
        """Procesa todos los textos y crea chunks usando Langchain"""
        text_files = list(self.texts_dir.glob("*.txt"))
        
        if not text_files:
            logger.warning("⚠️ No se encontraron textos en data/processed/")
            return None
        
        logger.info(f"\n📚 Procesando {len(text_files)} documentos con Langchain splitter...")
        
        all_chunks_metadata = [] # Esta será nuestra lista de diccionarios
        
        for text_file in text_files:
            with open(text_file, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # --- CAMBIO: USAR EL SPLITTER INTELIGENTE ---
            # 'split_text' devuelve una lista de strings (los chunks)
            text_chunks = self.text_splitter.split_text(text)
            
            paper_source = text_file.stem # Ej: "ResNet"
            
            # Convertir los strings en la estructura de metadata
            for i, chunk_text in enumerate(text_chunks):
                all_chunks_metadata.append({
                    'text': chunk_text,
                    'source': paper_source,
                    'chunk_id': f"{paper_source}_{i}"
                })
            
            logger.info(f"✅ {paper_source}: {len(text_chunks)} chunks creados")
        
        return all_chunks_metadata
    
    def build_index(self, chunks_metadata):
        """Construye índice FAISS (Esta función no cambia)"""
        logger.info(f"\n🔨 Construyendo índice FAISS...")
        
        if not chunks_metadata:
            logger.error("No hay chunks para indexar.")
            return None, None
            
        # Generar embeddings
        logger.info("⏳ Generando embeddings...")
        texts = [chunk['text'] for chunk in chunks_metadata]
        
        embeddings = self.encoder.encode(
            texts, 
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # Asegurarse de que los embeddings no estén vacíos
        if embeddings.shape[0] == 0:
            logger.error("Error: No se generaron embeddings.")
            return None, None
            
        # Crear índice FAISS
        logger.info("⏳ Creando índice...")
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings.astype('float32'))
        
        # Guardar índice
        index_path = self.vectorstore_dir / "faiss_index" / "index.faiss"
        faiss.write_index(index, str(index_path))
        logger.info(f"✅ Índice guardado: {index_path}")
        
        # Guardar metadata
        metadata_path = self.vectorstore_dir / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(chunks_metadata, f)
        logger.info(f"✅ Metadata guardada: {metadata_path}")
        
        return index, chunks_metadata
    
    def build(self):
        """Pipeline completo"""
        logger.info("="*60)
        logger.info("CONSTRUCCIÓN DE VECTORSTORE (con Langchain)")
        logger.info("="*60)
        
        # Procesar textos
        chunks = self.process_texts()
        if not chunks:
            return
        
        # Construir índice
        index, chunks = self.build_index(chunks)
        
        if index and chunks:
            logger.info("\n" + "="*60)
            logger.info(f"✅ VECTORSTORE CONSTRUIDO")
            logger.info(f"   - Total chunks: {len(chunks)}")
            logger.info(f"   - Dimensión: {index.d}")
            logger.info(f"   - Ubicación: {self.vectorstore_dir}")
            logger.info("="*60)

if __name__ == "__main__":
    builder = VectorStoreBuilder()
    builder.build()