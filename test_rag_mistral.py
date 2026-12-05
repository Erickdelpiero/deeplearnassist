import logging
from src.llm.rag_pipeline import RAGPipeline

# Configura un logging más detallado
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_rag_pipeline():
    print("=" * 80)
    print("🧪 PRUEBA DE AISLAMIENTO: RAG PIPELINE CON MISTRAL")
    print("=" * 80)
    
    query = "Explica qué es ResNet y sus skip connections"
    
    try:
        # 1. Cargar el pipeline
        print("\n--- PASO 1: Cargando RAGPipeline (mistral-7b) ---")
        rag_local = RAGPipeline(
            model_type="local",
            model_name="mistral-7b"
        )
        print("✅ Pipeline cargado.")

        # 2. Testear el Retriever (¡EL PASO CLAVE!)
        print("\n--- PASO 2: Probando el Retriever (FAISS) ---")
        retrieved_docs = rag_local.retrieve(query)
        
        print(f"✅ Documentos recuperados: {len(retrieved_docs)}")
        for i, doc in enumerate(retrieved_docs, 1):
            print(f"\n--- Documento {i} (Fuente: {doc['source']}, Dist: {doc['distance']:.3f}) ---")
            # Imprimimos los primeros 250 caracteres del texto recuperado
            print(f"Fragmento: {doc['text'][:250]}...")
        
        # 3. Testear el Formateo del Contexto
        print("\n--- PASO 3: Probando el Contexto Formateado ---")
        context = rag_local._format_context(retrieved_docs)
        print(context)
        
        # 4. Testear la Generación Completa
        print("\n--- PASO 4: Probando la Generación RAG completa ---")
        result = rag_local.query(query)
        
        print("\n" + "=" * 80)
        print("✅ PRUEBA RAG COMPLETADA")
        print("=" * 80)
        print(f"\n💬 Query: {query}")
        print(f"\n🤖 Modelo: {result['model_name']}")
        print(f"\n📝 Respuesta Final:\n{result['response']}")

    except Exception as e:
        logger.error(f"❌ FALLÓ LA PRUEBA RAG: {e}", exc_info=True)

if __name__ == "__main__":
    test_rag_pipeline()