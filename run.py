"""
run.py - Script principal para DeepLearnAssist

Uso:
    python run.py setup       # Primera vez: procesar PDFs y construir vectorstore
    python run.py update      # Actualizar vectorstore con nuevos papers
    python run.py test        # Probar modelo interactivamente
    python run.py app         # Lanzar aplicación Gradio
    python run.py full        # Setup completo (setup + app)
"""

import sys
import os
from pathlib import Path

def setup():
    """Setup completo: procesar PDFs y construir vectorstore"""
    print("\n" + "="*60)
    print("SETUP COMPLETO - DeepLearnAssist")
    print("="*60 + "\n")
    
    # Procesar PDFs
    print("📄 PASO 1/2: Procesando PDFs...")
    from src.data.pdf_processor import PDFProcessor
    processor = PDFProcessor()
    processor.process_all()
    
    print("\n")
    
    # Construir vectorstore
    print("📚 PASO 2/2: Construyendo vectorstore...")
    from src.rag.build_vectorstore import VectorStoreBuilder
    builder = VectorStoreBuilder()
    builder.build()
    
    print("\n" + "="*60)
    print("✅ SETUP COMPLETADO")
    print("="*60)
    print("\n💡 Ahora ejecuta: python run.py app")

def update():
    """Actualizar vectorstore con nuevos papers"""
    print("\n🔄 Actualizando vectorstore...")
    
    from src.data.pdf_processor import PDFProcessor
    processor = PDFProcessor()
    processor.process_all()
    
    from src.rag.build_vectorstore import VectorStoreBuilder
    builder = VectorStoreBuilder()
    builder.build()
    
    print("\n✅ Vectorstore actualizado")

def test():
    """Probar modelo interactivamente con selección"""
    print("\n" + "="*70)
    print("🧪 TESTING INTERACTIVO - DeepLearnAssist")
    print("="*70)
    
    # Detectar modelos disponibles
    models_dir = Path("models")
    available_models = {}
    
    # Modelos LoRA
    if (models_dir / "gpt2-lora" / "final").exists():
        available_models['1'] = {
            'name': 'GPT-2 LoRA',
            'type': 'lora',
            'path': 'models/gpt2-lora/final'
        }
    
    if (models_dir / "gpt2medium-lora" / "final").exists():
        available_models['2'] = {
            'name': 'GPT-2 Medium LoRA',
            'type': 'lora',
            'path': 'models/gpt2medium-lora/final'
        }
    
    # Modelos fine-tuned antiguos
    if (models_dir / "gpt2-finetuned").exists():
        available_models['3'] = {
            'name': 'GPT-2 Fine-tuned (25 épocas)',
            'type': 'finetuned',
            'path': 'models/gpt2-finetuned'
        }
    
    if (models_dir / "gpt2-finetunedV0").exists():
        available_models['4'] = {
            'name': 'GPT-2 Fine-tuned V0 (3 épocas)',
            'type': 'finetuned',
            'path': 'models/gpt2-finetunedV0'
        }
    
    # Claude API
    if os.getenv("ANTHROPIC_API_KEY"):
        available_models['5'] = {
            'name': 'Claude API (Sonnet 4)',
            'type': 'claude',
            'path': None
        }
    
    if not available_models:
        print("❌ No se encontraron modelos")
        print("💡 Ejecuta: python run.py setup")
        return
    
    # Mostrar modelos disponibles
    print("\n📋 Modelos disponibles:\n")
    for key, model in available_models.items():
        icon = "🔥" if model['type'] == 'lora' else "🤖" if model['type'] == 'finetuned' else "🌟"
        print(f"  {key}. {icon} {model['name']}")
    
    # Seleccionar modelo
    while True:
        choice = input(f"\n👉 Selecciona modelo (1-{len(available_models)}): ").strip()
        if choice in available_models:
            break
        print("❌ Opción inválida")
    
    selected = available_models[choice]
    print(f"\n✅ Modelo seleccionado: {selected['name']}\n")
    
    # Cargar pipeline según tipo
    from src.llm.rag_pipeline import RAGPipeline
    
    if selected['type'] == 'lora':
        pipeline = RAGPipeline(model_type='lora', model_name=selected['path'])
    elif selected['type'] == 'finetuned':
        pipeline = RAGPipeline(model_type='local', model_name=selected['path'])
    else:  # claude
        pipeline = RAGPipeline(model_type='claude', model_name='claude-sonnet-4-20250514')
    
    # Queries de prueba
    test_queries = [
        "Explica qué son las skip connections en ResNet",
        "Dame código PyTorch completo de un bloque Transformer",
        "Compara GANs vs VAEs para generación de imágenes",
        "¿Cuándo usar U-Net vs ResNet para segmentación?"
    ]
    
    print("="*70)
    print("📝 QUERIES DE PRUEBA")
    print("="*70)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'─'*70}")
        print(f"TEST {i}/{len(test_queries)}")
        print(f"{'─'*70}")
        print(f"❓ {query}\n")
        
        try:
            import time
            start = time.time()
            result = pipeline.query(query, return_sources=True)
            elapsed = time.time() - start
            
            print("💬 RESPUESTA:")
            print("─"*70)
            response = result['response']
            # Mostrar primeros 600 caracteres
            if len(response) > 600:
                print(response[:600] + "...")
            else:
                print(response)
            
            print(f"\n⏱️  Tiempo: {elapsed:.2f}s")
            
            if 'sources' in result and result['sources']:
                print(f"📚 Fuentes: {len(result['sources'])} documentos")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
        
        if i < len(test_queries):
            input("\n⏸️  [Enter para continuar]")
    
    print("\n" + "="*70)
    print("✅ TESTING COMPLETADO")
    print("="*70)
    
    # Modo interactivo
    print("\n💡 ¿Probar con tus propias queries? (s/n): ", end="")
    if input().strip().lower() == 's':
        print("\n🎯 Modo interactivo (escribe 'exit' para salir)\n")
        while True:
            query = input("❓ Tu pregunta: ").strip()
            if query.lower() in ['exit', 'quit', 'salir']:
                break
            if not query:
                continue
            
            try:
                import time
                start = time.time()
                result = pipeline.query(query, return_sources=True)
                elapsed = time.time() - start
                
                print(f"\n💬 {result['response']}\n")
                print(f"⏱️  {elapsed:.2f}s\n")
            except Exception as e:
                print(f"❌ Error: {str(e)}\n")

def app():
    """Lanzar aplicación Gradio con todos los modelos"""
    print("\n🚀 Lanzando DeepLearnAssist...\n")
    
    from src.ui.gradio_app import DeepLearnAssistUI
    
    ui = DeepLearnAssistUI()
    ui.launch(share=False, server_name="localhost", server_port=7860)

def full():
    """Setup completo + lanzar app"""
    setup()
    print("\n⏳ Lanzando aplicación en 3 segundos...")
    import time
    time.sleep(3)
    app()

def show_help():
    """Muestra ayuda"""
    help_text = """
╔══════════════════════════════════════════════════════════╗
║           DeepLearnAssist - Sistema RAG                  ║
╚══════════════════════════════════════════════════════════╝

COMANDOS:

  python run.py setup       Primera vez: procesar PDFs y construir vectorstore
  python run.py update      Actualizar vectorstore con nuevos papers
  python run.py test        Probar modelos interactivamente
  python run.py app         Lanzar aplicación Gradio completa
  python run.py full        Setup completo + lanzar app
  python run.py help        Mostrar esta ayuda

FLUJO DE TRABAJO:

  1. Primera vez:
     python run.py full
  
  2. Entrenar modelos LoRA:
     python scripts/train_lora.py
  
  3. Probar modelos:
     python run.py test
  
  4. Uso diario:
     python run.py app

MODELOS DISPONIBLES:

  🔥 GPT-2 LoRA              - Tu modelo entrenado (mejor)
  🔥 GPT-2 Medium LoRA       - Modelo grande entrenado
  🤖 GPT-2 Fine-tuned        - Modelo antiguo (referencia)
  🌟 Claude API              - API comercial (comparación)

ESTRUCTURA:

  data/papers/           ← PDFs de papers
  data/vectorstore/      ← Índice FAISS
  models/                ← Modelos entrenados
  src/                   ← Código fuente

TROUBLESHOOTING:

  ❌ "No module found"
     → source venv/bin/activate
     → pip install -r requirements.txt
  
  ❌ "No models found"
     → python scripts/train_lora.py
  
  ❌ "ANTHROPIC_API_KEY error"
     → Editar .env con tu API key

PROYECTO FINAL:

  1. ✅ Modelo LoRA entrenado
  2. ✅ Sistema RAG funcional
  3. ⏳ Paper IEEE
  4. ⏳ Presentación

¡Éxito en tu proyecto final! 🎓
    """
    print(help_text)

def main():
    if len(sys.argv) < 2:
        show_help()
        return
    
    command = sys.argv[1].lower()
    
    commands = {
        'setup': setup,
        'update': update,
        'test': test,
        'app': app,
        'full': full,
        'help': show_help
    }
    
    if command in commands:
        commands[command]()
    else:
        print(f"\n❌ Comando desconocido: {command}")
        show_help()

if __name__ == "__main__":
    main()