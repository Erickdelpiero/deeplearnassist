# src/ui/dia5_1_gradio_basico.py
"""
OBJETIVO: Crear interfaz web básica para el sistema RAG
¿QUÉ HACE?: Input = pregunta, Output = respuesta + código
¿POR QUÉ?: Interface visual > terminal
"""

import gradio as gr
import sys
from pathlib import Path

# Importar RAG
sys.path.append(str(Path(__file__).parent.parent / 'llm'))
from rag_llm_pipeline import DeepLearnRAG

# Inicializar sistema (UNA VEZ al inicio)
print("🚀 Inicializando DeepLearnAssist...")
rag = DeepLearnRAG()
print("✅ Sistema listo\n")


def procesar_pregunta(pregunta, num_papers):
    """
    Función que Gradio llamará cuando usuario haga pregunta
    
    Args:
        pregunta: Texto del usuario
        num_papers: Cuántos papers buscar (slider)
    
    Returns:
        Respuesta formateada para Gradio
    """
    
    if not pregunta or pregunta.strip() == "":
        return "⚠️ Por favor escribe una pregunta"
    
    try:
        # Usar RAG
        result = rag.ask(
            query=pregunta,
            top_k=int(num_papers),
            verbose=False
        )
        
        # Formatear respuesta
        respuesta = f"""## 📝 Respuesta

{result['response']}

---

## 📚 Papers consultados:
"""
        # Agregar papers únicos
        papers_vistos = set()
        for chunk in result['chunks']:
            if chunk['paper'] not in papers_vistos:
                respuesta += f"\n- {chunk['paper']}"
                papers_vistos.add(chunk['paper'])
        
        return respuesta
        
    except Exception as e:
        return f"❌ Error: {str(e)}"


# ========================================
# CREAR INTERFAZ GRADIO
# ========================================

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    
    # HEADER
    gr.Markdown("""
    # 🤖 DeepLearnAssist
    ### Asistente de Deep Learning basado en Papers Académicos
    
    Pregunta sobre arquitecturas de redes neuronales y recibe:
    - ✅ Explicaciones técnicas basadas en papers originales
    - ✅ Código PyTorch funcional
    - ✅ Referencias a los papers consultados
    """)
    
    # INPUT: Pregunta del usuario
    with gr.Row():
        pregunta_input = gr.Textbox(
            label="💬 Tu pregunta sobre Deep Learning",
            placeholder="Ejemplo: Explica ResNet y dame código PyTorch",
            lines=3
        )
    
    # INPUT: Slider para número de papers
    with gr.Row():
        num_papers_slider = gr.Slider(
            minimum=1,
            maximum=5,
            value=3,
            step=1,
            label="📚 Número de papers a consultar",
            info="Más papers = respuesta más completa (pero más lenta)"
        )
    
    # BOTÓN
    with gr.Row():
        submit_btn = gr.Button(
            "🚀 Generar Respuesta",
            variant="primary",
            size="lg"
        )
    
    # OUTPUT: Respuesta
    with gr.Row():
        respuesta_output = gr.Markdown(
            label="📝 Respuesta",
            value="*La respuesta aparecerá aquí...*"
        )
    
    # FOOTER
    gr.Markdown("""
    ---
    💡 **Tips:**
    - Pregunta específica = mejor respuesta
    - Menciona la arquitectura por nombre
    - Pide código si lo necesitas
    
    ⏱️ **Tiempo de respuesta:** 20-30 segundos
    """)
    
    # ========================================
    # CONECTAR FUNCIÓN CON BOTÓN
    # ========================================
    
    submit_btn.click(
        fn=procesar_pregunta,                    # ← Función a ejecutar
        inputs=[pregunta_input, num_papers_slider],  # ← Inputs
        outputs=respuesta_output                 # ← Output
    )
    
    # ========================================
    # EJEMPLOS PREDEFINIDOS
    # ========================================
    
    gr.Examples(
        examples=[
            ["Explica ResNet y sus skip connections", 3],
            ["Dame código de U-Net para segmentación", 3],
            ["¿Cómo funciona attention en Transformers?", 3],
            ["Compara GANs vs VAEs", 5]
        ],
        inputs=[pregunta_input, num_papers_slider]
    )


# ========================================
# LANZAR APLICACIÓN
# ========================================

if __name__ == "__main__":
    print("=" * 70)
    print("🌐 LANZANDO INTERFAZ WEB")
    print("=" * 70)
    print()
    print("📍 URL: http://localhost:7860")
    print("🔗 Se abrirá automáticamente en tu navegador")
    print()
    print("⚠️  Para detener: Ctrl+C en terminal")
    print("=" * 70)
    print()
    
    demo.launch(
        server_name="127.0.0.1",  # Solo local
        server_port=7860,
        share=False,              # No compartir públicamente
        show_error=True
    )