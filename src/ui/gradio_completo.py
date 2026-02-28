# src/ui/dia5_2_gradio_completo.py  
"""
OBJETIVO: Interfaz completa FUNCIONAL (sin DownloadButton problemático)
"""

import gradio as gr
import sys
from pathlib import Path
import re

# Importar módulos
sys.path.append(str(Path(__file__).parent.parent / 'llm'))
from rag_llm_pipeline import DeepLearnRAG

sys.path.append(str(Path(__file__).parent.parent / 'features'))
from code_validator import CodeValidator

# Inicializar
print("🚀 Inicializando DeepLearnAssist...")
rag = DeepLearnRAG()
validator = CodeValidator()
print("✅ Sistema listo\n")

# Arquitecturas
ARQUITECTURAS = [
    "ResNet", "U-Net", "VGG", "AlexNet", "LeNet", "YOLO",
    "Transformer", "BERT", "ViT", "GAN", "StyleGAN", 
    "VAE", "Stable Diffusion", "DDPM"
]


# ========================================
# FUNCIONES
# ========================================

def procesar_pregunta(pregunta, num_papers):
    """Tab 1: Asistente"""
    if not pregunta or pregunta.strip() == "":
        return "⚠️ Por favor escribe una pregunta"
    
    try:
        result = rag.ask(query=pregunta, top_k=int(num_papers), verbose=False)
        
        respuesta = f"""## 📝 Respuesta

{result['response']}

---

## 📚 Papers consultados:
"""
        papers_vistos = set()
        for chunk in result['chunks']:
            if chunk['paper'] not in papers_vistos:
                respuesta += f"\n- {chunk['paper']}"
                papers_vistos.add(chunk['paper'])
        
        return respuesta
    except Exception as e:
        return f"❌ Error: {str(e)}"


def comparar_arquitecturas(arch1, arch2):
    """Tab 2: Comparador"""
    if arch1 == arch2:
        return "⚠️ Selecciona dos arquitecturas diferentes"
    
    try:
        chunks1 = rag.retrieve(arch1, top_k=3)
        chunks2 = rag.retrieve(arch2, top_k=3)
        
        context = f"""ARQUITECTURA 1 - {arch1}:
{chunks1[0]['text'][:400]}...

ARQUITECTURA 2 - {arch2}:
{chunks2[0]['text'][:400]}...
"""
        
        prompt = f"""Compara {arch1} vs {arch2}.

{context}

Formato:

## ⚖️ DIFERENCIAS

**{arch1}:** [descripción]
**{arch2}:** [descripción]

## 🎯 CUÁNDO USAR

- Usa **{arch1}**: [casos]
- Usa **{arch2}**: [casos]

## ✅❌ PROS/CONS

**{arch1}:** ✅ [pros] | ❌ [cons]
**{arch2}:** ✅ [pros] | ❌ [cons]
"""
        
        comparacion = rag.generate(prompt, chunks1 + chunks2)
        
        resultado = f"""{comparacion}

---

## 📚 Papers:
**{arch1}:** {chunks1[0]['paper']}
**{arch2}:** {chunks2[0]['paper']}
"""
        return resultado
    except Exception as e:
        return f"❌ Error: {str(e)}"


def exportar_codigo(arquitectura):
    """Tab 3: Exportador (versión simplificada)"""
    try:
        query = f"Dame código PyTorch completo de {arquitectura}"
        result = rag.ask(query=query, top_k=3, verbose=False)
        
        code_blocks = validator.extract_code(result['response'])
        
        if not code_blocks:
            return "❌ No se encontró código", ""
        
        code = code_blocks[0]
        validation = validator.validate(code)
        
        info = f"""## ✅ Código de {arquitectura}

### 📊 Validación:
"""
        for check in validation['checks']:
            icon = "✅" if check['passed'] else "⚠️"
            info += f"\n{icon} {check['message']}"
        
        info += f"""

### 📏 Stats:
- Líneas: {len(code.split(chr(10)))}
- Chars: {len(code)}

💡 **Copia el código abajo manualmente**
"""
        return info, code
    except Exception as e:
        return f"❌ Error: {str(e)}", ""


# ========================================
# INTERFAZ
# ========================================

with gr.Blocks(theme=gr.themes.Soft(), title="DeepLearnAssist") as demo:
    
    gr.Markdown("""
    # 🤖 DeepLearnAssist
    ### Sistema RAG para Deep Learning
    Basado en 15 papers académicos | Claude AI + FAISS
    """)
    
    # TAB 1: ASISTENTE
    with gr.Tab("💬 Asistente"):
        gr.Markdown("## Pregunta sobre Deep Learning")
        
        pregunta_input = gr.Textbox(
            label="💬 Tu pregunta",
            placeholder="Ej: Explica ResNet y dame código",
            lines=3
        )
        
        num_papers = gr.Slider(1, 5, 3, step=1, label="📚 # Papers")
        
        submit_btn1 = gr.Button("🚀 Generar", variant="primary", size="lg")
        respuesta_output1 = gr.Markdown()
        
        submit_btn1.click(
            fn=procesar_pregunta,
            inputs=[pregunta_input, num_papers],
            outputs=respuesta_output1
        )
        
        gr.Examples(
            examples=[
                ["Explica ResNet", 3],
                ["Dame código de U-Net", 3],
                ["¿Cómo funciona attention?", 3]
            ],
            inputs=[pregunta_input, num_papers]
        )
    
    # TAB 2: COMPARADOR
    with gr.Tab("⚖️ Comparador"):
        gr.Markdown("## Compara arquitecturas")
        
        with gr.Row():
            arch1 = gr.Dropdown(ARQUITECTURAS, value="ResNet", label="Arquitectura 1")
            arch2 = gr.Dropdown(ARQUITECTURAS, value="VGG", label="Arquitectura 2")
        
        comparar_btn = gr.Button("⚖️ Comparar", variant="primary", size="lg")
        comparacion_output = gr.Markdown()
        
        comparar_btn.click(
            fn=comparar_arquitecturas,
            inputs=[arch1, arch2],
            outputs=comparacion_output
        )
    
    # TAB 3: EXPORTADOR
    with gr.Tab("📦 Exportador"):
        gr.Markdown("## Genera código PyTorch")
        
        arch_export = gr.Dropdown(ARQUITECTURAS, value="ResNet", label="Arquitectura")
        export_btn = gr.Button("📦 Generar", variant="primary", size="lg")
        
        export_info = gr.Markdown()
        export_code = gr.Code(label="💻 Código", language="python", lines=20)
        
        export_btn.click(
            fn=exportar_codigo,
            inputs=arch_export,
            outputs=[export_info, export_code]
        )
    
    # TAB 4: INFO
    with gr.Tab("ℹ️ Info"):
        gr.Markdown("""
        ## 🎓 DeepLearnAssist
        
        **Tecnologías:**
        - 15 papers académicos
        - Sentence Transformers
        - FAISS (327 chunks)
        - Claude Sonnet 4
        
        **Papers:**
        - CNNs: LeNet, AlexNet, VGG, ResNet, U-Net, YOLO
        - Transformers: Attention, BERT, ViT, LLaMA
        - Generativos: GAN, StyleGAN, VAE, DDPM, Stable Diffusion
        
        **Features:**
        - ✅ Respuestas basadas en papers
        - ✅ Código PyTorch validado
        - ✅ Comparación de arquitecturas
        - ✅ Referencias incluidas
        
        Universidad Nacional de Ingeniería - FIIS
        """)


if __name__ == "__main__":
    print("="  * 70)
    print("🌐 LANZANDO INTERFAZ")
    print("=" * 70)
    print("\n📍 URL: http://localhost:7860\n")
    
    demo.launch(
        server_name="0.0.0.0",  # Accesible desde red local
        server_port=7860,
        share=False
    )