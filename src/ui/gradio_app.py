"""
gradio_app.py
Interfaz Gradio para DeepLearnAssist
Soporta:
- Modelos locales (Mistral, LoRA, etc.)
- Claude API
"""

import gradio as gr
from typing import Tuple
import logging
from pathlib import Path
import sys

# ### CAMBIO ###: Este import de sys.path ya no debería ser necesario
# si ejecutas desde run.py
# sys.path.append(str(Path(__file__).parent.parent.parent))

from src.llm.rag_pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DeepLearnAssistUI:
    """Interfaz de usuario para DeepLearnAssist"""
    
    # ### CAMBIO ###: Reemplazamos el diccionario MODELS
    # Este nuevo diccionario mapea el "Nombre en la UI" a una tupla:
    # (model_type, model_name_key)
    # 'model_name_key' debe coincidir con una clave de MODEL_CONFIG en local_model.py
    DISPLAY_MODELS = {
        "🌟 Mistral 7B (Local)": ("local", "mistral-7b"),
        "🌟 Claude API (Sonnet 4)": ("claude", "claude-sonnet-4-20250514"),
        "🔥 GPT-2 Medium LoRA": ("local", "gpt2medium-lora"),
        "🔥 GPT-2 LoRA": ("local", "gpt2-lora"),
        "🤖 GPT-2 Fine-tuned (25 épocas)": ("local", "gpt2-finetuned"),
    }
    
    def __init__(self):
        """Inicializa la UI"""
        self.current_pipeline = None
        self.current_model = None
        logger.info("🎨 Inicializando interfaz Gradio...")
    
    def load_model(self, model_choice: str) -> str:
        """
        Carga el modelo seleccionado.
        
        Args:
            model_choice: Nombre amigable del modelo seleccionado (la clave de DISPLAY_MODELS)
        
        Returns:
            Mensaje de estado
        """
        try:
            # ### CAMBIO ###: Lógica actualizada para usar DISPLAY_MODELS
            if model_choice not in self.DISPLAY_MODELS:
                return f"❌ Error: Configuración para '{model_choice}' no encontrada."
                
            model_type, model_name_key = self.DISPLAY_MODELS[model_choice]
            
            logger.info(f"🔄 Cargando modelo: {model_choice} (Tipo: {model_type}, Key: {model_name_key})")
            
            # Crear nuevo pipeline con el modelo seleccionado
            # RAGPipeline ahora entiende 'mistral-7b', 'gpt2-lora', etc.
            self.current_pipeline = RAGPipeline(
                model_type=model_type,
                model_name=model_name_key
            )
            self.current_model = model_choice
            
            # Obtener info del pipeline (esto ahora usa la nueva fn en rag_pipeline.py)
            info = self.current_pipeline.get_pipeline_info()
            
            status_msg = f"""✅ **Modelo cargado exitosamente**
                            **Modelo:** {model_choice}
                            **Tipo:** {info['model_type']}
                            **Chunks en vectorstore:** {info['vectorstore_chunks']}
                            **Top-K retrieval:** {info['top_k']}
                            """
            
            if info['model_type'] == 'local':
                status_msg += f"""**Parámetros:** {info.get('parameters', 'N/A')}"""
            
            logger.info(f"✅ Modelo cargado: {model_choice}")
            return status_msg
            
        except Exception as e:
            error_msg = f"❌ Error cargando modelo: {str(e)}"
            logger.error(error_msg, exc_info=True) # exc_info=True da más detalles en el log
            return error_msg
    
    def query_model(
        self, 
        user_query: str, 
        temperature: float,
        top_k: int,
        show_sources: bool
    ) -> Tuple[str, str]:
        """Procesa una query del usuario"""
        
        if not self.current_pipeline:
            return "⚠️ **Por favor selecciona y carga un modelo primero**", ""
        
        if not user_query.strip():
            return "⚠️ **Por favor escribe una pregunta**", ""
        
        try:
            logger.info(f"💬 Query: {user_query[:100]}...")
            
            # Actualizar top_k (esto estaba en tu código original, es bueno)
            self.current_pipeline.top_k = top_k
            
            # Ejecutar query
            result = self.current_pipeline.query(user_query, return_sources=show_sources)
            
            # Formatear respuesta
            response = f"""### 🤖 Respuesta de {self.current_model}

{result['response']}

---
*Modelo usado: {result['model_name']}*
"""
            
            # Formatear fuentes
            sources = ""
            if show_sources and 'sources' in result:
                sorted_sources = sorted(result['sources'], key=lambda x: x['distance'])
                
                sources = "### 📚 Documentos Fuente\n\n"
                for i, doc in enumerate(sorted_sources, 1):
                    sources += f"**{i}. {doc['source']}** - Distancia: {doc['distance']:.3f}\n"
            
            return response, sources
            
        except Exception as e:
            error_msg = f"❌ **Error procesando query:** {str(e)}"
            logger.error(error_msg, exc_info=True)
            return error_msg, ""
    
    def create_interface(self) -> gr.Blocks:
        """Crea la interfaz Gradio"""
        
        with gr.Blocks(
            title="DeepLearnAssist - RAG System",
            theme=gr.themes.Soft()
        ) as demo:
            
            # Header
            gr.Markdown("""
            # 🧠 DeepLearnAssist
            ### Sistema RAG para Análisis de Arquitecturas de Deep Learning
            ### Redes Neuronales - FIIS UNI 2025
            ### Grupo 1: Candia Nina Daryl, Callao Pimentel Marcelo, Gonzales Requejo Erick, Trejo Noreña pablo, Vega Montenegro Saúl.
            
            **Compara modelos locales (Mistral, LoRA y FFT) vs Claude API**
            """)
            
            with gr.Row():
                # Columna izquierda: Configuración
                with gr.Column(scale=1):
                    gr.Markdown("### ⚙️ Configuración")
                    
                    # ### CAMBIO ###: Usar las claves de DISPLAY_MODELS
                    model_dropdown = gr.Dropdown(
                        choices=list(self.DISPLAY_MODELS.keys()),
                        value=list(self.DISPLAY_MODELS.keys())[0],  # Default: Mistral 7B
                        label="Seleccionar Modelo",
                        info="Elige el modelo a usar"
                    )
                    
                    # Botón para cargar modelo
                    load_btn = gr.Button("🔄 Cargar Modelo", variant="primary")
                    
                    # Status del modelo
                    model_status = gr.Markdown("⚠️ Selecciona y carga un modelo")
                    
                    gr.Markdown("---")
                    
                    # Parámetros de generación
                    gr.Markdown("### 🎚️ Parámetros")
                    
                    temperature = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.7,
                        step=0.1,
                        label="Temperature",
                        info="Creatividad (0.1=conservador, 1.0=creativo)"
                    )
                    
                    top_k = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=3,
                        step=1,
                        label="Top-K Retrieval",
                        info="Número de documentos a recuperar"
                    )
                    
                    show_sources = gr.Checkbox(
                        value=True,
                        label="Mostrar documentos fuente"
                    )
                
                # Columna derecha: Chat
                with gr.Column(scale=2):
                    gr.Markdown("### 💬 Chat")
                    
                    # Input del usuario
                    user_input = gr.Textbox(
                        label="Tu pregunta",
                        placeholder="Ej: Explica ResNet y sus skip connections",
                        lines=3
                    )
                    
                    # Botón de enviar
                    submit_btn = gr.Button("🚀 Enviar", variant="primary")
                    
                    # Outputs
                    response_output = gr.Markdown(
                        label="Respuesta",
                        value="*Carga un modelo y haz una pregunta...*"
                    )
                    
                    sources_output = gr.Markdown(
                        label="Fuentes",
                        value=""
                    )
            
            # Ejemplos
            gr.Markdown("---")
            gr.Markdown("### 📝 Ejemplos de Preguntas")
            
            gr.Examples(
                examples=[
                    ["Explica qué es ResNet y sus skip connections"],
                    ["¿Cómo funciona el mecanismo de atención en Transformers?"],
                    ["Dame código PyTorch de una U-Net para segmentación"],
                    ["Compara GANs vs VAEs para generación de imágenes"],
                    ["¿Cuándo usar CNNs vs Transformers para visión por computadora?"]
                ],
                inputs=user_input
            )
            
            # Event handlers
            load_btn.click(
                fn=self.load_model,
                inputs=[model_dropdown],
                outputs=[model_status]
            )
            
            submit_btn.click(
                fn=self.query_model,
                inputs=[user_input, temperature, top_k, show_sources],
                outputs=[response_output, sources_output]
            )
            
            # También permitir Enter para enviar
            user_input.submit(
                fn=self.query_model,
                inputs=[user_input, temperature, top_k, show_sources],
                outputs=[response_output, sources_output]
            )
        
        return demo
    
    def launch(self, **kwargs):
        """Lanza la interfaz Gradio"""
        demo = self.create_interface()
        logger.info("🚀 Lanzando interfaz Gradio...")
        demo.launch(**kwargs)


# Ejecutar directamente
if __name__ == "__main__":
    ui = DeepLearnAssistUI()
    ui.launch(
        server_name="0.0.0.0",  # Permite acceso desde red local
        server_port=7860,
        share=False # Cambiar a True para obtener link público
    )