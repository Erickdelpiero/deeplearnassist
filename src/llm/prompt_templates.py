# src/llm/dia3_2_prompt_templates.py
"""
OBJETIVO: Crear las instrucciones que le daremos a Claude
¿QUÉ ES UN PROMPT?: Las instrucciones que le das al LLM (como una receta de cocina)
¿POR QUÉ IMPORTANTE?: Un buen prompt = mejores respuestas + mejor código
"""

def get_system_prompt():
    """
    SYSTEM PROMPT: Le dice a Claude quién es y cómo debe comportarse
    Es como darle su "personalidad" y "expertise"
    """
    return """Eres un experto profesor de Deep Learning con PhD en Computer Science.

            Tu especialidad es explicar arquitecturas de redes neuronales de forma clara y generar código PyTorch limpio.

            REGLAS:
            1. Explica conceptos de forma simple pero técnicamente precisa
            2. Usa analogías cuando sea útil
            3. Genera código PyTorch funcional y bien comentado
            4. Siempre cita el paper original cuando uses información de los fragmentos
            5. Si no tienes suficiente información, di "No hay suficiente contexto en los papers proporcionados"

            FORMATO DE RESPUESTA:
            - Explicación clara (2-3 párrafos)
            - Código PyTorch (si aplica)
            - Referencias a los papers
            """


def get_explanation_prompt(query, context_chunks):
    """
    EXPLANATION PROMPT: Para generar explicaciones técnicas
    
    Args:
        query: La pregunta del usuario (ej: "Explica ResNet")
        context_chunks: Los fragmentos relevantes del RAG (top-5)
    
    Returns:
        El prompt completo que le enviaremos a Claude
    """
    
    # Formatear los chunks como contexto
    context = "\n\n".join([
        f"[PAPER: {chunk['paper']}]\n{chunk['text'][:500]}..."
        for chunk in context_chunks
    ])
    
    prompt = f"""Basándote en los siguientes fragmentos de papers académicos, responde la pregunta del usuario.

                FRAGMENTOS DE PAPERS:
                {context}

                PREGUNTA DEL USUARIO:
                {query}

                Proporciona:
                1. Una explicación clara y técnica (2-3 párrafos)
                2. Cita los papers relevantes al final

                No inventes información que no esté en los fragmentos proporcionados.
                """
    
    return prompt


def get_code_generation_prompt(query, context_chunks):
    """
    CODE PROMPT: Para generar código PyTorch
    
    Similar al anterior, pero enfocado en código
    """
    
    context = "\n\n".join([
        f"[PAPER: {chunk['paper']}]\n{chunk['text'][:500]}..."
        for chunk in context_chunks
    ])
    
    prompt = f"""Basándote en los siguientes fragmentos de papers, genera código PyTorch para: {query}

                FRAGMENTOS DE PAPERS:
                {context}

                REQUISITOS DEL CÓDIGO:
                1. PyTorch funcional (imports correctos)
                2. Comentarios explicativos
                3. Clase con __init__ y forward
                4. Ejemplo de uso al final
                5. Sigue las especificaciones del paper original

                Genera SOLO el código, sin explicaciones adicionales.
                """
    
    return prompt


def get_complete_prompt(query, context_chunks):
    """
    COMPLETE PROMPT: Explicación + Código juntos
    Esto es lo que usaremos normalmente
    """
    
    context = "\n\n".join([
        f"[PAPER: {chunk['paper']}]\n{chunk['text'][:500]}..."
        for chunk in context_chunks
    ])
    
    prompt = f"""Basándote en los siguientes fragmentos de papers académicos, responde completamente la pregunta del usuario.

                FRAGMENTOS DE PAPERS:
                {context}

                PREGUNTA DEL USUARIO:
                {query}

                PROPORCIONA:

                1. EXPLICACIÓN (2-3 párrafos):
                - Concepto principal
                - Cómo funciona
                - Por qué es importante

                2. CÓDIGO PYTORCH (si aplica):
                ```python
                # Código funcional aquí
                ```

                3. REFERENCIAS:
                - Papers citados

                Sé técnicamente preciso pero claro.
                """
    
    return prompt


# Testing de las plantillas
if __name__ == "__main__":
    print("🧪 TESTING DE PROMPTS\n")
    print("=" * 60)
    
    # Ejemplo de chunks (simulados)
    example_chunks = [
        {
            'paper': 'CNNs_ResNet',
            'text': 'Deep Residual Learning introduces skip connections that allow gradients to flow directly through the network...'
        },
        {
            'paper': 'CNNs_ResNet', 
            'text': 'The residual learning framework addresses the degradation problem in very deep networks...'
        }
    ]
    
    # Test 1: System prompt
    print("1️⃣  SYSTEM PROMPT:")
    print("-" * 60)
    print(get_system_prompt()[:200] + "...\n")
    
    # Test 2: Explanation prompt
    print("2️⃣  EXPLANATION PROMPT:")
    print("-" * 60)
    prompt = get_explanation_prompt("¿Qué es ResNet?", example_chunks)
    print(prompt[:300] + "...\n")
    
    # Test 3: Complete prompt
    print("3️⃣  COMPLETE PROMPT:")
    print("-" * 60)
    prompt = get_complete_prompt("Explica ResNet y dame código", example_chunks)
    print(prompt[:300] + "...\n")
    
    print("=" * 60)
    print("✅ PLANTILLAS CREADAS CORRECTAMENTE")
    print("\n💡 Estas plantillas se usarán en el pipeline completo")