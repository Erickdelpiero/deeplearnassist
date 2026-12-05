import torch
import time
from src.llm.local_model import load_model_and_tokenizer, MODEL_CONFIG

# --- CONFIGURACIÓN DE LA PRUEBA ---

# ‼️ Decide qué modelos probar. Comenta los que no quieras.
MODELS_TO_TEST = [
    # --- Nuevos Modelos (requieren 4-bit) ---
    #"llama3-8b",
    "mistral-7b",
    #"phi3-mini",
    
    # --- Tus Modelos Antiguos ---
    #"gpt2medium-lora",
    #"gpt2-lora",
    #"gpt2-finetuned",
    #"gpt2-finetunedV0",
]

# El prompt que quieres usar para la prueba
PROMPT = "Explica qué es ResNet y sus skip connections" 

# Parámetros de generación
MAX_NEW_TOKENS = 100 # Mantener bajo para pruebas rápidas
TEMPERATURE = 0.3
DO_SAMPLE = True

# --- FIN DE CONFIGURACIÓN ---

def generate_response(model, tokenizer, prompt_text):
    """
    Función helper para generar texto con el modelo y tokenizador.
    """
    device = model.device
    
    # Algunos modelos (Llama 3) usan un formato de chat.
    # Para una prueba simple, solo usamos el prompt de usuario.
    # Para Llama 3, el formato <|start_header_id|>user<|end_header_id|>... es mejor,
    # pero para "ResNet es", esto es suficiente.
    
    # Para Llama 3 y Phi-3, es buena idea añadir el token de "assistant"
    if "llama3" in tokenizer.name_or_path or "Phi-3" in tokenizer.name_or_path:
        messages = [
            {"role": "user", "content": prompt_text}
        ]
        # 'apply_chat_template' prepara el prompt correctamente
        inputs_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(inputs_text, return_tensors="pt", padding=True).to(device)
    else:
        # Formato simple para GPT2 y Mistral
        inputs = tokenizer(prompt_text, return_tensors="pt", padding=True).to(device)

    # Generar salida
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=DO_SAMPLE,
            pad_token_id=tokenizer.pad_token_id
        )
    
    # Decodificar solo los tokens nuevos generados
    input_length = inputs.input_ids.shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    
    return response

def run_test_suite():
    print("="*80)
    print(f"🧪 INICIANDO SUITE DE PRUEBAS DE GENERACIÓN")
    print(f"Prompt de prueba: '{PROMPT}'")
    print("="*80)
    
    for model_key in MODELS_TO_TEST:
        if model_key not in MODEL_CONFIG:
            print(f"\n--- ⚠️ Modelo '{model_key}' omitido (no en config) ---")
            continue
            
        print(f"\n{'─'*80}")
        print(f"🧪 Probando: {model_key}")
        print(f"{'─'*80}")
        
        t_start_load = time.time()
        
        # 1. Cargar modelo
        model, tokenizer = load_model_and_tokenizer(model_key)
        
        if model is None or tokenizer is None:
            print(f"❌ No se pudo cargar '{model_key}'. Omitiendo.")
            continue
            
        t_elapsed_load = time.time() - t_start_load
        print(f"⏱️  Tiempo de carga: {t_elapsed_load:.2f}s")
        
        # 2. Generar respuesta
        t_start_gen = time.time()
        try:
            response = generate_response(model, tokenizer, PROMPT)
            t_elapsed_gen = time.time() - t_start_gen
            
            print(f"⏱️  Tiempo de generación: {t_elapsed_gen:.2f}s")
            print(f"💬 Prompt: '{PROMPT}'")
            print(f"💬 Respuesta: ...\n{response}\n")
            
        except Exception as e:
            print(f"❌ Error durante la generación con '{model_key}': {e}")
            
        # 3. Limpiar memoria (importante para GPU de 8GB)
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"🗑️  Memoria de '{model_key}' liberada.")

    print("\n" + "="*80)
    print("✅ SUITE DE PRUEBAS COMPLETADA")
    print("="*80)

if __name__ == "__main__":
    # Asegúrate de haber instalado 'bitsandbytes'
    try:
        import bitsandbytes
    except ImportError:
        print("="*80)
        print("‼️ ERROR: 'bitsandbytes' no está instalado.")
        print("Ejecuta: pip install bitsandbytes")
        print("Es necesario para la carga 4-bit.")
        print("="*80)
        exit(1)
        
    # Si vas a usar Llama 3, logueate primero en tu terminal:
    # huggingface-cli login
    
    run_test_suite()