import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import logging

# Configuración para cargar modelos en 4-bits (para que quepan en 8GB VRAM)
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# --- CONFIGURACIÓN CENTRAL DE MODELOS ---
MODEL_CONFIG = {
    # --- Modelos Nuevos Cuantizados (para probar) ---
    "llama3-8b": {
        "model_id": "meta-llama/Llama-3-8B-Instruct",
        "type": "quantized",
        "requires_hf_login": True 
    },
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "type": "quantized",
        "requires_hf_login": False
    },
    "phi3-mini": {
        "model_id": "microsoft/Phi-3-mini-4k-instruct",
        "type": "quantized",
        "requires_hf_login": False
    },
    
    # --- Tus Modelos Antiguos (LoRA) ---
    "gpt2-lora": {
        "base_model_id": "gpt2",
        "adapter_path": "models/gpt2-lora/final",
        "type": "lora"
    },
    "gpt2medium-lora": {
        "base_model_id": "gpt2-medium",
        "adapter_path": "models/gpt2medium-lora/final",
        "type": "lora"
    },

    # --- Tus Modelos Antiguos (Fine-tuned) ---
    "gpt2-finetuned": {
        "model_id": "models/gpt2-finetuned",
        "type": "finetuned"
    },
    "gpt2-finetunedV0": {
        "model_id": "models/gpt2-finetunedV0",
        "type": "finetuned"
    }
}
# --- FIN DE LA CONFIGURACIÓN ---

def load_model_and_tokenizer(model_key: str):
    """
    Carga un modelo y tokenizador basado en la clave (key) de MODEL_CONFIG.
    Maneja 4-bit, LoRA, y fine-tuning completo.
    """
    if model_key not in MODEL_CONFIG:
        raise ValueError(f"Clave de modelo '{model_key}' no encontrada en MODEL_CONFIG.")
        
    config = MODEL_CONFIG[model_key]
    model_type = config["type"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Cargando modelo: '{model_key}' (Tipo: {model_type}) en {device}...")
    
    tokenizer = None
    model = None
    
    try:
        if model_type == "quantized":
            # Carga modelo 4-bit de Hugging Face
            model_id = config["model_id"]
            use_auth = config.get("requires_hf_login", False)
            
            tokenizer = AutoTokenizer.from_pretrained(model_id, use_auth_token=use_auth)
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=quantization_config,
                device_map="auto", 
                torch_dtype=torch.float16,
                use_auth_token=use_auth,
                trust_remote_code=True 
            )

        elif model_type == "lora":
            # Carga modelo base + adaptador LoRA
            base_model_id = config["base_model_id"]
            adapter_path = config["adapter_path"]

            base_model = AutoModelForCausalLM.from_pretrained(base_model_id).to(device)
            tokenizer = AutoTokenizer.from_pretrained(base_model_id)
            
            model = PeftModel.from_pretrained(base_model, adapter_path)
            model = model.merge_and_unload() # Fusiona pesos
            
            print(f"✅ Modelo LoRA '{model_key}' cargado y fusionado.")

        elif model_type == "finetuned":
            # Carga modelo fine-tuned completo desde ruta local
            model_id = config["model_id"]
            model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
            tokenizer = AutoTokenizer.from_pretrained(model_id)
                
            print(f"✅ Modelo Fine-tuned '{model_key}' cargado.")

        else:
            raise ValueError(f"Tipo de modelo '{model_type}' desconocido.")
            
        # ==================================================================
        # --- FIX UNIVERSAL PARA PADDING (Esto arregla Mistral y GPT2) ---
        if tokenizer.pad_token is None:
            print(f"   -> Alerta: tokenizer.pad_token no encontrado. Seteando pad_token = eos_token")
            tokenizer.pad_token = tokenizer.eos_token
        # ==================================================================
        
        print(f"✅ Modelo '{model_key}' cargado exitosamente.")
        return model, tokenizer

    except Exception as e:
        logging.error(f"❌ Error cargando modelo '{model_key}': {e}")
        return None, None