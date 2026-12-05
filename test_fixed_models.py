"""
Test: Verificar que todos los modelos cargan correctamente
"""
from src.llm.local_model import LocalGPT2Model
from pathlib import Path

models_to_test = []

# Detectar modelos disponibles
models_dir = Path("models")
for model_path in models_dir.iterdir():
    if model_path.is_dir() and not model_path.name.startswith('.'):
        models_to_test.append(model_path.name)

print("="*70)
print("TEST: CARGA DE TODOS LOS MODELOS")
print("="*70)

for model_name in models_to_test:
    print(f"\n{'─'*70}")
    print(f"🧪 Testing: {model_name}")
    print(f"{'─'*70}")
    
    try:
        model = LocalGPT2Model(model_name)
        info = model.get_model_info()
        
        print(f"✅ Cargado exitosamente")
        print(f"   Tipo: {info['model_type']}")
        print(f"   Parámetros: {info['parameters']:,}")
        print(f"   Device: {info['device']}")
        
        # Generación simple (SIN max_new_tokens)
        prompt = "ResNet es"
        print(f"\n🔄 Generando con prompt: '{prompt}'")
        
        response = model.generate(
            prompt=prompt,
            max_length=100,  # Cambio aquí
            temperature=0.8
        )
        
        print(f"💬 Respuesta ({len(response)} chars): {response[:200]}...")
        
    except Exception as e:
        print(f"❌ Error: {e}")

print("\n" + "="*70)
print("✅ TEST COMPLETADO")
print("="*70)