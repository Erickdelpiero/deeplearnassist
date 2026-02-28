# src/llm/dia3_1_test_api.py
"""
OBJETIVO: Verificar que tu API key funciona
¿QUÉ HACE?: Envía un mensaje simple a Claude y recibe respuesta
¿POR QUÉ?: Antes de conectar con RAG, verificamos que la API funciona
"""

import os
from dotenv import load_dotenv
from anthropic import Anthropic

# Cargar variables de entorno
load_dotenv()
api_key = os.getenv('ANTHROPIC_API_KEY')

if not api_key or len(api_key) < 20:
    print("❌ API Key no configurada correctamente")
    print("   Edita el archivo .env y agrega tu ANTHROPIC_API_KEY")
    exit(1)

print(f"✅ API Key encontrada: {api_key[:15]}...\n")

# Crear cliente de Anthropic
print("🔌 Conectando con Claude API...")
client = Anthropic(api_key=api_key)

# Enviar mensaje de prueba
print("📤 Enviando mensaje de prueba...\n")

try:
    message = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=100,
        messages=[
            {
                "role": "user", 
                "content": "Di 'hola' en una línea"
            }
        ]
    )
    
    # Extraer respuesta
    respuesta = message.content[0].text
    
    print("✅ RESPUESTA DE CLAUDE:")
    print(f"   {respuesta}\n")
    
    print("=" * 60)
    print("✅ API FUNCIONANDO CORRECTAMENTE")
    print("=" * 60)
    print(f"\n💰 Costo de este test: ~$0.001")
    print("🚀 Listo para continuar con el Día 3\n")
    
except Exception as e:
    print(f"❌ ERROR: {str(e)}")
    print("\n⚠️  Verifica:")
    print("   1. Tu API key está activa en console.anthropic.com")
    print("   2. Tienes créditos disponibles")
    print("   3. Tu conexión a internet funciona")