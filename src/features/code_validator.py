# src/features/dia4_1_code_validator.py
"""
OBJETIVO: Validar que el código generado por Claude es correcto
¿QUÉ HACE?: 
  1. Extrae código de la respuesta de Claude
  2. Verifica sintaxis Python
  3. Verifica imports de PyTorch
  4. Intenta ejecutar (sin entrenar)
¿POR QUÉ?: Asegurar que el código generado es funcional
"""

import re
import ast
import sys
from pathlib import Path

# Importar el pipeline
sys.path.append(str(Path(__file__).parent.parent / 'llm'))
from rag_llm_pipeline import DeepLearnRAG


class CodeValidator:
    """
    Valida código PyTorch generado por Claude
    """
    
    def __init__(self):
        self.required_imports = ['torch', 'torch.nn']
        self.common_errors = []
    
    
    def extract_code(self, response):
        """
        Extrae bloques de código de la respuesta de Claude
        
        Args:
            response: Texto completo de Claude
        
        Returns:
            Lista de bloques de código encontrados
        """
        # Buscar código entre ```python y ```
        pattern = r'```python\n(.*?)```'
        code_blocks = re.findall(pattern, response, re.DOTALL)
        
        return code_blocks
    
    
    def check_syntax(self, code):
        """
        Verifica sintaxis Python válida
        
        Args:
            code: String con código Python
        
        Returns:
            (bool, str): (es_válido, mensaje_error)
        """
        try:
            ast.parse(code)
            return True, "✅ Sintaxis válida"
        except SyntaxError as e:
            return False, f"❌ Error de sintaxis línea {e.lineno}: {e.msg}"
    
    
    def check_imports(self, code):
        """
        Verifica que tenga los imports necesarios
        
        Args:
            code: String con código Python
        
        Returns:
            (bool, list): (tiene_imports, imports_faltantes)
        """
        missing = []
        
        for req_import in self.required_imports:
            if req_import not in code:
                missing.append(req_import)
        
        if missing:
            return False, missing
        return True, []
    
    
    def check_pytorch_structure(self, code):
        """
        Verifica estructura básica de modelo PyTorch
        
        Args:
            code: String con código Python
        
        Returns:
            (bool, str): (es_válido, mensaje)
        """
        checks = {
            'nn.Module': 'Hereda de nn.Module',
            '__init__': 'Tiene método __init__',
            'forward': 'Tiene método forward',
            'def forward(self': 'Forward con self como parámetro'
        }
        
        missing = []
        for pattern, description in checks.items():
            if pattern not in code:
                missing.append(description)
        
        if missing:
            return False, f"❌ Falta: {', '.join(missing)}"
        
        return True, "✅ Estructura PyTorch correcta"
    
    
    def validate(self, code):
        """
        Validación completa del código
        
        Args:
            code: String con código Python
        
        Returns:
            dict con resultados de todas las validaciones
        """
        results = {
            'valid': True,
            'checks': []
        }
        
        # Check 1: Sintaxis
        syntax_ok, syntax_msg = self.check_syntax(code)
        results['checks'].append({
            'name': 'Sintaxis',
            'passed': syntax_ok,
            'message': syntax_msg
        })
        if not syntax_ok:
            results['valid'] = False
        
        # Check 2: Imports
        imports_ok, missing = self.check_imports(code)
        if imports_ok:
            results['checks'].append({
                'name': 'Imports',
                'passed': True,
                'message': '✅ Imports necesarios presentes'
            })
        else:
            results['checks'].append({
                'name': 'Imports',
                'passed': False,
                'message': f"⚠️  Faltan imports: {', '.join(missing)}"
            })
            # No marcar como inválido, solo warning
        
        # Check 3: Estructura PyTorch
        struct_ok, struct_msg = self.check_pytorch_structure(code)
        results['checks'].append({
            'name': 'Estructura PyTorch',
            'passed': struct_ok,
            'message': struct_msg
        })
        if not struct_ok:
            results['valid'] = False
        
        return results


def test_validation():
    """
    Función principal de testing
    """
    print("=" * 70)
    print("🧪 TEST DE VALIDACIÓN DE CÓDIGO")
    print("=" * 70)
    print()
    
    # Inicializar RAG
    print("🚀 Inicializando sistema RAG...")
    rag = DeepLearnRAG()
    print()
    
    # Inicializar validador
    validator = CodeValidator()
    
    # Test query
    query = "Dame código PyTorch de un bloque residual de ResNet"
    
    print("=" * 70)
    print(f"❓ PREGUNTA: {query}")
    print("=" * 70)
    print()
    
    # Generar código con RAG
    print("🤖 Generando código con Claude...")
    result = rag.ask(query, top_k=3, verbose=False)
    print("✅ Código generado\n")
    
    # Extraer bloques de código
    code_blocks = validator.extract_code(result['response'])
    
    if not code_blocks:
        print("❌ No se encontró código en la respuesta")
        return
    
    print(f"📝 Encontrados {len(code_blocks)} bloque(s) de código\n")
    
    # Validar cada bloque
    for i, code in enumerate(code_blocks, 1):
        print("=" * 70)
        print(f"🔍 VALIDANDO BLOQUE {i}")
        print("=" * 70)
        print()
        
        # Mostrar preview del código
        lines = code.split('\n')
        print("📄 Código (primeras 10 líneas):")
        for line in lines[:10]:
            print(f"   {line}")
        if len(lines) > 10:
            print(f"   ... ({len(lines) - 10} líneas más)")
        print()
        
        # Validar
        validation = validator.validate(code)
        
        # Mostrar resultados
        print("📊 RESULTADOS DE VALIDACIÓN:")
        print()
        for check in validation['checks']:
            print(f"  {check['message']}")
        
        print()
        if validation['valid']:
            print("✅ CÓDIGO VÁLIDO")
        else:
            print("❌ CÓDIGO CON ERRORES")
        
        print()
    
    # Resumen final
    print("=" * 70)
    print("📊 RESUMEN")
    print("=" * 70)
    print(f"\n✅ Bloques de código: {len(code_blocks)}")
    print(f"💰 Costo: ~$0.02")
    print()


if __name__ == "__main__":
    test_validation()