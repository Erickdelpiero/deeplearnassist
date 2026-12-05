"""
Generador principal de dataset con dual API (Claude + Gemini)
VERSIÓN CORREGIDA con mejor manejo de errores
"""

import os
import json
import random
from typing import Dict, List, Tuple
from pathlib import Path

from .config import TRAINING_CONFIG, PAPERS, QUESTION_TYPES
from .prompts import get_prompt, PROMPT_TEMPLATES, PAPER_INFO
from .utils import APIClient, ResponseParser, DatasetSaver, ProgressTracker, load_rag_context
from .validators import DatasetValidator, DatasetQualityAnalyzer

class DatasetGenerator:
    """Generador profesional de dataset con dual API"""
    
    def __init__(self, config: Dict = None):
        """
        Inicializa el generador
        
        Args:
            config: configuración personalizada (opcional)
        """
        self.config = config or TRAINING_CONFIG
        self.papers = self.config['papers']
        self.question_types = self.config['question_types']
        
        # Inicializar clientes de API
        print("🔧 Inicializando clientes de API...")
        try:
            self.claude_client = APIClient('claude', self.config['apis']['claude'])
            print("  ✅ Claude API lista")
        except Exception as e:
            print(f"  ⚠️  Claude API no disponible: {e}")
            self.claude_client = None
        
        try:
            self.gemini_client = APIClient('gemini', self.config['apis']['gemini'])
            print("  ✅ Gemini API lista")
        except Exception as e:
            print(f"  ⚠️  Gemini API no disponible: {e}")
            self.gemini_client = None
        
        if not self.claude_client and not self.gemini_client:
            raise ValueError("❌ No hay APIs disponibles. Verifica tus API keys.")
        
        # Inicializar validador
        self.validator = DatasetValidator(self.config)
        
        # Inicializar savers
        self.claude_saver = DatasetSaver(str(self.config['output']['claude_raw']))
        self.gemini_saver = DatasetSaver(str(self.config['output']['gemini_raw']))
        
        # Progress tracker
        self.tracker = ProgressTracker(
            self.config['target_size'],
            self.papers
        )
        
        print("✅ Generador inicializado\n")
    
    def generate_example(
        self, 
        paper_name: str, 
        question_type: str, 
        api: str,
        example_num: int
    ) -> Tuple[bool, Dict]:
        """
        Genera un único ejemplo
        
        Args:
            paper_name: nombre del paper
            question_type: tipo de pregunta
            api: 'claude' o 'gemini'
            example_num: número del ejemplo
            
        Returns:
            (success, example): tupla con éxito y el ejemplo
        """
        try:
            # Seleccionar cliente
            client = self.claude_client if api == 'claude' else self.gemini_client
            
            if not client:
                print(f"    ❌ Cliente {api} no disponible")
                return False, {}
            
            # Obtener prompt
            prompt_kwargs = self._prepare_prompt_kwargs(paper_name, question_type)
            
            # DEBUG: Verificar que se obtuvieron los kwargs necesarios
            if not prompt_kwargs:
                print(f"    ❌ No se pudieron preparar kwargs")
                return False, {}
            
            prompt = get_prompt(api, question_type, paper_name, **prompt_kwargs)
            
            if not prompt:
                print(f"    ❌ No se pudo generar prompt")
                return False, {}
            
            # Generar con API
            response_text = client.generate(prompt)
            
            if not response_text:
                print(f"    ❌ API no devolvió respuesta")
                return False, {}
            
            # Parsear respuesta
            example = ResponseParser.extract_json(response_text)
            
            if not example or not ResponseParser.validate_json_structure(example):
                print(f"    ⚠️  JSON inválido o incompleto")
                return False, {}
            
            # Validar calidad
            is_valid, errors = self.validator.validate_example(example)
            
            if not is_valid:
                print(f"    ⚠️  Ejemplo no pasó validación:")
                for error in errors[:2]:  # Mostrar primeros 2 errores
                    print(f"       - {error}")
                return False, {}
            
            return True, example
            
        except Exception as e:
            print(f"    ❌ Error en generate_example: {e}")
            import traceback
            traceback.print_exc()
            return False, {}
    
    def _prepare_prompt_kwargs(self, paper_name: str, question_type: str) -> Dict:
        """Prepara argumentos adicionales para el prompt"""
        kwargs = {}
        
        # Obtener contexto RAG
        vectorstore_path = str(self.config.get('vectorstore_path', 'data/vectorstore'))
        try:
            context = load_rag_context(paper_name, vectorstore_path, top_k=3)
            kwargs['rag_context'] = context
        except Exception as e:
            print(f"    ⚠️  Error cargando contexto RAG: {e}")
            # Usar contexto genérico como fallback
            kwargs['rag_context'] = f"Technical information about {paper_name} architecture."
        
        # Para comparaciones, seleccionar paper aleatorio para comparar
        if question_type == 'technical_comparison':
            other_papers = [p for p in self.papers if p != paper_name]
            if other_papers:
                kwargs['comparison_architecture'] = random.choice(other_papers)
            else:
                kwargs['comparison_architecture'] = 'VGG'  # Fallback
        
        return kwargs
    
    def generate_for_paper(
        self, 
        paper_name: str
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Genera todos los ejemplos para un paper
        
        Returns:
            (claude_examples, gemini_examples)
        """
        print(f"\n{'='*60}")
        print(f"📄 Paper: {paper_name}")
        print(f"{'='*60}")
        
        claude_examples = []
        gemini_examples = []
        
        # Generar con Claude
        if self.claude_client:
            print("\n🤖 Generando con Claude API...")
            for qtype_info in self.question_types['claude']:
                qtype = qtype_info['type']
                count = qtype_info['count']
                
                print(f"\n  📝 Tipo: {qtype} ({count} ejemplos)")
                
                for i in range(count):
                    print(f"    [{i+1}/{count}] Generando...", end=" ", flush=True)
                    
                    success, example = self.generate_example(
                        paper_name, qtype, 'claude', i+1
                    )
                    
                    if success:
                        claude_examples.append(example)
                        self.claude_saver.add_example(example)
                        self.claude_saver.save_incremental()
                        self.tracker.update(paper_name, qtype, True)
                        print("✅")
                    else:
                        self.tracker.update(paper_name, qtype, False)
                        print("❌")
        
        # Generar con Gemini
        if self.gemini_client:
            print("\n🤖 Generando con Gemini API...")
            for qtype_info in self.question_types['gemini']:
                qtype = qtype_info['type']
                count = qtype_info['count']
                
                print(f"\n  📝 Tipo: {qtype} ({count} ejemplos)")
                
                for i in range(count):
                    print(f"    [{i+1}/{count}] Generando...", end=" ", flush=True)
                    
                    success, example = self.generate_example(
                        paper_name, qtype, 'gemini', i+1
                    )
                    
                    if success:
                        gemini_examples.append(example)
                        self.gemini_saver.add_example(example)
                        self.gemini_saver.save_incremental()
                        self.tracker.update(paper_name, qtype, True)
                        print("✅")
                    else:
                        self.tracker.update(paper_name, qtype, False)
                        print("❌")
        
        # Progreso
        self.tracker.print_progress()
        
        return claude_examples, gemini_examples
    
    def generate_complete_dataset(self) -> Dict:
        """
        Genera el dataset completo
        
        Returns:
            dict: estadísticas de generación
        """
        print("="*70)
        print("🚀 INICIANDO GENERACIÓN DE DATASET")
        print("="*70)
        print(f"\n📊 Configuración:")
        print(f"  Papers: {len(self.papers)}")
        print(f"  Ejemplos por paper: {self.config['generation']['examples_per_paper']}")
        print(f"  Total objetivo: {self.config['target_size']} ejemplos")
        print(f"  APIs activas: ", end="")
        apis = []
        if self.claude_client:
            apis.append("Claude")
        if self.gemini_client:
            apis.append("Gemini")
        print(", ".join(apis))
        
        all_claude_examples = []
        all_gemini_examples = []
        
        # Generar para cada paper
        for paper in self.papers:
            try:
                claude_ex, gemini_ex = self.generate_for_paper(paper)
                all_claude_examples.extend(claude_ex)
                all_gemini_examples.extend(gemini_ex)
            except KeyboardInterrupt:
                print("\n\n⚠️  Generación interrumpida por usuario")
                break
            except Exception as e:
                print(f"\n❌ Error en paper {paper}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Guardar final
        print("\n" + "="*70)
        print("💾 GUARDANDO DATASET FINAL")
        print("="*70)
        
        self.claude_saver.save()
        self.gemini_saver.save()
        
        print(f"  ✅ Claude examples: {len(all_claude_examples)}")
        print(f"  ✅ Gemini examples: {len(all_gemini_examples)}")
        
        # Combinar y guardar
        all_examples = all_claude_examples + all_gemini_examples
        combined_path = self.config['output']['combined_raw']
        
        with open(combined_path, 'w', encoding='utf-8') as f:
            json.dump(all_examples, f, indent=2, ensure_ascii=False)
        
        print(f"  ✅ Combined dataset: {len(all_examples)} ejemplos")
        print(f"     {combined_path}")
        
        # Estadísticas finales
        stats = self.tracker.get_stats()
        
        print("\n" + "="*70)
        print("📈 ESTADÍSTICAS FINALES")
        print("="*70)
        print(f"  ✅ Completados: {stats['completed']}")
        print(f"  ❌ Fallidos: {stats['failed']}")
        
        # ARREGLADO: Manejo de división por cero
        total_attempts = stats['completed'] + stats['failed']
        if total_attempts > 0:
            success_rate = (stats['completed'] / total_attempts) * 100
            print(f"  📊 Tasa de éxito: {success_rate:.1f}%")
        else:
            print(f"  ⚠️  No se intentó generar ningún ejemplo - revisa configuración")
            
        print(f"  ⏱️  Tiempo total: {stats['elapsed_time']/60:.1f} minutos")
        
        if stats['rate_per_min'] > 0:
            print(f"  🚀 Velocidad: {stats['rate_per_min']:.1f} ejemplos/min")
        
        if stats['by_paper']:
            print(f"\n  📚 Por paper:")
            for paper, count in stats['by_paper'].items():
                print(f"     {paper}: {count}")
        
        if stats['by_type']:
            print(f"\n  📝 Por tipo:")
            for qtype, count in stats['by_type'].items():
                print(f"     {qtype}: {count}")
        
        return {
            'total_generated': len(all_examples),
            'claude_examples': len(all_claude_examples),
            'gemini_examples': len(all_gemini_examples),
            'stats': stats,
            'output_files': {
                'claude': str(self.config['output']['claude_raw']),
                'gemini': str(self.config['output']['gemini_raw']),
                'combined': str(combined_path)
            }
        }
    
    def process_and_split_dataset(self, combined_path: str = None) -> Dict:
        """
        Procesa el dataset combinado y lo divide en train/val
        
        Args:
            combined_path: ruta al dataset combinado (opcional)
            
        Returns:
            dict: estadísticas del procesamiento
        """
        print("\n" + "="*70)
        print("⚙️  PROCESAMIENTO Y SPLIT DE DATASET")
        print("="*70)
        
        # Cargar dataset combinado
        if not combined_path:
            combined_path = self.config['output']['combined_raw']
        
        print(f"\n📂 Cargando: {combined_path}")
        
        with open(combined_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        print(f"  ✅ Cargados {len(dataset)} ejemplos")
        
        # Si no hay ejemplos, no procesar
        if len(dataset) == 0:
            print("  ⚠️  No hay ejemplos para procesar")
            return {
                'total_raw': 0,
                'valid': 0,
                'invalid': 0,
                'train_size': 0,
                'val_size': 0,
                'validation_rate': 0
            }
        
        # Validar dataset completo
        print("\n🔍 Validando calidad...")
        validation_results = self.validator.validate_dataset(dataset)
        
        print(f"\n  📊 Resultados de validación:")
        print(f"     Total: {validation_results['total_examples']}")
        print(f"     Válidos: {validation_results['valid_examples']}")
        print(f"     Inválidos: {validation_results['invalid_examples']}")
        print(f"     Tasa de validación: {validation_results['validation_rate']*100:.1f}%")
        
        if validation_results['error_summary']:
            print(f"\n  ⚠️  Resumen de errores:")
            for error_type, count in list(validation_results['error_summary'].items())[:5]:
                print(f"     {error_type}: {count}")
        
        # Filtrar solo ejemplos válidos
        print("\n🔧 Filtrando ejemplos válidos...")
        valid_examples, invalid_examples = self.validator.filter_valid_examples(dataset)
        
        print(f"  ✅ Ejemplos válidos: {len(valid_examples)}")
        print(f"  ❌ Ejemplos inválidos: {len(invalid_examples)}")
        
        if len(valid_examples) == 0:
            print("  ⚠️  No hay ejemplos válidos para procesar")
            return {
                'total_raw': len(dataset),
                'valid': 0,
                'invalid': len(invalid_examples),
                'train_size': 0,
                'val_size': 0,
                'validation_rate': 0
            }
        
        # Analizar distribución
        print("\n📊 Analizando distribución...")
        distribution = DatasetQualityAnalyzer.analyze_distribution(valid_examples)
        balance_check = DatasetQualityAnalyzer.check_balance(valid_examples)
        
        print(f"\n  📚 Por paper:")
        for paper, count in distribution['by_paper'].items():
            print(f"     {paper}: {count}")
        
        print(f"\n  📝 Por tipo:")
        for qtype, count in distribution['by_type'].items():
            print(f"     {qtype}: {count}")
        
        print(f"\n  📏 Longitudes promedio:")
        print(f"     Query: {distribution['avg_lengths']['query']:.0f} chars")
        print(f"     Context: {distribution['avg_lengths']['context']:.0f} chars")
        print(f"     Response: {distribution['avg_lengths']['response']:.0f} chars")
        
        print(f"\n  ⚖️  Balance:")
        print(f"     Balanceado: {'✅' if balance_check['is_balanced'] else '⚠️ '}")
        print(f"     Promedio por paper: {balance_check['avg_per_paper']:.1f}")
        print(f"     Desviación: {balance_check['std_deviation']:.1f}")
        
        # Split train/validation
        print("\n✂️  Dividiendo dataset...")
        train_data, val_data = self._split_dataset(
            valid_examples,
            train_ratio=self.config['split']['train'],
            seed=self.config['split']['seed']
        )
        
        print(f"  ✅ Train: {len(train_data)} ejemplos ({len(train_data)/len(valid_examples)*100:.1f}%)")
        print(f"  ✅ Validation: {len(val_data)} ejemplos ({len(val_data)/len(valid_examples)*100:.1f}%)")
        
        # Formatear para fine-tuning
        print("\n🔄 Formateando para fine-tuning...")
        train_formatted = self._format_for_training(train_data)
        val_formatted = self._format_for_training(val_data)
        
        # Guardar datasets
        print("\n💾 Guardando datasets procesados...")
        
        train_path = self.config['output']['train']
        val_path = self.config['output']['validation']
        stats_path = self.config['output']['stats']
        
        with open(train_path, 'w', encoding='utf-8') as f:
            json.dump(train_formatted, f, indent=2, ensure_ascii=False)
        print(f"  ✅ Train: {train_path}")
        
        with open(val_path, 'w', encoding='utf-8') as f:
            json.dump(val_formatted, f, indent=2, ensure_ascii=False)
        print(f"  ✅ Validation: {val_path}")
        
        # Guardar estadísticas
        stats = {
            'total_raw': len(dataset),
            'valid': len(valid_examples),
            'invalid': len(invalid_examples),
            'train_size': len(train_data),
            'val_size': len(val_data),
            'validation_rate': validation_results['validation_rate'],
            'distribution': distribution,
            'balance_check': balance_check,
            'validation_results': validation_results
        }
        
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"  ✅ Stats: {stats_path}")
        
        # Generar test queries
        self._generate_test_queries()
        
        return stats
    
    def _split_dataset(
        self, 
        dataset: List[Dict], 
        train_ratio: float = 0.8,
        seed: int = 42
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Divide dataset en train/validation de forma estratificada
        
        Args:
            dataset: lista de ejemplos
            train_ratio: proporción para training
            seed: semilla para reproducibilidad
            
        Returns:
            (train_data, val_data)
        """
        random.seed(seed)
        
        # Agrupar por paper y tipo para split estratificado
        grouped = {}
        for example in dataset:
            paper = example['metadata']['paper']
            qtype = example['metadata']['type']
            key = f"{paper}_{qtype}"
            
            if key not in grouped:
                grouped[key] = []
            grouped[key].append(example)
        
        train_data = []
        val_data = []
        
        # Split cada grupo
        for group_examples in grouped.values():
            random.shuffle(group_examples)
            split_idx = int(len(group_examples) * train_ratio)
            
            train_data.extend(group_examples[:split_idx])
            val_data.extend(group_examples[split_idx:])
        
        # Shuffle final
        random.shuffle(train_data)
        random.shuffle(val_data)
        
        return train_data, val_data
    
    def _format_for_training(self, dataset: List[Dict]) -> List[Dict]:
        """
        Formatea ejemplos para fine-tuning
        
        Formato de salida:
        {
            "text": "### Query: ... ### Context: ... ### Response: ..."
        }
        
        Args:
            dataset: lista de ejemplos
            
        Returns:
            lista formateada
        """
        formatted = []
        
        for example in dataset:
            # Formato simple para GPT-2
            text = f"""### Query: {example['query']}

### Context: {example['context']}

### Response: {example['response']}"""
            
            formatted.append({
                'text': text,
                'metadata': example['metadata']
            })
        
        return formatted
    
    def _generate_test_queries(self):
        """Genera queries de test para evaluación posterior"""
        print("\n🧪 Generando test queries...")
        
        test_queries = []
        
        # 5 queries por categoría
        categories = {
            'explanation': [
                "Explica ResNet y sus skip connections en detalle",
                "¿Cómo funcionan los mecanismos de atención en Transformers?",
                "Describe la arquitectura U-Net para segmentación",
                "¿Qué es el reparameterization trick en VAEs?",
                "Explica el training adversarial en GANs"
            ],
            'code': [
                "Implementa ResNet-18 en PyTorch",
                "Dame código de U-Net para segmentación médica",
                "Implementa el mecanismo de self-attention",
                "Código de un VAE simple en PyTorch",
                "Implementa el generador de una GAN"
            ],
            'comparison': [
                "Compara ResNet vs VGG para clasificación de imágenes",
                "GANs vs VAEs: ¿cuál es mejor para generación?",
                "Diferencias entre BERT y GPT",
                "Transformers vs CNNs para visión por computadora",
                "LSTM vs Transformers para secuencias"
            ],
            'application': [
                "¿Cuándo usar ResNet en producción?",
                "Aplicaciones prácticas de U-Net",
                "Casos de uso de BERT en la industria",
                "¿Para qué problemas son buenos los VAEs?",
                "Aplicaciones reales de YOLO"
            ]
        }
        
        for category, queries in categories.items():
            for query in queries:
                test_queries.append({
                    'query': query,
                    'category': category,
                    'expected_aspects': self._get_expected_aspects(category)
                })
        
        # Guardar
        test_path = self.config['output']['test_queries']
        with open(test_path, 'w', encoding='utf-8') as f:
            json.dump(test_queries, f, indent=2, ensure_ascii=False)
        
        print(f"  ✅ Test queries: {len(test_queries)}")
        print(f"     {test_path}")
    
    def _get_expected_aspects(self, category: str) -> List[str]:
        """Retorna aspectos esperados según categoría"""
        aspects = {
            'explanation': [
                'Menciona paper original',
                'Explica conceptos técnicos',
                'Proporciona intuición'
            ],
            'code': [
                'Código PyTorch funcional',
                'Clase hereda de nn.Module',
                'Método forward implementado',
                'Comentarios explicativos'
            ],
            'comparison': [
                'Diferencias arquitecturales',
                'Ventajas y desventajas',
                'Casos de uso apropiados'
            ],
            'application': [
                'Casos de uso concretos',
                'Consideraciones prácticas',
                'Hardware/datos requeridos'
            ]
        }
        return aspects.get(category, [])
    
    def run_full_pipeline(self) -> Dict:
        """
        Ejecuta el pipeline completo: generar → procesar → split
        
        Returns:
            dict: resultado final con todas las estadísticas
        """
        print("\n" + "="*70)
        print("🚀 PIPELINE COMPLETO DE GENERACIÓN DE DATASET")
        print("="*70)
        
        # Fase 1: Generación
        print("\n📍 FASE 1: GENERACIÓN")
        generation_results = self.generate_complete_dataset()
        
        # Fase 2: Procesamiento y Split
        print("\n📍 FASE 2: PROCESAMIENTO Y SPLIT")
        processing_results = self.process_and_split_dataset()
        
        # Resultado final
        print("\n" + "="*70)
        print("✅ PIPELINE COMPLETADO")
        print("="*70)
        
        final_results = {
            'generation': generation_results,
            'processing': processing_results,
            'output_files': {
                **generation_results['output_files'],
                'train': str(self.config['output']['train']),
                'validation': str(self.config['output']['validation']),
                'test_queries': str(self.config['output']['test_queries']),
                'stats': str(self.config['output']['stats'])
            }
        }
        
        print("\n📁 Archivos generados:")
        for name, path in final_results['output_files'].items():
            print(f"  {name}: {path}")
        
        print("\n🎉 Dataset listo para fine-tuning!")
        
        return final_results

if __name__ == "__main__":
    print("Módulo DatasetGenerator cargado")