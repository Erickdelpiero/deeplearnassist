from src.training.dataset_generator import DatasetGenerator
from src.training.config import TRAINING_CONFIG

gen = DatasetGenerator(TRAINING_CONFIG)
success, example = gen.generate_example('ResNet', 'practical_application', 'claude', 1)

if success:
    print("✅ FUNCIONA - Puedes ejecutar el generador completo")
else:
    print("❌ AÚN FALLA - Ve los errores arriba")