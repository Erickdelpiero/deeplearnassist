# procesar_pdfs.py
from PyPDF2 import PdfReader
from pathlib import Path
import re

papers_dir = Path('data/papers')
output_dir = Path('data/processed')

for pdf_file in papers_dir.glob('*.pdf'):
    output_file = output_dir / f"{pdf_file.stem}.txt"
    
    if output_file.exists():
        print(f"⏭️  {pdf_file.name}")
        continue
    
    try:
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages[:50]:  # Max 50 páginas
            text += page.extract_text()
        
        text = re.sub(r'\s+', ' ', text)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(text)
        
        print(f"✅ {pdf_file.name}")
    except:
        print(f"❌ {pdf_file.name}")

print("\n✅ Día 1 completado")