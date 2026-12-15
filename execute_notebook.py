"""Run the archive-only notebook from a checkout and save a separate copy."""
from pathlib import Path
import os,sys,nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
os.chdir(root)
dest=root/'build'
dest.mkdir(exist_ok=True)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(dest/'mpl'),
                  PYDEVD_DISABLE_FILE_VALIDATION='1',MPLBACKEND='Agg')
book=nbformat.read('analysis.ipynb',as_version=4)
client=NotebookClient(book,timeout=180,kernel_name='python3',record_timing=False)
client.create_kernel_manager()
client.km.kernel_spec.argv[0]=sys.executable
client.execute()
cells=[c for c in book.cells if c.cell_type=='code']
assert all(c.execution_count and c.outputs and all(o.output_type!='error' for o in c.outputs) for c in cells)
nbformat.validate(book)
nbformat.write(book,dest/'analysis.ipynb')
print(len(cells),'code cells completed, output in build/analysis.ipynb')
