import numpy as np
import pandas as pd
from src.datasets.Fij_bij_conversion import Fij_vecs_to_bij_vecs

# python scripts/data_Fij_to_bij.py
# PYTHONPATH=. python scripts/data_Fij_to_bij.py

if __name__ == "__main__":
    # Convert Fij vectors to bij vectors and save to CSV
    ntip = 20
    modes = ["train", "val", "test"]
    for m in modes:
        input_path = f"data/ntip{ntip}/Fij_{m}.csv"
        Fij_vectors = pd.read_csv(input_path)
        Fij_vectors = Fij_vectors.to_numpy()  # type(Fij_vectors) = numpy.ndarray
        bij_vectors = Fij_vecs_to_bij_vecs(Fij_vectors)

        output_path = f"data/ntip{ntip}/bij_{m}.csv"
        pd.DataFrame(bij_vectors).to_csv(output_path, index=False)
        print(f"Saved bij vectors to: {output_path}")