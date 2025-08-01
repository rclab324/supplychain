import csv
import numpy as np
from config import RESULTS_DIR

_flag = False

def store_data(sol):
    global _flag
    file_path = RESULTS_DIR / "SSALEO.csv"
    with open(file_path, 'a', newline='') as out:
        writer = csv.writer(out)
        if not _flag:
            header = ["optimizer","best","executionTime"] + [f"iter{i}" for i in range(sol.convergence.size)]
            writer.writerow(header)
            _flag = True
        row = ["SSALEO", sol.best, sol.executionTime] + sol.convergence.tolist()
        writer.writerow(row)
