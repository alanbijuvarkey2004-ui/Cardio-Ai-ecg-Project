import os
import wfdb
import numpy as np
import pandas as pd

def load_ptbxl(max_samples=2000):
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_path = os.path.join(BASE_DIR, "data", "ptbxl")

    # ✅ Correct file path
    csv_path = os.path.join(base_path, "ptbxl_database.csv")

    print("Reading CSV from:", csv_path)

    df = pd.read_csv(csv_path)

    X = []
    y = []

    for i, row in df.iterrows():
        if i >= max_samples:
            break

        file_path = os.path.join(base_path, row['filename_lr'])

        signal = wfdb.rdsamp(file_path)[0][:, 0]

        X.append(signal)
        y.append(str(row['scp_codes']))

    return X, y


# -------- LOAD MIT-BIH --------
def load_mitbih(max_samples=1000):
    import os
    import wfdb

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_path = os.path.join(BASE_DIR, "data", "mit-bih-arrhythmia-database-1.0.0")

    records = ["100", "101", "102", "103", "104"]

    X = []
    y = []
    count = 0

    for rec in records:
        record_path = os.path.join(base_path, rec)

        signal = wfdb.rdsamp(record_path)[0][:, 0]

        for i in range(0, len(signal) - 500, 500):
            if count >= max_samples:
                break

            segment = signal[i:i+500]

            X.append(segment)
            y.append(4)  # Arrhythmia label

            count += 1

    return X, y