import pandas as pd

out = 'exp/king/findiff/10/reverse.csv'
data = pd.read_csv(out)

num_attrs = ["C1", "C2", "C4", "C5", "C6", "C7", "C9", "C10", "C11", "C12", "C13", "C14", "C15", "C16", "C17"]
cat_attrs = ["C3", "C8", "C18", "C19", "C20"]
y_attrs = [ "label"]

columns = num_attrs + cat_attrs + y_attrs

data = data[columns]

data.to_csv(out, index=False)
