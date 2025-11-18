import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import traceback
import threading
import time

def make_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

class InsuranceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Insurance ML GUI (threaded)")
        self.df = None
        self.pipeline = None
        self.preprocess = None
        self.X_test = None
        self.y_test = None
        self.train_thread = None
        self.train_exception = None
        self.train_result = None
        self._anim_index = 0
        self._anim_running = False

        frm = tk.Frame(root, padx=10, pady=10)
        frm.pack(fill="both", expand=True)

        # File load
        filefrm = tk.Frame(frm)
        filefrm.pack(fill="x", pady=(0,8))
        tk.Label(filefrm, text="CSV path:").pack(side="left")
        self.path_var = tk.StringVar(value="/mnt/data/insurance_dataset.csv")
        tk.Entry(filefrm, textvariable=self.path_var, width=60).pack(side="left", padx=6)
        self.btn_browse = tk.Button(filefrm, text="Browse", command=self.browse_file)
        self.btn_browse.pack(side="left")
        self.btn_load = tk.Button(filefrm, text="Load", command=self.load_data)
        self.btn_load.pack(side="left", padx=6)

        # Train controls
        trainfrm = tk.Frame(frm)
        trainfrm.pack(fill="x", pady=(0,8))
        self.btn_train = tk.Button(trainfrm, text="Train Model", command=self.start_training)
        self.btn_train.pack(side="left")
        self.btn_save = tk.Button(trainfrm, text="Save Model", command=self.save_model)
        self.btn_save.pack(side="left", padx=6)
        self.btn_show = tk.Button(trainfrm, text="Show Sample", command=self.show_sample)
        self.btn_show.pack(side="left", padx=6)

        # Option: allow smaller n_estimators for quick testing
        tk.Label(trainfrm, text="n_estimators:").pack(side="left", padx=(12,0))
        self.n_est_var = tk.IntVar(value=200)
        tk.Entry(trainfrm, textvariable=self.n_est_var, width=6).pack(side="left", padx=6)

        # Metrics display
        metricsfrm = tk.Frame(frm)
        metricsfrm.pack(fill="x", pady=(0,8))
        tk.Label(metricsfrm, text="MAE:").grid(row=0, column=0, sticky="w")
        self.mae_var = tk.StringVar(value="N/A")
        tk.Label(metricsfrm, textvariable=self.mae_var).grid(row=0, column=1, sticky="w", padx=6)
        tk.Label(metricsfrm, text="R2:").grid(row=1, column=0, sticky="w")
        self.r2_var = tk.StringVar(value="N/A")
        tk.Label(metricsfrm, textvariable=self.r2_var).grid(row=1, column=1, sticky="w", padx=6)
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(metricsfrm, textvariable=self.status_var).grid(row=0, column=3, rowspan=2, sticky="e", padx=10)

        # Prediction input
        predfrm = tk.Frame(frm)
        predfrm.pack(fill="both", expand=True)
        tk.Label(predfrm, text="Single prediction input (one per line, format: column=value):").pack(anchor="w")
        self.pred_text = scrolledtext.ScrolledText(predfrm, height=8)
        self.pred_text.pack(fill="both", expand=True, pady=(4,6))
        btnfrm = tk.Frame(predfrm)
        btnfrm.pack(fill="x")
        tk.Button(btnfrm, text="Predict", command=self.predict_single).pack(side="left")
        tk.Button(btnfrm, text="Clear Input", command=lambda: self.pred_text.delete("1.0", tk.END)).pack(side="left", padx=6)

        # Console / log
        logfrm = tk.Frame(frm)
        logfrm.pack(fill="both", expand=True, pady=(8,0))
        tk.Label(logfrm, text="Log / Output:").pack(anchor="w")
        self.log = scrolledtext.ScrolledText(logfrm, height=12, state="normal")
        self.log.pack(fill="both", expand=True)
        self.log.insert(tk.END, "Ready.\n")

    def log_write(self, s):
        self.log.insert(tk.END, s + "\n")
        self.log.see(tk.END)

    def browse_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files","*.*")])
        if path:
            self.path_var.set(path)

    def load_data(self):
        path = self.path_var.get().strip()
        try:
            df = pd.read_csv(path)
            self.df = df
            self.log_write(f"Loaded dataset: {path}  (rows: {len(df)}, cols: {len(df.columns)})")
            messagebox.showinfo("Loaded", f"Loaded {path}\nRows: {len(df)}\nColumns: {len(df.columns)}")
        except Exception as e:
            self.log_write("Error loading dataset:")
            self.log_write(traceback.format_exc())
            messagebox.showerror("Error", f"Failed to load CSV:\n{e}")

    def show_sample(self):
        if self.df is None:
            messagebox.showwarning("No data", "Load a dataset first.")
            return
        sample = self.df.head(10).to_string()
        popup = tk.Toplevel(self.root)
        popup.title("Dataset sample (first 10 rows)")
        txt = scrolledtext.ScrolledText(popup, width=120, height=20)
        txt.pack(fill="both", expand=True)
        txt.insert(tk.END, sample)
        txt.configure(state="disabled")

    def start_training(self):
        """Start training in a background thread."""
        if self.df is None:
            messagebox.showwarning("No data", "Load a dataset first.")
            return
        if "charges" not in self.df.columns:
            messagebox.showerror("Missing target", "The dataset must contain a 'charges' column as target.")
            return
        # disable buttons
        self.btn_train.config(state="disabled")
        self.btn_save.config(state="disabled")
        self.btn_load.config(state="disabled")
        self.btn_browse.config(state="disabled")
        self._anim_running = True
        self.status_var.set("Training...")
        self._start_anim()
        self.train_exception = None
        self.train_result = None

        # spawn thread
        self.train_thread = threading.Thread(target=self._train_background, daemon=True)
        self.train_thread.start()
        # poll for completion
        self.root.after(200, self._check_training_thread)

    def _start_anim(self):
        """Simple text animation while training."""
        if not self._anim_running:
            return
        frames = ["Training", "Training.", "Training..", "Training..."]
        self._anim_index = (self._anim_index + 1) % len(frames)
        self.status_var.set(frames[self._anim_index])
        self.root.after(400, self._start_anim)

    def _stop_anim(self):
        self._anim_running = False

    def _train_background(self):
        try:
            df = self.df.dropna().copy()
            X = df.drop("charges", axis=1)
            y = df["charges"]

            numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
            categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

            ohe = make_onehot()
            num_scaler = StandardScaler()
            preproc = ColumnTransformer([
                ("num", num_scaler, numeric_features),
                ("cat", ohe, categorical_features)
            ], remainder="drop")

            n_est = int(self.n_est_var.get()) if hasattr(self, "n_est_var") else 200
            pipe = Pipeline([
                ("preproc", preproc),
                ("rf", RandomForestRegressor(n_estimators=n_est, random_state=42, n_jobs=-1))
            ])

            Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)
            # training (this runs in background thread)
            pipe.fit(Xtrain, ytrain)

            preds = pipe.predict(Xtest)
            mae = mean_absolute_error(ytest, preds)
            r2 = r2_score(ytest, preds)

            # store results for main thread to pick up
            self.preprocess = preproc
            self.pipeline = pipe
            self.X_test = Xtest
            self.y_test = ytest
            self.train_result = {"mae": mae, "r2": r2}
        except Exception as e:
            self.train_exception = traceback.format_exc()

    def _check_training_thread(self):
        if self.train_thread is None:
            return
        if self.train_thread.is_alive():
            # still training; poll again
            self.root.after(200, self._check_training_thread)
            return
        # finished
        self._stop_anim()
        self.btn_train.config(state="normal")
        self.btn_save.config(state="normal")
        self.btn_load.config(state="normal")
        self.btn_browse.config(state="normal")
        if self.train_exception:
            self.log_write("Training failed with exception:")
            self.log_write(self.train_exception)
            messagebox.showerror("Training error", "Training failed. See log for details.")
            self.status_var.set("Error")
            return
        if self.train_result:
            mae = self.train_result["mae"]
            r2 = self.train_result["r2"]
            self.mae_var.set(f"{mae:.4f}")
            self.r2_var.set(f"{r2:.4f}")
            self.log_write(f"Training complete. MAE: {mae:.4f} | R2: {r2:.4f}")
            messagebox.showinfo("Training finished", f"MAE: {mae:.4f}\nR2: {r2:.4f}")
            self.status_var.set("Ready")
        else:
            # unexpected: no result and no exception
            self.log_write("Training finished but no result available.")
            self.status_var.set("Ready")

    def parse_input_text(self, text):
        d = {}
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if "=" not in line:
                raise ValueError(f"Bad input line (expect col=value): '{line}'")
            col, val = line.split("=", 1)
            col = col.strip()
            val = val.strip()
            d[col] = val
        return d

    def predict_single(self):
        if self.pipeline is None:
            messagebox.showwarning("No model", "Train the model first.")
            return
        text = self.pred_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("No input", "Enter prediction input (one col=value per line).")
            return
        try:
            d = self.parse_input_text(text)
            Xcols = list(self.df.drop("charges", axis=1).columns)
            row = {}
            numeric_cols = self.df.select_dtypes(include=["int64", "float64"]).columns
            for c in Xcols:
                if c in d:
                    if c in numeric_cols:
                        try:
                            row[c] = float(d[c])
                        except:
                            raise ValueError(f"Column {c} expects numeric value. Got '{d[c]}'")
                    else:
                        row[c] = d[c]
                else:
                    if c in numeric_cols:
                        row[c] = float(self.df[c].mean())
                    else:
                        row[c] = str(self.df[c].mode().iloc[0]) if not self.df[c].mode().empty else ""
            single = pd.DataFrame([row], columns=Xcols)
            pred = self.pipeline.predict(single)[0]
            self.log_write(f"Prediction for input: {pred:.4f}")
            messagebox.showinfo("Prediction", f"Predicted charges: {pred:.4f}")
        except Exception as e:
            self.log_write("Prediction error:")
            self.log_write(traceback.format_exc())
            messagebox.showerror("Prediction error", str(e))

    def save_model(self):
        if self.pipeline is None:
            messagebox.showwarning("No model", "Train the model first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".pkl", filetypes=[("Pickle","*.pkl"),("All","*.*")], initialfile="insurance_model.pkl")
        if not path:
            return
        try:
            joblib.dump(self.pipeline, path)
            self.log_write(f"Model saved to {path}")
            messagebox.showinfo("Saved", f"Model saved to {path}")
        except Exception as e:
            self.log_write("Error saving model:")
            self.log_write(traceback.format_exc())
            messagebox.showerror("Save error", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = InsuranceApp(root)
    root.geometry("900x800")
    root.mainloop()
