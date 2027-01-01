"""Feature pipeline: signed log -> RobustScaler -> clip -> autoencoder (or PCA).

Fix 16: a signed log step before scaling. Some N-BaIoT features are very large and
some can be negative, so we use sign(x) * log(1 + |x|). Without it, the scaled
values became huge and the autoencoder loss was about 10^8.

Everything is fitted on the benign TRAIN split only.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler


def signed_log(X: np.ndarray) -> np.ndarray:
    return np.sign(X) * np.log1p(np.abs(X))


def validation_mask(n: int, frac: float, block: int = 500) -> np.ndarray:
    """True for validation rows: blocks of consecutive rows, evenly spread over all rows.

    The train rows are ordered by device, so "the last 15%" (Keras validation_split)
    would be one device only. Whole blocks are used instead of single random rows,
    because neighbouring rows are nearly the same and would make validation too easy.
    """
    block = max(1, min(block, n // 40))   # small data: smaller blocks
    b = np.arange(n) // block
    return np.floor((b + 1) * frac) > np.floor(b * frac)


class FeaturePipeline:
    def __init__(self, cfg: dict, seed: int = 0):
        self.cfg = cfg
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = RobustScaler()
        self.encoder = None
        self.pca = None
        self.history: dict = {}

    # ---------------- preprocessing
    def _prep(self, X: np.ndarray, fit: bool) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        X[~np.isfinite(X)] = np.nan
        X = self.imputer.fit_transform(X) if fit else self.imputer.transform(X)
        X = signed_log(X)
        X = self.scaler.fit_transform(X) if fit else self.scaler.transform(X)
        c = float(self.cfg["clip"])
        return np.clip(X, -c, c).astype(np.float32)

    # ---------------- fit / transform
    def fit(self, X_train: np.ndarray) -> "FeaturePipeline":
        Xp = self._prep(X_train, fit=True)
        method = self.cfg["method"]
        if method == "pca":
            self.pca = PCA(n_components=self.cfg["latent_dim"], random_state=self.seed).fit(Xp)
        elif method == "autoencoder":
            self._fit_autoencoder(Xp)
        else:
            raise ValueError(f"Unknown feature method: {method}")
        return self

    def transform(self, X: np.ndarray, batch: int = 8192) -> np.ndarray:
        Xp = self._prep(X, fit=False)
        if self.pca is not None:
            return self.pca.transform(Xp).astype(np.float32)
        out = [self.encoder.predict(Xp[i:i + batch], verbose=0) for i in range(0, len(Xp), batch)]
        return np.concatenate(out).astype(np.float32) if out else np.empty((0, self.cfg["latent_dim"]), np.float32)

    # ---------------- autoencoder (same shape as in the thesis: 115 -> 256 -> 128 -> 64 -> 32)
    def _fit_autoencoder(self, Xp: np.ndarray) -> None:
        import tensorflow as tf
        from tensorflow.keras import layers, Model, callbacks

        tf.keras.utils.set_random_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        if len(Xp) > self.cfg["ae_max_train_rows"]:
            Xp = Xp[np.sort(rng.choice(len(Xp), self.cfg["ae_max_train_rows"], replace=False))]
        val = validation_mask(len(Xp), self.cfg["ae_val_split"])
        X_fit, X_val = Xp[~val], Xp[val]

        d_in, act, drop = Xp.shape[1], "elu", self.cfg["ae_dropout"]
        inp = layers.Input(shape=(d_in,))
        x = inp
        for i, h in enumerate(self.cfg["ae_hidden"]):
            x = layers.Dense(h, activation=act)(x)
            if i < len(self.cfg["ae_hidden"]) - 1:
                x = layers.Dropout(drop)(x)
        z = layers.Dense(self.cfg["latent_dim"], activation=act, name="latent")(x)
        y = z
        for i, h in enumerate(reversed(self.cfg["ae_hidden"])):
            y = layers.Dense(h, activation=act)(y)
            if i < len(self.cfg["ae_hidden"]) - 1:
                y = layers.Dropout(drop)(y)
        out = layers.Dense(d_in, activation="linear")(y)

        ae = Model(inp, out)
        ae.compile(optimizer="adam", loss="mse")
        hist = ae.fit(
            X_fit, X_fit,
            epochs=self.cfg["ae_epochs"],
            batch_size=self.cfg["ae_batch_size"],
            validation_data=(X_val, X_val),
            shuffle=True,
            verbose=0,
            callbacks=[
                callbacks.EarlyStopping(monitor="val_loss", patience=self.cfg["ae_patience"],
                                        restore_best_weights=True),
                callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
            ],
        )
        self.encoder = Model(inp, z)
        self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

    def describe(self) -> dict:
        info = {"method": self.cfg["method"], "latent_dim": self.cfg["latent_dim"]}
        if self.history:
            info["ae_epochs_run"] = len(self.history["loss"])
            info["ae_best_val_loss"] = round(min(self.history["val_loss"]), 5)
        if self.pca is not None:
            info["pca_explained_var"] = round(float(self.pca.explained_variance_ratio_.sum()), 4)
        return info
