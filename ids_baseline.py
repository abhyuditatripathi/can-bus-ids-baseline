import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


def make_frames(n: int = 2000, seed: int = 11):
    rng = np.random.default_rng(seed)
    # Normal frames: regular inter-arrival ~10ms, 8-byte payload stats
    normal = np.column_stack([
        rng.normal(10.0, 0.8, n // 2),
        rng.integers(0, 255, (n // 2, 4)),
    ])
    # Spoofed/flooding frames: bursty inter-arrival ~1.5ms
    attack = np.column_stack([
        rng.normal(1.5, 0.4, n // 2),
        rng.integers(0, 255, (n // 2, 4)),
    ])
    X = np.vstack([normal, attack])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    return X, y


if __name__ == "__main__":
    X, y = make_frames()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=11, stratify=y)
    clf = RandomForestClassifier(n_estimators=50, random_state=11)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    print(classification_report(y_te, preds, target_names=["normal", "attack"]))
