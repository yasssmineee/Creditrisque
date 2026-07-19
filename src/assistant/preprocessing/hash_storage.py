# preprocessing/hash_storage.py
import os
import hashlib
import h5py

HASH_HDF5_PATH = os.path.join(os.path.dirname(__file__), "file_hashes.h5")

def compute_file_hash(file_path: str, block_size=65536) -> str:
    """Calcule le SHA256 du fichier."""
    sha = hashlib.sha256()
    with open(file_path, 'rb') as f:
        while True:
            data = f.read(block_size)
            if not data:
                break
            sha.update(data)
    return sha.hexdigest()

def load_hashes() -> dict:
    """Charge les hashes depuis HDF5."""
    if not os.path.exists(HASH_HDF5_PATH):
        return {}
    hashes = {}
    with h5py.File(HASH_HDF5_PATH, "r") as f:
        for key in f.keys():
            hashes[key] = f[key][()].decode("utf-8")
    return hashes

def save_hashes(hashes: dict):
    """Sauvegarde les hashes dans HDF5."""
    with h5py.File(HASH_HDF5_PATH, "w") as f:
        for fname, h in hashes.items():
            f.create_dataset(fname, data=h.encode("utf-8"))

def detect_new_or_changed_files(file_paths: list) -> list:
    """Retourne la liste des fichiers nouveaux ou modifiés."""
    existing_hashes = load_hashes()
    updated_hashes = existing_hashes.copy()
    new_or_changed = []

    for fpath in file_paths:
        fname = os.path.basename(fpath)
        current_hash = compute_file_hash(fpath)
        if fname not in existing_hashes or existing_hashes[fname] != current_hash:
            new_or_changed.append(fpath)
            updated_hashes[fname] = current_hash

    # Sauvegarde les hashes mis à jour
    save_hashes(updated_hashes)
    return new_or_changed
