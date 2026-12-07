# -*- coding: utf-8 -*-
"""
Created on Mon May  4 12:37:07 2026

@author: Marcel
"""

# %% Import Libraries

import numpy as np

from package_doc.extracao_desmatamento.functions import PatchProcessor
from package_doc.extracao_desmatamento.utils import save_dataset, onehot
from pathlib import Path

# %%

min_object_ratio = {"train": 0.02, "valid": 0, "test": 0}
patch_size = 128
overlap = 0.9
overlap_test = 0.9
x_dir = 'exp_deforest_pa_tf/x_dir'
y_dir = 'exp_deforest_pa_tf/y_dir'
export_preprocessed = False
preprocessed_path = 'tiles_pa_t2_preprocessed_buffer/' if export_preprocessed else None

# %%

x_dir = Path(x_dir)

# %%

y_dir= Path(y_dir)
test_tileinfo_path = y_dir / 'info_tiles_test.json'
test_coords_path = y_dir / 'coords_test.npz'

# %% --- Workflow ---

root = "./deforestation_dataset/PA"
patch_processor = PatchProcessor(root, patch_size, overlap)

# Process train
x_train, y_train = patch_processor.process_split("train", min_object_ratio=min_object_ratio["train"])
# np.save(x_dir / 'x_train.npy', x_train)
# np.save(y_dir / 'y_train.npy', y_train)
save_dataset(x_dir / 'train_dataset', x_train, onehot(y_train))

# Process valid
x_valid, y_valid = patch_processor.process_split("valid", min_object_ratio=min_object_ratio["valid"])
# np.save(x_dir / 'x_valid.npy', x_valid)
# np.save(y_dir / 'y_valid.npy', y_valid)
save_dataset(x_dir / 'valid_dataset', x_valid, onehot(y_valid))

# Process test and export info and coords
patch_processor.overlap = overlap_test
x_test, y_test = patch_processor.process_split("test", 
                                               min_object_ratio=min_object_ratio["test"],
                                               preprocessed_path=preprocessed_path)
np.save(x_dir / 'x_test.npy', x_test)
np.save(y_dir / 'y_test.npy', y_test)
patch_processor.export_info(test_tileinfo_path, "test", str(test_coords_path))

