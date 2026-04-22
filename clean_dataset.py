import os
import shutil
import random

# -----------------------
# PROJECT ROOT
# -----------------------
project_dir = r"C:\Users\MOH\Desktop\univ m1\semester 2\Classification de pneumonies sur radiographies thoraciques par Transfer Learning"

# Dataset source
base_dir = os.path.join(project_dir, "covid radiography dataset", "COVID-19_Radiography_Dataset")

# Output dataset (inside project)
target_dir = os.path.join(project_dir, "dataset_300")

# -----------------------
# CREATE OUTPUT FOLDERS
# -----------------------
for c in ["Normal", "COVID", "Pneumonia"]:
    os.makedirs(os.path.join(target_dir, c), exist_ok=True)

# -----------------------
# FUNCTION: GET ONLY IMAGES (IGNORE MASKS)
# -----------------------
def get_images(folder):
    imgs = []
    for root, _, files in os.walk(folder):
        # SKIP MASK FOLDERS
        if "mask" in root.lower():
            continue

        for f in files:
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                # skip metadata or weird files
                if "mask" not in f.lower():
                    imgs.append(os.path.join(root, f))
    return imgs

# -----------------------
# LOAD DATA
# -----------------------
normal = get_images(os.path.join(base_dir, "Normal"))
covid = get_images(os.path.join(base_dir, "COVID"))
pneumonia = (
    get_images(os.path.join(base_dir, "Viral Pneumonia")) +
    get_images(os.path.join(base_dir, "Lung_Opacity"))
)

print("Counts before sampling:")
print(len(normal), len(covid), len(pneumonia))

# -----------------------
# SAMPLE 100 EACH
# -----------------------
random.seed(42)

normal = random.sample(normal, 100)
covid = random.sample(covid, 100)
pneumonia = random.sample(pneumonia, 100)

# -----------------------
# COPY FUNCTION
# -----------------------
def copy_files(files, dst):
    for i, f in enumerate(files):
        shutil.copy(f, dst)
        if i % 20 == 0:
            print(f"Copied {i}/{len(files)} -> {dst}")

# -----------------------
# COPY INTO PROJECT FOLDER
# -----------------------
copy_files(normal, os.path.join(target_dir, "Normal"))
copy_files(covid, os.path.join(target_dir, "COVID"))
copy_files(pneumonia, os.path.join(target_dir, "Pneumonia"))

print("DONE: 300 images created inside project folder")