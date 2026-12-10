import os
import shutil
import zipfile

dl_dir = os.path.join(os.path.expanduser("~"), "Downloads")
zip_path = os.path.join(dl_dir, "archive.zip")
ext_dir = os.path.join(dl_dir, "cedar_extracted")

if os.path.exists(zip_path) and not os.path.exists(ext_dir):
    print("archive.zip extract ho rahi hai, 5-10 second intezar karein...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(ext_dir)

raw_dir = os.path.join("dataset", "raw")
shutil.rmtree(raw_dir, ignore_errors=True)
os.makedirs(raw_dir, exist_ok=True)

copied = 0
for root, _, files in os.walk(dl_dir):
    folder_lower = root.lower()
    if "full_org" not in folder_lower and "full_forg" not in folder_lower:
        continue
    for f in files:
        f_lower = f.lower()
        if not f_lower.endswith((".png", ".jpg", ".jpeg", ".tif", ".bmp")):
            continue
        if f_lower.startswith("original_"):
            category = "genuine"
        elif f_lower.startswith("forgeries_"):
            category = "forged"
        else:
            continue

        parts = f.split("_")
        if len(parts) < 3:
            continue
        try:
            writer_id = int(parts[1])
        except ValueError:
            continue

        dest_dir = os.path.join(raw_dir, f"writer_{writer_id:03d}", category)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.copy2(os.path.join(root, f), os.path.join(dest_dir, f))
        copied += 1

writers = sorted(os.listdir(raw_dir))
print(f"Success! Total Images Copied: {copied}")
print(f"Total Real Writers Arranged: {len(writers)}")