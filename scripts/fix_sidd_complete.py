"""
Fix SIDD _clean folders by copying all GT images from scene subdirectories.
"""
import os
import shutil

SIDD_ROOT = r"c:\Users\naman\Downloads\Ganesh\AIP_PROJECT\Ganeshi_Sem4_Project\AIP\FInal_Semister_Project\TaskCondDiff\datasets\denoise\SIDD"

for split in ['train', 'val', 'test']:
    src_dir = os.path.join(SIDD_ROOT, split)
    dst_dir = os.path.join(SIDD_ROOT, f'{split}_clean')
    
    if not os.path.exists(src_dir):
        print(f"SKIP: {split} source not found")
        continue
    
    # Create destination
    os.makedirs(dst_dir, exist_ok=True)
    
    # Clear destination
    for f in os.listdir(dst_dir):
        fp = os.path.join(dst_dir, f)
        try:
            if os.path.isfile(fp) or os.path.islink(fp):
                os.remove(fp)
        except OSError:
            pass
    
    # Copy all GT_SRGB files
    copied = 0
    skipped = 0
    for root, dirs, files in os.walk(src_dir):
        for fname in files:
            if 'GT_SRGB' in fname and fname.endswith('.PNG'):
                src = os.path.join(root, fname)
                dst = os.path.join(dst_dir, fname)
                try:
                    if os.path.exists(src):
                        shutil.copy2(src, dst)
                        copied += 1
                    else:
                        skipped += 1
                except OSError as e:
                    print(f"  SKIP {fname}: {e}")
                    skipped += 1
    
    actual = len([f for f in os.listdir(dst_dir) if os.path.isfile(os.path.join(dst_dir, f))])
    print(f"{split}_clean: Copied {copied}, Skipped {skipped}, Total in folder: {actual}")

print("\nDone! All _clean folders are now populated with real images.")
