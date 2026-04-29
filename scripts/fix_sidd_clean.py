import os
import shutil

base = r'c:\Users\naman\Downloads\Ganesh\AIP_PROJECT\Ganeshi_Sem4_Project\AIP\FInal_Semister_Project\TaskCondDiff\datasets\denoise\SIDD'

for split in ['train', 'test']:
    src_dir = os.path.join(base, split)
    dst_dir = os.path.join(base, f'{split}_clean')
    
    # Clear existing
    if os.path.exists(dst_dir):
        for f in os.listdir(dst_dir):
            fp = os.path.join(dst_dir, f)
            if os.path.isfile(fp) or os.path.islink(fp):
                os.remove(fp)
    else:
        os.makedirs(dst_dir)
    
    # Copy all GT_SRGB files
    copied = 0
    for root, dirs, files in os.walk(src_dir):
        for fname in files:
            if 'GT_SRGB' in fname:
                src = os.path.join(root, fname)
                dst = os.path.join(dst_dir, fname)
                shutil.copy2(src, dst)
                copied += 1
    
    print(f'{split}_clean: Copied {copied} files')

print('Done!')
