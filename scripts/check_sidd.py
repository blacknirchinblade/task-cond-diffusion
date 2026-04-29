import os

src = r'c:\Users\naman\Downloads\Ganesh\AIP_PROJECT\Ganeshi_Sem4_Project\AIP\FInal_Semister_Project\TaskCondDiff\datasets\denoise\SIDD\train'

for root, dirs, files in os.walk(src):
    for fname in files:
        if 'GT_SRGB' in fname:
            fpath = os.path.join(root, fname)
            if os.path.exists(fpath):
                print(f'OK: {fname}')
            else:
                print(f'BROKEN: {fname}')
            break  # Just check first few
    break
