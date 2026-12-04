import os
import re
import shutil

base_dir = r"c:\Users\Akshith Srinivas\FDS RESEARCH PAPER\research paper"
figures_dir = os.path.join(base_dir, "figures")
arch_dir = os.path.join(base_dir, "architecture diagrams")
tex_file = os.path.join(base_dir, "final papers", "sn-article.tex")

# 1. Get list of existing numbered images in figures_dir
images = [f for f in os.listdir(figures_dir) if f.endswith('.png') and re.match(r'^\d{2}_', f)]
images.sort(key=lambda x: int(x[:2]), reverse=True) # sort descending to avoid overwrite conflicts

# 2. Rename existing images (shift by 2)
for img in images:
    num_str = img[:2]
    num = int(num_str)
    new_num = num + 2
    new_name = f"{new_num:02d}_{img[3:]}"
    os.rename(os.path.join(figures_dir, img), os.path.join(figures_dir, new_name))
    print(f"Renamed {img} to {new_name}")

# 3. Copy new images from architecture diagrams
shutil.copy(os.path.join(arch_dir, "FDS project Folder Diagram.png"), os.path.join(figures_dir, "01_folder_diagram.png"))
shutil.copy(os.path.join(arch_dir, "FDS Project Process.png"), os.path.join(figures_dir, "02_gate_architecture.png"))

# 4. Update the tex file references for old figures (shift by 2)
with open(tex_file, 'r', encoding='utf-8') as f:
    tex_content = f.read()

def replacer(match):
    num = int(match.group(1))
    new_num = num + 2
    return f"{{../figures/{new_num:02d}_"

tex_content = re.sub(r'\{../figures/(\d{2})_', replacer, tex_content)

with open(tex_file, 'w', encoding='utf-8') as f:
    f.write(tex_content)
print("Updated sn-article.tex")
